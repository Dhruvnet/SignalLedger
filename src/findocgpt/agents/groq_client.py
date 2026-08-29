"""
src/findocgpt/agents/groq_client.py

Real call_llm implementation, matching the (system_prompt, user_prompt) -> str
signature that DriftAgent and LLMJudgeEntailmentChecker are already built
against (both were written provider-agnostic, injected client pattern --
this is the first real provider wired in, not a rewrite of either).

Model pinned here, not left to Groq's default -- same reasoning as
CrossEncoderReranker pinning BAAI/bge-reranker-base: a reviewer's first
question is "what model", and defaults drift silently across SDK versions.

Rate-limit handling (added -- DESIGN.md §11 promises "backoff + circuit
breaker, hard retry cap" for Groq rate-limits; the original version of this
file surfaced 429s as an immediate GroqClientError, which is a real gap
between the doc and the code, not a documented tradeoff. A single citation
accuracy run fires one call per drift-extraction PLUS one call per prose
claim through the entailment checker (uncoordinated, no batching) -- crossing
Groq's 8000 TPM cap mid-run is expected under real usage, not an edge case.

This wrapper now retries ONLY on RateLimitError, with a capped retry count
and a wait time read from the API's own error payload when available
("Please try again in 6.39s") rather than a blind guess -- falls back to
exponential backoff if that's not parseable. Every other exception type
(auth failure, malformed request, connection error) still fails immediately,
unchanged from before -- retrying those would hide a real outage as if it
were routine backpressure, which is exactly what the original inline comment
here was right to avoid for THOSE cases. Only 429/rate-limit specifically
gets retried.
"""

from __future__ import annotations

import logging
import os
import re
import time

from groq import Groq, RateLimitError

logger = logging.getLogger(__name__)


class GroqClientError(Exception):
    pass


DEFAULT_MODEL = "openai/gpt-oss-120b"  # matches LLMJudgeEntailmentChecker's default

MAX_RATE_LIMIT_RETRIES = 5
DEFAULT_BACKOFF_SECONDS = 2.0  # used only if the API didn't tell us a wait time
BACKOFF_MULTIPLIER = 2.0
MAX_BACKOFF_SECONDS = 30.0

_RETRY_AFTER_SECONDS_RE = re.compile(r"try again in\s+([\d.]+)s", re.IGNORECASE)


def _extract_retry_after_seconds(exc: RateLimitError) -> float | None:
    """Groq's 429 payload includes a human-readable wait time embedded in the
    message ('Please try again in 6.39s') -- prefer that exact figure over a
    guess. Falls back to the standard Retry-After response header if the
    message doesn't parse (format may change across Groq API versions;
    don't hard-fail this wrapper just because a regex stopped matching)."""
    message = str(exc)
    match = _RETRY_AFTER_SECONDS_RE.search(message)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    response = getattr(exc, "response", None)
    header_value = getattr(response, "headers", {}).get("retry-after") if response else None
    if header_value:
        try:
            return float(header_value)
        except ValueError:
            pass

    return None


def build_groq_call_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    seed: int | None = 42,
    api_key: str | None = None,
    max_rate_limit_retries: int = MAX_RATE_LIMIT_RETRIES,
    reasoning_effort: str = "low",
):
    """Returns a call_llm(system_prompt, user_prompt) -> str closure. Client
    constructed once, reused across calls -- callers (DriftAgent,
    LLMJudgeEntailmentChecker) each get their own closure instance, so a
    Groq failure in one doesn't require reconstructing the other's client.

    reasoning_effort="low" (real fix -- hit live on MSFT/TSLA drift pairs):
    gpt-oss-120b is a reasoning model that spends hidden reasoning tokens out
    of the SAME max_tokens budget as the visible output. AAPL's smaller
    comparisons fit; MSFT/TSLA's larger comparisons needed more JSON output,
    reasoning ate enough of the fixed 2048-token budget that
    finish_reason='length' fired before any visible content was written --
    content came back as "" every time for those two pairs, not randomly.
    Structured drift-extraction and entailment-judging are pattern-matching
    against provided text, not open-ended reasoning tasks, so capping effort
    low leaves more of the EXISTING budget for real output instead of
    raising max_tokens, which would risk the account's separate TPM
    rate-limit cap on a free/on-demand tier ("low"/"medium"/"high" are the
    values gpt-oss-120b accepts via Groq -- "none" is not supported).
    """
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise GroqClientError("GROQ_API_KEY not set in .env -- needed for real LLM calls.")

    client = Groq(api_key=key)

    def call_llm(system_prompt: str, user_prompt: str) -> str:
        backoff = DEFAULT_BACKOFF_SECONDS
        last_exc: Exception | None = None

        for attempt in range(max_rate_limit_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed,
                    reasoning_effort=reasoning_effort,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
            except RateLimitError as exc:
                last_exc = exc
                if attempt >= max_rate_limit_retries:
                    break  # hard retry cap reached -- fall through to raise below

                wait_seconds = _extract_retry_after_seconds(exc) or backoff
                logger.warning(
                    "Groq rate limit hit (attempt %s/%s) -- waiting %.2fs before retry.",
                    attempt + 1,
                    max_rate_limit_retries,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
                backoff = min(backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF_SECONDS)
                continue
            except Exception as exc:  # noqa: BLE001 -- deliberately broad, see
                # module docstring: every non-rate-limit failure (auth, bad
                # request, connection error) still surfaces immediately as a
                # real outage, not retried, not hidden.
                raise GroqClientError(f"Groq API call failed: {exc}") from exc

            content = response.choices[0].message.content
            if not content:  # catches both None and "" -- both are "nothing
                # usable came back", and the first live run of this fix hit
                # the "" case specifically (MSFT pair): the old `is None`
                # check let it silently pass through with zero visibility.
                finish_reason = None
                try:
                    finish_reason = response.choices[0].finish_reason
                except (AttributeError, IndexError):
                    pass

                if content is None:
                    raise GroqClientError(
                        f"Groq returned an empty message content "
                        f"(finish_reason={finish_reason!r})."
                    )

                # content == "" specifically: log it so the cause
                # (finish_reason) is visible, but still pass "" through
                # unchanged -- drift_agent.run() already has its own
                # explicit empty-response PARTIAL_RESULT check right after
                # calling call_llm, and that contract shouldn't change here.
                logger.warning(
                    "Groq returned content='' (empty string, not None) -- "
                    "finish_reason=%r. Passing through unchanged; caller's "
                    "own empty-response handling applies.",
                    finish_reason,
                )
            return content

        raise GroqClientError(
            f"Groq API call failed after {max_rate_limit_retries} rate-limit "
            f"retries: {last_exc}"
        ) from last_exc

    return call_llm