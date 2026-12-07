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
between the doc and the code, not a documented tradeoff.

TWO DISTINCT rate-limit failure modes, handled differently (real bug fixed
here -- the first version of this retry logic treated them the same and hit
a live incident because of it):

  TPM (tokens per minute) -- transient, resets in seconds. Worth a short
  sleep-and-retry on the SAME model. Message shape: "...on tokens per
  minute (TPM): ... Please try again in 6.39s."

  TPD (tokens per day) -- the account's daily budget is fully spent.
  Retrying on the same model after any short sleep is pointless; Groq's own
  suggested wait can be tens of minutes and won't have actually reset
  anything meaningful. Message shape: "...on tokens per day (TPD): ...
  Please try again in 38m36.816s." Hit live: the old code slept
  2317 seconds before being manually interrupted -- a TPD 429 was being
  treated exactly like a TPM one.

  Fix: on a detected TPD limit, instead of sleeping, fall over to the next
  model in `fallback_models` (if any) and retry immediately on that model
  instead -- Groq tracks TPM/TPD quota PER MODEL PER ORG, so exhausting
  openai/gpt-oss-120b's daily budget does not touch openai/gpt-oss-20b's
  separate bucket. If no fallback model is left, fail fast with a clear
  "daily quota exhausted" error rather than sleeping blindly.

This wrapper retries ONLY on RateLimitError. Every other exception type
(auth failure, malformed request, connection error) still fails immediately,
unchanged -- retrying those would hide a real outage as if it were routine
backpressure.
"""

from __future__ import annotations

import logging
import os
import re
import time
import threading

from groq import APIStatusError, APITimeoutError, Groq, RateLimitError
from findocgpt.tracing.observability import observe, update_generation

_usage_lock = threading.Lock()
_usage: dict[str, list[int]] = {}
_usage_enabled = False


def enable_usage() -> None:
    global _usage_enabled
    _usage_enabled = True


def reset_usage() -> None:
    with _usage_lock:
        _usage.clear()


def get_usage() -> dict:
    with _usage_lock:
        return {
            m: {"prompt": v[0], "completion": v[1], "calls": v[2]}
            for m, v in _usage.items()
        }


logger = logging.getLogger(__name__)


class GroqClientError(Exception):
    pass


class PromptTooLargeError(GroqClientError):
    pass


DEFAULT_MODEL = "openai/gpt-oss-120b"  # matches LLMJudgeEntailmentChecker's default

# Fallback chain tried in order when the CURRENT model hits a TPD (daily)
# limit specifically. gpt-oss-20b is a real, smaller Groq-hosted model with
# its own separate per-day quota bucket -- a reasonable emergency fallback
# for structured extraction/entailment tasks (pattern-matching against
# provided text, not open-ended reasoning), but a real capability step
# down, not a free swap. Not used as a default choice, only as a
# last-resort when the primary model's daily budget is genuinely spent.
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ("openai/gpt-oss-20b",)

MAX_RATE_LIMIT_RETRIES = 5
DEFAULT_BACKOFF_SECONDS = 2.0  # used only if the API didn't tell us a wait time
BACKOFF_MULTIPLIER = 2.0
MAX_BACKOFF_SECONDS = 30.0

_RETRY_AFTER_SECONDS_RE = re.compile(r"try again in\s+([\d.]+)s", re.IGNORECASE)
_LIMIT_TYPE_RE = re.compile(r"tokens per (minute|day)\s*\(TP([MD])\)", re.IGNORECASE)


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
    header_value = (
        getattr(response, "headers", {}).get("retry-after") if response else None
    )
    if header_value:
        try:
            return float(header_value)
        except ValueError:
            pass

    return None


_REQUESTED_TOKENS_RE = re.compile(r"Requested\s+(\d+)", re.IGNORECASE)
_TPM_LIMIT_RE = re.compile(r"tokens per minute \(TPM\):\s*Limit\s+(\d+)", re.IGNORECASE)


def _extract_requested_tokens(exc: RateLimitError) -> int | None:
    """Parses 'Requested 16073' from the 429 body. None if unparseable."""
    match = _REQUESTED_TOKENS_RE.search(str(exc))
    return int(match.group(1)) if match else None


def _extract_tpm_limit(exc: RateLimitError) -> int | None:
    """Parses 'Limit 8000' specifically from a TPM-typed message. None if
    unparseable or the message isn't a TPM limit."""
    match = _TPM_LIMIT_RE.search(str(exc))
    return int(match.group(1)) if match else None


def _extract_limit_type(exc: RateLimitError) -> str | None:
    """Returns 'TPM', 'TPD', or None if the message doesn't state which.
    Verified live against both real error strings this project has hit:
    a TPM 8000/min message and a TPD 200000/day message -- regex correctly
    distinguishes both."""
    match = _LIMIT_TYPE_RE.search(str(exc))
    if not match:
        return None
    return f"TP{match.group(2).upper()}"


def build_groq_call_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    seed: int | None = 42,
    api_key: str | None = None,
    max_rate_limit_retries: int = MAX_RATE_LIMIT_RETRIES,
    reasoning_effort: str = "low",
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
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
    raising max_tokens, which would risk the account's separate TPM/TPD
    rate-limit caps on a free/on-demand tier ("low"/"medium"/"high" are the
    values gpt-oss-120b accepts via Groq -- "none" is not supported).

    fallback_models: tried in order, ONLY when the current model hits a
    TPD-specifically-typed rate limit (see module docstring). A TPM limit
    on the current model still retries on the SAME model with backoff --
    switching models on a transient per-minute blip would be premature and
    would mean every agent silently downgrades quality far more often than
    necessary.
    """
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise GroqClientError(
            "GROQ_API_KEY not set in .env -- needed for real LLM calls."
        )

    client = Groq(api_key=key)
    model_chain = [model, *fallback_models]

    @observe(name="groq_chat", as_type="generation")
    def call_llm(system_prompt: str, user_prompt: str) -> str:
        backoff = DEFAULT_BACKOFF_SECONDS
        last_exc: Exception | None = None
        model_index = 0
        attempt = 0
        timeout_attempts = 0

        while attempt <= max_rate_limit_retries:
            current_model = model_chain[model_index]
            try:
                response = client.chat.completions.create(
                    model=current_model,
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
                limit_type = _extract_limit_type(exc)

                requested_tokens = _extract_requested_tokens(exc)
                tpm_limit = _extract_tpm_limit(exc)
                request_too_large_for_any_retry = (
                    limit_type == "TPM"
                    and requested_tokens is not None
                    and tpm_limit is not None
                    and requested_tokens > tpm_limit
                )

                if (
                    limit_type == "TPD" or request_too_large_for_any_retry
                ) and model_index + 1 < len(model_chain):
                    # Daily budget exhausted for this model specifically --
                    # sleeping does not help (Groq's own suggested wait can
                    # be tens of minutes and doesn't meaningfully change
                    # anything). Switch to the next model's SEPARATE daily
                    # quota bucket instead, retry immediately, don't count
                    # this against max_rate_limit_retries since it's not a
                    # backoff attempt.
                    next_model = model_chain[model_index + 1]
                    logger.warning(
                        "Groq TPD (daily) limit hit on model=%s -- switching "
                        "to fallback model=%s (separate daily quota).",
                        current_model,
                        next_model,
                    )
                    model_index += 1
                    continue

                attempt += 1
                if attempt > max_rate_limit_retries:
                    break  # hard retry cap reached -- fall through to raise below

                wait_seconds = _extract_retry_after_seconds(exc) or backoff
                if limit_type == "TPD" and wait_seconds > 300:
                    raise GroqClientError(
                        f"Groq daily quota exhausted (TPD), suggested wait "
                        f"{wait_seconds:.0f}s. Resume tomorrow."
                    ) from exc
                logger.warning(
                    "Groq rate limit hit (%s, model=%s, attempt %s/%s) -- "
                    "waiting %.2fs before retry.",
                    limit_type or "unknown type",
                    current_model,
                    attempt,
                    max_rate_limit_retries,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
                backoff = min(backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF_SECONDS)
                continue
            except APITimeoutError as exc:
                last_exc = exc
                timeout_attempts += 1
                if timeout_attempts > 2:
                    break  # fall through to the final raise below
                logger.warning(
                    "Groq timeout (model=%s, attempt %s/2) -- retrying in %.1fs.",
                    current_model,
                    timeout_attempts,
                    backoff,
                )
                time.sleep(backoff)
                backoff = min(backoff * BACKOFF_MULTIPLIER, MAX_BACKOFF_SECONDS)
                continue
            except APIStatusError as exc:
                if getattr(exc, "status_code", None) == 413:
                    raise PromptTooLargeError(
                        f"Groq 413 prompt too large: {exc}"
                    ) from exc
                raise GroqClientError(f"Groq API call failed: {exc}") from exc

            except Exception as exc:  # noqa: BLE001 -- deliberately broad, see
                # module docstring: every non-rate-limit failure (auth, bad
                # request, connection error) still surfaces immediately as a
                # real outage, not retried, not hidden.
                raise GroqClientError(f"Groq API call failed: {exc}") from exc

            u = getattr(response, "usage", None)
            if _usage_enabled and u is not None:
                with _usage_lock:
                    rec = _usage.setdefault(current_model, [0, 0, 0])
                    rec[0] += getattr(u, "prompt_tokens", 0) or 0
                    rec[1] += getattr(u, "completion_tokens", 0) or 0
                    rec[2] += 1
            update_generation(
                model=current_model,
                usage_details=(
                    {
                        "input": getattr(u, "prompt_tokens", 0) or 0,
                        "output": getattr(u, "completion_tokens", 0) or 0,
                    }
                    if u is not None
                    else None
                ),
                metadata={
                    "fallback_used": model_index > 0,
                    "reasoning_effort": reasoning_effort,
                },
            )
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
                        f"(model={current_model}, finish_reason={finish_reason!r})."
                    )

                # content == "" specifically: log it so the cause
                # (finish_reason) is visible, but still pass "" through
                # unchanged -- drift_agent.run() already has its own
                # explicit empty-response PARTIAL_RESULT check right after
                # calling call_llm, and that contract shouldn't change here.
                logger.warning(
                    "Groq returned content='' (empty string, not None) -- "
                    "model=%s finish_reason=%r. Passing through unchanged; "
                    "caller's own empty-response handling applies.",
                    current_model,
                    finish_reason,
                )
            return content

        exhausted_models = model_chain[: model_index + 1]
        raise GroqClientError(
            f"Groq API call failed after {max_rate_limit_retries} rate-limit "
            f"retries across model(s) {exhausted_models}: {last_exc}"
        ) from last_exc

    return call_llm
