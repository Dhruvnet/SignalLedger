"""
Shared low-level SEC EDGAR HTTP client.

Handles the two non-negotiable requirements from DESIGN.md §2:
  - every request needs a real User-Agent header (name + email) or SEC returns 403
  - stay under 10 req/sec/IP — small delay + retry/backoff on 429

Batch 3 extends this with an HTML-specific fetch function for filing documents.
This file only covers the two JSON endpoints Batch 2 needs.
"""

import os
import time
import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type # pyright: ignore[reportMissingImports]

_MIN_DELAY_SECONDS = 0.12  # ~120ms, stays under 10 req/sec/IP with margin
_last_request_time = 0.0


class SECClientError(Exception):
    """Raised when SEC returns a non-retryable error (e.g. missing User-Agent, 404)."""


def _user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua or ua == "Your Name your-email@example.com":
        raise SECClientError(
            "SEC_USER_AGENT not set in .env — SEC EDGAR returns 403 without a real "
            "identifying User-Agent (name + email). See .env.example."
        )
    return ua


def _throttle() -> None:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < _MIN_DELAY_SECONDS:
        time.sleep(_MIN_DELAY_SECONDS - elapsed)
    _last_request_time = time.monotonic()


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(requests.exceptions.HTTPError),
    reraise=True,
)
def get_json(url: str) -> dict:
    """GET a JSON endpoint from SEC EDGAR with rate limiting + 429 backoff.

    Retries only on HTTPError (covers 429/5xx). A 403 (bad User-Agent) or 404
    (bad CIK/path) raises immediately — retrying those wastes calls for no gain.
    """
    _throttle()
    headers = {"User-Agent": _user_agent()}
    resp = requests.get(url, headers=headers, timeout=15)

    if resp.status_code == 403:
        raise SECClientError(
            f"403 from {url} — check SEC_USER_AGENT is a real name+email, not a placeholder."
        )
    if resp.status_code == 404:
        raise SECClientError(f"404 from {url} — check CIK is zero-padded to 10 digits.")
    if resp.status_code == 429:
        resp.raise_for_status()  # triggers tenacity retry via HTTPError

    resp.raise_for_status()
    return resp.json()