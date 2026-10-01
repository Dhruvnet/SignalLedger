"""
Shared low-level SEC EDGAR HTTP client.

Handles the two non-negotiable requirements from DESIGN.md §2:
  - every request needs a real User-Agent header (name + email) or SEC returns 403
  - stay under 10 req/sec/IP — small delay + retry/backoff on 429

Batch 2 added the two JSON endpoints CIK/fiscal-year resolution needs.
Batch 3 adds get_html() for filing documents + on-disk caching, since ingestion
should never re-hit SEC for a filing it's already fetched (DESIGN.md §3).
"""

import os
import time
from pathlib import Path
from dotenv import load_dotenv
import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type  # pyright: ignore[reportMissingImports]

_MIN_DELAY_SECONDS = 0.12  # ~120ms, stays under 10 req/sec/IP with margin
_last_request_time = 0.0

_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
# .env is at project root (src/findocgpt/ingestion/ -> 3 parents up).
# Does not override variables already set in the shell.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")
_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"

class SECClientError(Exception):
    """Raised when SEC returns a non-retryable error (e.g. missing User-Agent, 404)."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code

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
    retry=retry_if_exception_type(
        (
            requests.exceptions.HTTPError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        )
    ),
    reraise=True,
)
def _get(url: str) -> requests.Response:
    """Shared GET with rate limiting + 429/5xx backoff, used by get_json and get_html.

    Retries only on HTTPError (covers 429/5xx). A 403 (bad User-Agent) or 404
    (bad CIK/path) raises SECClientError immediately — retrying those wastes
    calls for no gain.
    """
    _throttle()
    headers = {"User-Agent": _user_agent()}
    resp = requests.get(url, headers=headers, timeout=15)

    if resp.status_code == 403:
        raise SECClientError(
            f"403 from {url} — check SEC_USER_AGENT is a real name+email, not a placeholder.",
            status_code=403,
        )
    if resp.status_code == 404:
        raise SECClientError(
            f"404 from {url} — check CIK/accession number/filename.", status_code=404
        )

    resp.raise_for_status()  # 429/5xx -> HTTPError -> tenacity retries; 2xx -> no-op
    return resp


def get_json(url: str) -> dict:
    """GET a JSON endpoint from SEC EDGAR (e.g. data.sec.gov submissions/companyfacts)."""
    return _get(url).json()


def build_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    """
    cik: numeric CIK, any zero-padding (normalized here)
    accession_number: dashed form as returned by EDGAR (e.g. '0000320193-23-000106')
    primary_document: filename of the primary doc (e.g. 'aapl-20230930.htm'),
                       from FilingMatch.primary_document (fiscal_year_matcher.py)
    """
    accession_nodash = accession_number.replace("-", "")
    cik_int = str(int(cik))  # normalize away leading zeros for the Archives path
    return f"{_ARCHIVES_BASE}/{cik_int}/{accession_nodash}/{primary_document}"


def _cache_path(cik: str, accession_number: str, primary_document: str) -> Path:
    accession_nodash = accession_number.replace("-", "")
    return _CACHE_DIR / str(int(cik)) / accession_nodash / primary_document


def get_html(
    cik: str,
    accession_number: str,
    primary_document: str,
    use_cache: bool = True,
) -> str:
    """Fetch (and cache) the raw HTML of a filing's primary document.

    Ingestion is meant to hit SEC once per filing, ever (DESIGN.md §3) — caching
    here means re-running the parser during development doesn't re-fetch or
    re-throttle against SEC for filings you already have.
    """
    cache_path = _cache_path(cik, accession_number, primary_document)

    if use_cache and cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")

    url = build_filing_url(cik, accession_number, primary_document)
    html = _get(url).text

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(html, encoding="utf-8")

    return html