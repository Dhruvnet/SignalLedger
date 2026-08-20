"""
src/findocgpt/ingestion/cik_resolver.py

Ticker/company-name -> CIK resolution.

Handles the messy real-world cases DESIGN.md §13 step 1 calls out:
  - class A/B share tickers (e.g. BRK-A/BRK-B) map to the SAME CIK — one filer,
    multiple trading tickers. Don't assume separate CIKs per class; confirmed
    against live SEC data.
  - ticker collisions across renamed/delisted companies
  - colloquial names ("Google" -> resolve to GOOGL's CIK, not a guess)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from findocgpt.ingestion.sec_client import get_json

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# Colloquial name -> preferred ticker. Small, hand-curated, extend as you hit
# real query failures during eval — don't try to guess every case up front.
_ALIAS_TABLE: dict[str, str] = {
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "facebook": "META",
    "meta": "META",
    "berkshire": "BRK.A",
    "berkshire hathaway": "BRK.A",
}


@dataclass(frozen=True)
class ResolvedEntity:
    cik: str  # zero-padded to 10 digits, required for data.sec.gov calls
    ticker: str
    title: str


class ResolutionError(Exception):
    """Raised when a query can't be resolved to exactly one company."""


@lru_cache(maxsize=1)
def _load_ticker_index() -> dict[str, ResolvedEntity]:
    """Fetch + cache the full SEC ticker->CIK table for this process lifetime.

    Cached with lru_cache rather than re-fetched per call — this file changes
    rarely and re-fetching per query would burn rate-limit budget for no reason.
    """
    raw = get_json(_TICKERS_URL)
    index: dict[str, ResolvedEntity] = {}
    for entry in raw.values():
        cik = str(entry["cik_str"]).zfill(10)
        ticker = entry["ticker"].upper()
        title = entry["title"]
        index[ticker] = ResolvedEntity(cik=cik, ticker=ticker, title=title)
    return index


def resolve(query: str) -> ResolvedEntity:
    """Resolve a ticker or company name to a single (cik, ticker, title).

    Raises ResolutionError if the query doesn't match anything or is ambiguous.
    Caller decides what to do with ambiguity (e.g. surface options to the user) —
    this function never silently guesses.
    """
    index = _load_ticker_index()
    # SEC's ticker file uses hyphen for class shares (BRK-A) but users will type
    # the exchange-display dot notation (BRK.A) — normalize before lookup.
    q = query.strip().upper().replace(".", "-")
    q_lower = query.strip().lower()

    # 1. exact ticker match
    if q in index:
        return index[q]

    # 2. alias table (colloquial name -> ticker)
    if q_lower in _ALIAS_TABLE:
        ticker = _ALIAS_TABLE[q_lower]
        if ticker in index:
            return index[ticker]

    # 3. fuzzy title match — only accept if exactly one company's title contains
    #    the query; otherwise this is ambiguous and we refuse to guess.
    matches = [e for e in index.values() if q_lower in e.title.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        candidates = ", ".join(f"{m.ticker} ({m.title})" for m in matches[:5])
        raise ResolutionError(
            f"'{query}' matched {len(matches)} companies, ambiguous: {candidates}..."
        )

    raise ResolutionError(f"'{query}' did not resolve to any known ticker or company.")
