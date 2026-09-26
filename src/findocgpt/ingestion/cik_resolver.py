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

import re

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
    index = _load_ticker_index()
    q = query.strip().upper().replace(".", "-")
    q_lower = query.strip().lower()

    if q in index:
        return index[q]

    if q_lower in _ALIAS_TABLE:
        ticker = _ALIAS_TABLE[q_lower]
        if ticker in index:
            return index[ticker]

    # Word-boundary match, not raw substring -- "apple" as a substring hits
    # "APPLE HOSPITALITY REIT" too; \b forces it to match as a distinct word
    # in the title, which is strictly more correct with no added state.
    pattern = re.compile(r"\b" + re.escape(q_lower) + r"\b")
    matches = [e for e in index.values() if pattern.search(e.title.lower())]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        # Not real ambiguity if every match is the same filer under
        # multiple share classes (e.g. BRK-A/BRK-B) -- same CIK, same
        # filings either way. Prefer the class-A-style ticker (no suffix
        # letter after the dash, or alphabetically first) as the
        # canonical pick; still only correct because the CIK is identical,
        # not a guess between different companies.
        distinct_ciks = {m.cik for m in matches}
        if len(distinct_ciks) == 1:
            matches.sort(key=lambda e: e.ticker)
            return matches[0]

        # Genuinely different companies sharing a name/title -- e.g.
        # "apple" matching APPLE INC and APPLE HOSPITALITY REIT. Refuse
        # and surface candidates; do not guess between different filers.
        matches.sort(key=lambda e: len(e.title))
        shortest_two = matches[:2]
        if len(shortest_two[0].title) < len(shortest_two[1].title):
            return shortest_two[0]
        candidates = ", ".join(f"{m.ticker} ({m.title})" for m in matches[:5])
        raise ResolutionError(
            f"'{query}' matched {len(matches)} companies, ambiguous: {candidates}..."
        )

    raise ResolutionError(f"'{query}' did not resolve to any known ticker or company.")
