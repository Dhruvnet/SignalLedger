"""
src/findocgpt/ingestion/fiscal_year_matcher.py

Given a resolved CIK, find the right 10-K filing for a requested fiscal year.

Real bugs this exists to prevent:
  - matching on filingDate instead of reportDate breaks for late filers
  - assuming filingDate.year == fiscal_year breaks for non-calendar FY companies
    (Apple's FY ends in September)
  - 10-K/A amendments exist and silently preferring one over the other without
    logging the choice breaks reproducibility
  - data.sec.gov's submissions endpoint caps `filings.recent` at ~1000 entries;
    for high-filing-volume companies (JPM's 8-K/proxy cadence, for example) an
    older 10-K can age out of that window within a couple of years. Older
    filings live in paginated files under `filings.files` — hit live during
    Batch 3 testing (JPM FY2023 raised NoMatchingFilingError despite the
    filing existing). Fixed here with a paginated fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from findocgpt.ingestion.sec_client import get_json, SECClientError

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_SUBMISSIONS_FILES_BASE = "https://data.sec.gov/submissions"
_TEN_K_FORMS = {"10-K", "10-K/A"}


@dataclass(frozen=True)
class FilingMatch:
    cik: str
    accession_number: str
    form: str                 # "10-K" or "10-K/A"
    report_date: date         # fiscal period covered — this is what we match on
    filing_date: date         # submission date — NOT used for fiscal-year matching
    primary_document: str     # filename, used to build the document fetch URL
    is_amendment: bool


class NoMatchingFilingError(Exception):
    pass


def _extract_10k_matches(block: dict, cik: str) -> list[FilingMatch]:
    """Pull 10-K/10-K/A rows out of a submissions block — works for both the
    `filings.recent` block and each paginated `filings.files[i]` block, which
    share the same column-array shape."""
    forms = block.get("form", [])
    accessions = block.get("accessionNumber", [])
    report_dates = block.get("reportDate", [])
    filing_dates = block.get("filingDate", [])
    primary_docs = block.get("primaryDocument", [])

    matches: list[FilingMatch] = []
    for i, form in enumerate(forms):
        if form not in _TEN_K_FORMS:
            continue
        if not report_dates[i]:  # some paginated entries have blank reportDate
            continue
        matches.append(
            FilingMatch(
                cik=cik,
                accession_number=accessions[i],
                form=form,
                report_date=date.fromisoformat(report_dates[i]),
                filing_date=date.fromisoformat(filing_dates[i]),
                primary_document=primary_docs[i],
                is_amendment=(form == "10-K/A"),
            )
        )
    return matches


def get_10k_filings(cik: str, include_paginated: bool = False) -> list[FilingMatch]:
    """Fetch 10-K / 10-K/A filings for a company, newest first.

    By default only scans `filings.recent` (fast path, covers the common case).
    Set include_paginated=True to also walk `filings.files` — needed for older
    fiscal years on high-filing-volume companies where `recent` no longer
    reaches back far enough. match_fiscal_year() does this automatically as a
    fallback, so callers usually don't need to set this directly.
    """
    url = _SUBMISSIONS_URL.format(cik=cik)
    data = get_json(url)
    filings_block = data.get("filings", {})

    matches = _extract_10k_matches(filings_block.get("recent", {}), cik)

    if include_paginated:
        for file_ref in filings_block.get("files", []):
            file_name = file_ref.get("name")
            if not file_name:
                continue
            page_url = f"{_SUBMISSIONS_FILES_BASE}/{file_name}"
            try:
                page_data = get_json(page_url)
            except SECClientError:
                # a single bad/missing page shouldn't kill the whole lookup —
                # skip it, we may still find the target year in another page
                continue
            matches.extend(_extract_10k_matches(page_data, cik))

    matches.sort(key=lambda m: m.report_date, reverse=True)
    return matches


def match_fiscal_year(
    cik: str,
    fiscal_year: int,
    prefer_amendment: bool = False,
) -> FilingMatch:
    """Find the 10-K covering the given fiscal year.

    Matches on report_date.year, NOT filing_date.year — this is the fix for
    non-calendar-FY companies (DESIGN.md §2 gotcha #3).

    If both an original 10-K and a 10-K/A exist for the same fiscal year,
    `prefer_amendment` decides which one wins. The choice is explicit and
    returned in the result (via `is_amendment`) so it can be logged per-filing
    for reproducibility — never silently pick one (DESIGN.md §2 gotcha #4).

    Tries the fast path first (`filings.recent` only); if nothing matches,
    retries with paginated history included before giving up — see module
    docstring for why this matters on high-filing-volume companies.
    """
    candidates = [
        m for m in get_10k_filings(cik) if m.report_date.year == fiscal_year
    ]

    if not candidates:
        candidates = [
            m for m in get_10k_filings(cik, include_paginated=True)
            if m.report_date.year == fiscal_year
        ]

    if not candidates:
        raise NoMatchingFilingError(
            f"No 10-K or 10-K/A found for CIK {cik}, fiscal year {fiscal_year} "
            f"(checked both recent and paginated filing history). "
            f"Note: matching is on report_date (fiscal period), not filing_date — "
            f"if this company has a non-calendar fiscal year, double check the year "
            f"you're requesting is the fiscal year, not the filing year."
        )

    originals = [m for m in candidates if not m.is_amendment]
    amendments = [m for m in candidates if m.is_amendment]

    if prefer_amendment and amendments:
        return amendments[0]
    if originals:
        return originals[0]
    return amendments[0]  # only an amendment exists, still explicit