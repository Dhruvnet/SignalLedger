"""
src/findocgpt/ingestion/fiscal_year_matcher.py

Given a resolved CIK, find the right 10-K filing for a requested fiscal year.

Two real bugs this exists to prevent (DESIGN.md §2, gotchas #2-4):
  - matching on filingDate instead of reportDate breaks for late filers
  - assuming filingDate.year == fiscal_year breaks for non-calendar FY companies
    (Apple's FY ends in September)
  - 10-K/A amendments exist and silently preferring one over the other without
    logging the choice breaks reproducibility
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from findocgpt.ingestion.sec_client import get_json

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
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


def get_10k_filings(cik: str) -> list[FilingMatch]:
    """Fetch all 10-K / 10-K/A filings for a company, newest first."""
    url = _SUBMISSIONS_URL.format(cik=cik)
    data = get_json(url)

    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    report_dates = recent.get("reportDate", [])
    filing_dates = recent.get("filingDate", [])
    primary_docs = recent.get("primaryDocument", [])

    matches: list[FilingMatch] = []
    for i, form in enumerate(forms):
        if form not in _TEN_K_FORMS:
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
    """
    candidates = [
        m for m in get_10k_filings(cik)
        if m.report_date.year == fiscal_year
    ]

    if not candidates:
        raise NoMatchingFilingError(
            f"No 10-K or 10-K/A found for CIK {cik}, fiscal year {fiscal_year}. "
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