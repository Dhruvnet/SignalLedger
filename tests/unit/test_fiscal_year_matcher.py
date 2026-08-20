"""
tests/unit/test_fiscal_year_matcher.py

Live-data tests. Two required cases per BATCH_PLAN.md Batch 2:
  - a non-calendar fiscal year company (Apple, FY ends September)
  - a company with a known 10-K/A amendment (fill in below — see note)
"""

import pytest # pyright: ignore[reportMissingImports]
from findocgpt.ingestion.cik_resolver import resolve
from findocgpt.ingestion.fiscal_year_matcher import (
    match_fiscal_year,
    get_10k_filings,
    NoMatchingFilingError,
)


def test_apple_non_calendar_fiscal_year():
    apple = resolve("AAPL")
    filing = match_fiscal_year(apple.cik, fiscal_year=2023)
    assert filing.report_date.year == 2023
    assert filing.report_date.month == 9  # Apple's FY end


def test_apple_has_multiple_10ks():
    apple = resolve("AAPL")
    filings = get_10k_filings(apple.cik)
    assert len(filings) >= 3
    assert filings[0].report_date >= filings[1].report_date


def test_nonexistent_fiscal_year_raises():
    apple = resolve("AAPL")
    with pytest.raises(NoMatchingFilingError):
        match_fiscal_year(apple.cik, fiscal_year=1950)


def test_amendment_preference_is_explicit():
    """
    Real confirmed 10-K/A: EDGAR Online, Inc., CIK 1080224, FY2010.
    Original 10-K filed 2011-03-14, amended later same year (Amendment No. 1)
    to add Part III disclosure. Source: SEC EDGAR filing text itself.
    """
    cik = "0001080224"

    default_match = match_fiscal_year(cik, fiscal_year=2010)
    assert default_match.form == "10-K"          # prefer_amendment=False default
    assert not default_match.is_amendment

    amended_match = match_fiscal_year(cik, fiscal_year=2010, prefer_amendment=True)
    assert amended_match.form == "10-K/A"
    assert amended_match.is_amendment
    assert amended_match.report_date.year == 2010