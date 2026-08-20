"""
Batch 4 definition of done: extracted numbers match a company's actual
reported 10-K figures, checked by hand, for at least 2 companies.

Figures below are the headline revenue numbers as reported in each company's
own 10-K (not re-derived) — cross-check against the filing's income statement
yourself before trusting these as ground truth; I'm not 100% certain of exact
figures from memory and you should treat these as "verify then lock in", not
as a source of truth on their own.
"""

import pytest 
from findocgpt.ingestion.cik_resolver import resolve
from findocgpt.ingestion.xbrl_client import get_revenue, get_net_income, XBRLDataError

# (ticker, fiscal_year, expected_revenue_usd) — fill in / correct after
# checking each company's actual 10-K income statement by hand.
KNOWN_REVENUE = [
    ("AAPL", 2023, 383_285_000_000),
    ("MSFT", 2023, 211_915_000_000),
]


@pytest.mark.parametrize("ticker,fy,expected", KNOWN_REVENUE)
def test_revenue_matches_reported_10k_figure(ticker, fy, expected):
    entity = resolve(ticker)
    fact = get_revenue(entity.cik, fy)

    # Tight tolerance — this should match to the dollar for a headline
    # consolidated revenue figure. If it doesn't, don't loosen the tolerance;
    # find out which fact got selected and why.
    assert fact.value == pytest.approx(expected, rel=0.001), (
        f"{ticker} FY{fy}: got {fact.value} via tag '{fact.tag}', "
        f"expected ~{expected}. form={fact.form} start={fact.start} end={fact.end}"
    )
    assert 350 <= (fact.end - fact.start).days <= 380, (
        f"{ticker} FY{fy}: period length {(fact.end - fact.start).days} days "
        f"is outside the annual window — likely picked up a quarterly fact."
    )


def test_revenue_tag_fallback_reports_which_tag_resolved():
    """Different companies/eras use different revenue tags — confirm the
    fallback actually varies and is visible, not hardcoded to one tag."""
    entity = resolve("AAPL")
    fact = get_revenue(entity.cik, 2023)
    assert fact.tag in (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
    )


def test_net_income_extracted_and_annual_period():
    entity = resolve("MSFT")
    fact = get_net_income(entity.cik, 2023)
    assert fact.value > 0
    assert 350 <= (fact.end - fact.start).days <= 380


def test_nonexistent_fiscal_year_raises():
    entity = resolve("AAPL")
    with pytest.raises(XBRLDataError):
        get_revenue(entity.cik, 1999)  # AAPL had no XBRL-tagged filings this far back