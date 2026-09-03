from __future__ import annotations

from datetime import date

import pytest

from findocgpt.agents import year_resolution
from findocgpt.agents.state import new_state
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch, NoMatchingFilingError


def _fake_filing(year: int, cik="0000320193", amendment=False) -> FilingMatch:
    return FilingMatch(
        cik=cik,
        accession_number=f"acc-{year}",
        form="10-K/A" if amendment else "10-K",
        report_date=date(year, 9, 30),
        filing_date=date(year + 1, 1, 15),
        primary_document=f"doc-{year}.htm",
        is_amendment=amendment,
    )


def test_requested_years_confirmed_when_filing_exists(monkeypatch):
    monkeypatch.setattr(year_resolution, "match_fiscal_year", lambda cik, y: _fake_filing(y))

    state = new_state("compare risk factors 2022 vs 2023")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "drift"
    state["resolved_years"] = [2022, 2023]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2022, 2023]
    assert not result.get("partial_result")


def test_requested_year_with_no_filing_is_dropped_not_crashed(monkeypatch):
    def fake_match(cik, y):
        if y == 1999:
            raise NoMatchingFilingError(f"no 10-K for {y}")
        return _fake_filing(y)

    monkeypatch.setattr(year_resolution, "match_fiscal_year", fake_match)

    state = new_state("q")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "general"
    state["resolved_years"] = [2023, 1999]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2023]
    assert result.get("year_resolution_error")
    assert not result.get("partial_result")  # 1 confirmed year is enough for non-drift


def test_drift_query_no_years_defaults_to_most_recent_two(monkeypatch):
    filings = [_fake_filing(2021), _fake_filing(2022), _fake_filing(2023)]
    monkeypatch.setattr(year_resolution, "get_10k_filings", lambda cik: filings)

    state = new_state("how did risk language change")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "drift"
    state["resolved_years"] = []

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2022, 2023]
    assert not result.get("partial_result")


def test_drift_query_fewer_than_two_filings_sets_partial_result(monkeypatch):
    monkeypatch.setattr(year_resolution, "get_10k_filings", lambda cik: [_fake_filing(2023)])

    state = new_state("how did risk language change")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "drift"
    state["resolved_years"] = []

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2023]
    assert result["partial_result"] is True


def test_no_cik_is_noop_not_crash():
    state = new_state("q")
    state["resolved_cik"] = None

    result = year_resolution.year_resolution_node(state)

    assert result is state


# --- new: regression tests for the two bugs found in audit ---

def test_drift_with_exactly_one_stated_year_sets_partial_not_silent(monkeypatch):
    """BUG A regression. Previously: resolved_years=[2023], no partial_result,
    drift_agent got a 1-year diff with no warning anywhere."""
    monkeypatch.setattr(year_resolution, "match_fiscal_year", lambda cik, y: _fake_filing(y))

    state = new_state("how did risk language change since 2023")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "drift"
    state["resolved_years"] = [2023]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2023]
    assert result["partial_result"] is True
    assert "need" in result["partial_result_reason"].lower()


def test_unfiled_year_sets_partial_result_even_when_years_were_requested(monkeypatch):
    """BUG B regression. FY2025-not-ingested case from ADDITION.md §3.4.
    Previously: resolved_years=[], year_resolution_error set, but
    partial_result silently stayed False/unset — pipeline continued as if
    fine. Applies to non-drift queries too, not just drift."""
    def fake_match(cik, y):
        raise NoMatchingFilingError(f"FY{y} not yet ingested for {cik}")

    monkeypatch.setattr(year_resolution, "match_fiscal_year", fake_match)

    state = new_state("what was Apple's net income in fiscal 2025")
    state["resolved_cik"] = "0000320193"
    state["query_type"] = "numeric"
    state["resolved_years"] = [2025]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == []
    assert result["partial_result"] is True
    assert "2025" in result["partial_result_reason"]