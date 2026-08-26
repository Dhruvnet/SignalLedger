"""Fully mocked — no live SEC access. Patches fiscal_year_matcher functions
at the point year_resolution.py imports them."""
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
        report_date=date(year, 9, 30),  # non-calendar FY on purpose, Apple-shaped
        filing_date=date(year + 1, 1, 15),
        primary_document=f"doc-{year}.htm",
        is_amendment=amendment,
    )


def test_requested_years_confirmed_when_filing_exists(monkeypatch):
    monkeypatch.setattr(year_resolution, "match_fiscal_year", lambda cik, y: _fake_filing(y))

    state = new_state("compare risk factors 2022 vs 2023")
    state["resolved_cik"] = "0000320193"
    state["resolved_years"] = [2022, 2023]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2022, 2023]
    assert "year_resolution_error" not in result or not result.get("year_resolution_error")


def test_requested_year_with_no_filing_is_dropped_not_crashed(monkeypatch):
    def fake_match(cik, y):
        if y == 1999:
            raise NoMatchingFilingError(f"no 10-K for {y}")
        return _fake_filing(y)

    monkeypatch.setattr(year_resolution, "match_fiscal_year", fake_match)

    state = new_state("q")
    state["resolved_cik"] = "0000320193"
    state["resolved_years"] = [2023, 1999]

    result = year_resolution.year_resolution_node(state)

    assert result["resolved_years"] == [2023]
    assert result.get("year_resolution_error")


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

    assert result is state  # passthrough, entity_resolution already failed upstream