from __future__ import annotations

from findocgpt.agents.state import new_state
from findocgpt.agents.year_resolution import make_year_resolution_node


class FakePG:
    """get_ingested_years returns DESCENDING (most recent first), matching
    what year_resolution's [:2] and years[0] logic assumes."""

    def __init__(self, years):
        self._years = sorted(years, reverse=True)

    def get_ingested_years(self, cik):
        return list(self._years)


def _run(years_ingested, *, requested, kind="fiscal", qtype="general",
         trigger=None, search_all=False):
    state = new_state("q")
    state["resolved_cik"] = "0001045810"
    state["query_type"] = qtype
    state["year_kind"] = kind
    state["resolved_years"] = requested
    state["search_all_years"] = search_all
    if trigger is not None:
        state["trigger_ingest_fn"] = trigger
    return make_year_resolution_node(FakePG(years_ingested))(state)


def test_fiscal_year_confirmed_when_ingested():
    r = _run([2022, 2023], requested=[2022])
    assert r["resolved_years"] == [2022]
    assert not r["partial_result"]


def test_fiscal_does_not_widen():
    """REGRESSION GUARD: fiscal must never pull FY+1 (comparative-year risk)."""
    r = _run([2022, 2023], requested=[2022], kind="fiscal")
    assert r["resolved_years"] == [2022]


def test_calendar_widens_to_next_fy():
    """The NVDA 'November 2022 Green500' bug."""
    r = _run([2022, 2023], requested=[2022], kind="calendar")
    assert r["resolved_years"] == [2022, 2023]


def test_calendar_only_y_ingested_no_error():
    r = _run([2022], requested=[2022], kind="calendar")
    assert r["resolved_years"] == [2022]
    assert not r.get("year_resolution_error")
    assert not r["partial_result"]


def test_calendar_none_ingested_triggers_ingest():
    calls = []

    def trig(cik, y):
        calls.append((cik, y))
        return {"status": "pending", "filing_id": None}

    r = _run([], requested=[2022], kind="calendar", trigger=trig)
    assert calls == [("0001045810", 2022)]
    assert r["resolved_years"] == []
    assert r["partial_result"] is True
    assert 2022 in r["ingest_triggers"]


def test_unfiled_year_sets_partial_even_for_non_drift():
    """BUG B regression."""
    r = _run([2023], requested=[2025], qtype="numeric")
    assert r["resolved_years"] == []
    assert r["partial_result"] is True
    assert "2025" in r["partial_result_reason"]


def test_drift_with_one_stated_year_sets_partial():
    """BUG A regression."""
    r = _run([2021, 2022, 2023], requested=[2023], qtype="drift")
    assert r["resolved_years"] == [2023]
    assert r["partial_result"] is True
    assert "need" in r["partial_result_reason"].lower()


def test_drift_no_years_defaults_to_most_recent_two():
    r = _run([2021, 2022, 2023], requested=[], qtype="drift")
    assert r["resolved_years"] == [2022, 2023]
    assert not r["partial_result"]


def test_drift_fewer_than_two_ingested_sets_partial():
    r = _run([2023], requested=[], qtype="drift")
    assert r["resolved_years"] == [2023]
    assert r["partial_result"] is True


def test_no_year_defaults_to_most_recent():
    r = _run([2021, 2022, 2023], requested=[])
    assert r["resolved_years"] == [2023]


def test_no_year_search_all_years():
    r = _run([2021, 2022, 2023], requested=[], search_all=True)
    assert r["resolved_years"] == [2023, 2022, 2021]


def test_no_cik_is_noop():
    state = new_state("q")
    state["resolved_cik"] = None
    out = make_year_resolution_node(FakePG([2023]))(state)
    assert out is state