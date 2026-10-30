"""Mocks cik_resolver.resolve -- the real function this module imports."""
from __future__ import annotations
from findocgpt.agents import entity_resolution
from findocgpt.agents.state import new_state


def _node():
    return entity_resolution.make_entity_resolution_node(
        lambda system, user: '{"company": null}'
    )
    
from findocgpt.ingestion.cik_resolver import ResolutionError, ResolvedEntity


def test_successful_resolution_populates_state(monkeypatch):
    fake_entity = ResolvedEntity(cik="0000320193", ticker="AAPL", title="Apple Inc.")
    monkeypatch.setattr(entity_resolution, "resolve", lambda q: fake_entity)

    state = new_state("q")
    state["company_query"] = "Apple"

    result = _node()(state)

    assert result["resolved_cik"] == "0000320193"
    assert result["resolution_error"] is None


def test_failed_resolution_sets_error_not_crash(monkeypatch):
    def fake_resolve(q):
        raise ResolutionError(f"'{q}' did not resolve to any known ticker or company.")

    monkeypatch.setattr(entity_resolution, "resolve", fake_resolve)

    state = new_state("q")
    state["company_query"] = "TotallyMadeUpCompanyXYZ"

    result = _node()(state)

    assert result["resolved_cik"] is None
    assert "did not resolve" in result["resolution_error"]


def test_ambiguous_resolution_sets_error_with_candidates(monkeypatch):
    def fake_resolve(q):
        raise ResolutionError(f"'{q}' matched 3 companies, ambiguous: A, B, C...")

    monkeypatch.setattr(entity_resolution, "resolve", fake_resolve)

    state = new_state("q")
    state["company_query"] = "Berkshire"

    result = _node()(state)

    assert result["resolved_cik"] is None
    assert "ambiguous" in result["resolution_error"]


def test_falls_back_to_query_when_no_company_query_set(monkeypatch):
    captured = {}

    def fake_resolve(q):
        captured["q"] = q
        return ResolvedEntity(
            cik="0000320193",
            ticker="AAPL",
            title="Apple Inc.",
        )

    monkeypatch.setattr(entity_resolution, "resolve", fake_resolve)

    state = new_state("Apple")

    node = entity_resolution.make_entity_resolution_node(
        lambda system, user: '{"company": "Apple"}'
    )
    node(state)

    assert captured["q"] == "Apple"


def test_trace_logged_on_success(monkeypatch):
    monkeypatch.setattr(
        entity_resolution,
        "resolve",
        lambda q: ResolvedEntity(
            cik="0000320193",
            ticker="AAPL",
            title="Apple Inc.",
        ),
    )

    state = new_state("Apple")

    node = entity_resolution.make_entity_resolution_node(
        lambda system, user: '{"company": "Apple"}'
    )
    result = node(state)

    assert len(result["agent_trace"]) == 1
    assert "cik=0000320193" in result["agent_trace"][0]["output_summary"]
