"""Graph-wiring tests. Mocks tool_bindings config, retriever.retrieve, and
cik_resolver / fiscal_year_matcher so the whole graph runs without network
access. Uses FakeEntailmentChecker for drift's citation-check step -- the
mocked call_llm returns drift-findings JSON, not entailment JSON, so a real
LLMJudgeEntailmentChecker default would misparse it.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from findocgpt.agents import supervisor, tool_bindings
from findocgpt.ingestion.cik_resolver import ResolutionError, ResolvedEntity
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch
from findocgpt.retrieval.rerank import RerankedHit
from findocgpt.verification.citation_checker import FakeEntailmentChecker


@pytest.fixture(autouse=True)
def _patch_tool_binding_table(monkeypatch):
    monkeypatch.setattr(
        tool_bindings,
        "_load_binding_table",
        lambda: {
            "drift_agent": ["get_evidence_pack", "get_prior_year_filing"],
            "supervisor": [],
        },
    )


def _fake_filing(year: int) -> FilingMatch:
    return FilingMatch(
        cik="0000320193",
        accession_number=f"acc-{year}",
        form="10-K",
        report_date=date(year, 9, 30),
        filing_date=date(year + 1, 1, 15),
        primary_document=f"doc-{year}.htm",
        is_amendment=False,
    )


def _fake_hit(chunk_id: str, text: str) -> RerankedHit:
    return RerankedHit(
        chunk_id=chunk_id, filing_id=1, parent_text=text, rerank_score=0.9
    )


def _mocked_llm_json(findings: list[dict]) -> str:
    return json.dumps(findings)


def test_resolution_failure_short_circuits_to_end(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: (_ for _ in ()).throw(ResolutionError("no match")),
    )

    result = supervisor.run_query(
        query="how did risk factors change",
        call_llm=lambda sys, usr: "[]",
        embedder=None,
        pg=None,
        pc=None,
        bm25=None,
        reranker=None,
        company_query="TotallyFakeCompanyXYZ",
    )

    assert result["resolved_cik"] is None
    assert result["partial_result"] is True
    assert result.get("report") is None


def test_drift_query_reaches_drift_agent_end_to_end(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: ResolvedEntity(cik="0000320193", ticker="AAPL", title="Apple Inc."),
    )
    monkeypatch.setattr(
        "findocgpt.agents.year_resolution.match_fiscal_year",
        lambda cik, y: _fake_filing(y),
    )
    monkeypatch.setattr(
        "findocgpt.agents.supervisor.retrieve",
        lambda **kwargs: [
            _fake_hit("c1", "we added new cybersecurity risk disclosures")
        ],
    )

    findings = [
        {
            "category": "new",
            "section": "1C",
            "claim": "we added new cybersecurity risk disclosures",
            "cited_chunk_id": "c1",
        }
    ]

    result = supervisor.run_query(
        query="how did cybersecurity risk language change between 2022 and 2023",
        call_llm=lambda sys, usr: _mocked_llm_json(findings),
        embedder=None,
        pg=None,
        pc=None,
        bm25=None,
        reranker=None,
        company_query="Apple",
        entailment_checker=FakeEntailmentChecker(),
    )

    assert result["resolved_cik"] == "0000320193"
    assert result["query_type"] == "drift"
    assert result.get("report") is not None
    assert result["report"]["citation_accuracy"] == 1.0


def test_non_drift_query_skips_drift_agent(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: ResolvedEntity(cik="0000320193", ticker="AAPL", title="Apple Inc."),
    )
    monkeypatch.setattr(
        "findocgpt.agents.year_resolution.match_fiscal_year",
        lambda cik, y: _fake_filing(y),
    )
    monkeypatch.setattr(
        "findocgpt.agents.supervisor.retrieve",
        lambda **kwargs: [_fake_hit("c1", "revenue was $391 billion")],
    )

    result = supervisor.run_query(
        query="what was Tesla revenue in 2023",
        call_llm=lambda sys, usr: "[]",
        embedder=None,
        pg=None,
        pc=None,
        bm25=None,
        reranker=None,
        company_query="Tesla",
    )

    assert result["query_type"] == "numeric"
    assert result.get("report") is None
    assert result.get("drift_findings") in (None, [])


def test_zero_retrieval_hits_sets_partial_result(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: ResolvedEntity(cik="0000320193", ticker="AAPL", title="Apple Inc."),
    )
    monkeypatch.setattr(
        "findocgpt.agents.year_resolution.match_fiscal_year",
        lambda cik, y: _fake_filing(y),
    )
    monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", lambda **kwargs: [])

    result = supervisor.run_query(
        query="how did risk language change between 2022 and 2023",
        call_llm=lambda sys, usr: "[]",
        embedder=None,
        pg=None,
        pc=None,
        bm25=None,
        reranker=None,
        company_query="Apple",
    )

    # retrieval_node sets partial_result with a "zero chunks" reason first;
    # drift_agent runs after it, independently finds current/prior chunks
    # both empty, and overwrites the reason with its own more specific
    # message. Both nodes correctly detect the failure -- assert on the
    # final state, which is drift_agent's message since it's the last writer.
    assert result["partial_result"] is True
    assert "missing evidence" in result["partial_result_reason"]
