# """Graph-wiring tests. Builds the real graph via build_graph + run_query.
# Mocks: entity_resolution.resolve, supervisor.retrieve, a fake pg, and a
# call_llm that answers by prompt (decomposer gets decomposer JSON, every
# other node gets `other`). No network.
# """

# from __future__ import annotations

# import json
# from types import SimpleNamespace

# import pytest

# from findocgpt.agents import supervisor, tool_bindings
# from findocgpt.ingestion.cik_resolver import ResolutionError, ResolvedEntity
# from findocgpt.retrieval.retriever import RetrievalConfig
# from findocgpt.verification.citation_checker import FakeEntailmentChecker

# CIK = "0000320193"


# @pytest.fixture(autouse=True)
# def _patch_env(monkeypatch):
#     monkeypatch.setattr(
#         tool_bindings,
#         "_load_binding_table",
#         lambda: {
#             "drift_agent": ["get_evidence_pack", "get_prior_year_filing"],
#             "supervisor": [],
#         },
#     )
#     # run_query dumps a trace file after each run; keep tests off disk
#     monkeypatch.setattr("findocgpt.agents.supervisor.dump_trace", lambda r: "x")


# class _FakePG:
#     """Only the methods the graph calls."""

#     def get_ingested_years(self, cik):
#         return [2023, 2022]  # newest first

#     def get_fiscal_years_for_filing_ids(self, ids):
#         # test hits use filing_id == fiscal year when year matters
#         return {i: (i if i >= 2000 else 2023) for i in ids}

#     def get_cik_for_filing_ids(self, ids):
#         return {i: CIK for i in ids}


# def _fake_hit(chunk_id: str, text: str, score: float = 0.9, filing_id: int = 1):
#     # Append ':8' so chunk_id starts with the test's id (e.g. 'b0:8') and
#     # split(':')[1] is '8', preventing IndexError in synthesis._drop_junk.
#     cid = chunk_id if ":" in chunk_id else f"{chunk_id}:8"
#     return SimpleNamespace(
#         chunk_id=cid,
#         filing_id=filing_id,
#         parent_text=text,
#         rerank_score=score,
#         parent_chunk_id=None,
#         child_text=None,
#     )


# def _llm(decomposer_payload: dict, other: str = "[]"):
#     def call(system: str, user: str) -> str:
#         if "financial query analyzer" in system:
#             return json.dumps(decomposer_payload)
#         return other

#     return call


# def _run(query, llm, company_query="Apple"):
#     compiled = supervisor.build_graph(
#         llm,
#         None,
#         _FakePG(),
#         None,
#         None,
#         None,
#         retrieval_config=RetrievalConfig(),
#         entailment_checker=FakeEntailmentChecker(),
#     ).compile()
#     return supervisor.run_query(query, compiled, company_query=company_query)


# def _patch_entity(monkeypatch):
#     monkeypatch.setattr(
#         "findocgpt.agents.entity_resolution.resolve",
#         lambda q: ResolvedEntity(cik=CIK, ticker="AAPL", title="Apple Inc."),
#     )


# _DRIFT_PAYLOAD = {
#     "query_type": "drift",
#     "comparison": ["FY2022", "FY2023"],
#     "years": [2022, 2023],
# }


# def test_resolution_failure_short_circuits_to_end(monkeypatch):
#     monkeypatch.setattr(
#         "findocgpt.agents.entity_resolution.resolve",
#         lambda q: (_ for _ in ()).throw(ResolutionError("no match")),
#     )

#     result = _run(
#         "how did risk factors change",
#         _llm({"query_type": "general"}),
#         company_query="TotallyFakeCompanyXYZ",
#     )

#     assert result["resolved_cik"] is None
#     assert result["partial_result"] is True
#     assert result.get("report") is None


# def test_drift_query_reaches_drift_agent_end_to_end(monkeypatch):
#     _patch_entity(monkeypatch)
#     # one distinct chunk per fiscal year; filing_id == year so the fake pg
#     # stamps the right year and chunk_id dedupe does not merge them
#     def fake_retrieve(**kw):
#         y = kw["filters"]["fiscal_year"]
#         text = (
#             "we added new cybersecurity risk disclosures"
#             if y == 2023
#             else "general operational risk disclosures only"
#         )
#         return [_fake_hit(f"c{y}", text, filing_id=y)]

#     monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", fake_retrieve)
#     findings = [
#         {
#             "category": "new",
#             "section": "1C",
#             "claim": "we added new cybersecurity risk disclosures",
#             "cited_chunk_id": "c2023",
#         }
#     ]

#     result = _run(
#         "how did cybersecurity risk language change between 2022 and 2023",
#         _llm(_DRIFT_PAYLOAD, other=json.dumps(findings)),
#     )

#     assert result["resolved_cik"] == CIK
#     assert result["query_type"] == "drift"
#     report = result.get("report")
#     assert report is not None
#     assert report["years_compared"] == [2022, 2023]
#     # wiring only: the finding reached the checker. Whether it passes
#     # entailment is the checker's job (test_citation_checker / test_drift_agent).
#     assert len(report["findings_passed"]) + len(report["findings_flagged"]) == 1


# def test_non_drift_query_skips_drift_agent(monkeypatch):
#     _patch_entity(monkeypatch)
#     monkeypatch.setattr(
#         "findocgpt.agents.supervisor.retrieve",
#         lambda **kwargs: [_fake_hit("c1", "revenue was $391 billion")],
#     )

#     # general, not numeric: numeric path runs XBRL verification (network)
#     result = _run(
#         "describe Apple's revenue sources",
#         _llm({"query_type": "general", "years": []}),
#     )

#     assert result["query_type"] == "general"
#     assert result.get("report") is None
#     assert result.get("drift_findings") in (None, [])


# def test_zero_retrieval_hits_sets_partial_result(monkeypatch):
#     _patch_entity(monkeypatch)
#     monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", lambda **kwargs: [])

#     result = _run(
#         "how did risk language change between 2022 and 2023",
#         _llm(_DRIFT_PAYLOAD),
#     )

#     # retrieval_node sets "zero chunks" first; drift_agent runs after,
#     # finds both years empty and overwrites with its own reason. Last
#     # writer wins.
#     assert result["partial_result"] is True
#     assert "missing evidence" in result["partial_result_reason"]


# def test_multi_fact_sub_queries_each_retrieved_and_ranked_separately(monkeypatch):
#     """Regression: two-fact question (Amazon stores + employees). Each
#     sub-query must run its own retrieval, no shared hint, and its best
#     chunk must not be buried under the other sub-query's chunks."""
#     _patch_entity(monkeypatch)
#     queries: list[str] = []
#     rerank_queries: list[str] = []

#     def fake_retrieve(**kw):
#         queries.append(kw["query"])
#         rerank_queries.append(kw["rerank_query"])
#         tag, base = ("a", 0.9) if "stores" in kw["rerank_query"] else ("b", 0.1)
#         return [
#             _fake_hit(f"{tag}{i}", f"{tag} text {i}", base - i * 0.01)
#             for i in range(4)
#         ]

#     monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", fake_retrieve)

#     result = _run(
#         "how many physical stores and employees does the company have",
#         _llm(
#             {
#                 "query_type": "general",
#                 "years": [],
#                 "search_hint": "kw",
#                 "sub_queries": [
#                     "How many physical stores?",
#                     "How many employees?",
#                 ],
#             }
#         ),
#     )

#     assert len(set(rerank_queries)) == 2  # one retrieval per sub-query
#     assert all("kw" not in q for q in queries)  # shared hint dropped
#     ids = [c["chunk_id"].split(":")[0] for c in result["evidence_pack"]["chunks"]]
#     assert ids.index("b0") < 2  # old global ranking put b0 at index 4

# def test_sub_query_years_scope_each_sub_query_to_its_own_year(monkeypatch):
#     _patch_entity(monkeypatch)
#     calls = []

#     def fake_retrieve(**kw):
#         fy = kw["filters"]["fiscal_year"]
#         calls.append((kw["rerank_query"], fy))
#         return [_fake_hit(f"x{len(calls)}", "t", filing_id=fy)]

#     monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", fake_retrieve)

#     _run(
#         "stores in 2022 and employees in 2023",
#         _llm(
#             {
#                 "query_type": "general",
#                 "years": [2022, 2023],
#                 "sub_queries": ["How many physical stores?", "How many employees?"],
#                 "sub_query_years": [[2022], [2023]],
#             }
#         ),
#     )

#     assert set(calls) == {
#         ("How many physical stores?", 2022),
#         ("How many employees?", 2023),
#     }




"""Graph-wiring tests. Builds the real graph via build_graph + run_query.
Mocks: entity_resolution.resolve, supervisor.retrieve, a fake pg, and a
call_llm that answers by prompt (decomposer gets decomposer JSON, every
other node gets `other`). No network.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from findocgpt.agents import supervisor, tool_bindings
from findocgpt.ingestion.cik_resolver import ResolutionError, ResolvedEntity
from findocgpt.retrieval.retriever import RetrievalConfig
from findocgpt.verification.citation_checker import FakeEntailmentChecker

CIK = "0000320193"


@pytest.fixture(autouse=True)
def _patch_env(monkeypatch):
    monkeypatch.setattr(
        tool_bindings,
        "_load_binding_table",
        lambda: {
            "drift_agent": ["get_evidence_pack"],
            "supervisor": [],
        },
    )
    # run_query dumps a trace file after each run; keep tests off disk
    # monkeypatch.setattr("findocgpt.agents.supervisor.dump_trace", lambda r: "x")


class _FakePG:
    """Only the methods the graph calls."""

    empty_drift_sections = False

    def get_ingested_years(self, cik):
        return [2023, 2022]  # newest first

    def get_fiscal_years_for_filing_ids(self, ids):
        # test hits use filing_id == fiscal year when year matters
        return {i: (i if i >= 2000 else 2023) for i in ids}

    def get_cik_for_filing_ids(self, ids):
        return {i: CIK for i in ids}

    def get_filing_ids(self, cik, fiscal_year):
        return [fiscal_year]

    def get_chunks_for_filings_by_item(self, filing_ids, item_keys, chunk_type="child"):
        if self.empty_drift_sections:
            return []
        records = []
        for year in filing_ids:
            text = (
                "We added new cybersecurity risk disclosures about third-party vendors."
                if year == 2023
                else "Operational cybersecurity risk could disrupt services."
            )
            records.append(SimpleNamespace(
                chunk_id=f"drift:{year}:1C:child:0001", filing_id=year,
                content=text, item_key="1C", section_title="Cybersecurity",
                parent_chunk_id=None,
            ))
        return records


def _fake_hit(chunk_id: str, text: str, score: float = 0.9, filing_id: int = 1):
    # Append ':8' so chunk_id starts with the test's id (e.g. 'b0:8') and
    # split(':')[1] is '8', preventing IndexError in synthesis._drop_junk.
    cid = chunk_id if ":" in chunk_id else f"{chunk_id}:8"
    return SimpleNamespace(
        chunk_id=cid,
        filing_id=filing_id,
        parent_text=text,
        rerank_score=score,
        parent_chunk_id=None,
        child_text=None,
    )


def _llm(decomposer_payload: dict, other: str = "[]"):
    def call(system: str, user: str) -> str:
        if "financial query analyzer" in system:
            return json.dumps(decomposer_payload)
        return other

    return call

class _FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]
    
def _run(query, llm, company_query="Apple"):
    compiled = supervisor.build_graph(
        llm,
        _FakeEmbedder(),
        _FakePG(),
        None,
        None,
        None,
        retrieval_config=RetrievalConfig(),
        entailment_checker=FakeEntailmentChecker(),
    ).compile()
    return supervisor.run_query(query, compiled, company_query=company_query)


def _patch_entity(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: ResolvedEntity(cik=CIK, ticker="AAPL", title="Apple Inc."),
    )


_DRIFT_PAYLOAD = {
    "query_type": "drift",
    "comparison": ["FY2022", "FY2023"],
    "years": [2022, 2023],
}


def test_resolution_failure_short_circuits_to_end(monkeypatch):
    monkeypatch.setattr(
        "findocgpt.agents.entity_resolution.resolve",
        lambda q: (_ for _ in ()).throw(ResolutionError("no match")),
    )

    result = _run(
        "how did risk factors change",
        _llm({"query_type": "general"}),
        company_query="TotallyFakeCompanyXYZ",
    )

    assert result["resolved_cik"] is None
    assert result["partial_result"] is True
    assert result.get("report") is None


def test_drift_query_reaches_drift_agent_end_to_end(monkeypatch):
    _patch_entity(monkeypatch)
    result = _run(
        "how did cybersecurity risk language change between 2022 and 2023",
        _llm(
            _DRIFT_PAYLOAD,
            other=json.dumps({"claim": "We added new cybersecurity risk disclosures about third-party vendors."}),
        ),
    )

    assert result["resolved_cik"] == CIK
    assert result["query_type"] == "drift"
    report = result.get("report")
    assert report is not None
    assert report["years_compared"] == [2022, 2023]
    assert report["coverage"]["prior_units"] > 0
    assert report["coverage"]["prior_units"] > 0
    assert report["coverage"]["current_units"] > 0


def test_non_drift_query_skips_drift_agent(monkeypatch):
    _patch_entity(monkeypatch)
    monkeypatch.setattr(
        "findocgpt.agents.supervisor.retrieve",
        lambda **kwargs: [_fake_hit("c1", "revenue was $391 billion")],
    )

    # general, not numeric: numeric path runs XBRL verification (network)
    result = _run(
        "describe Apple's revenue sources",
        _llm({"query_type": "general", "years": []}),
    )

    assert result["query_type"] == "general"
    assert result.get("report") is None
    assert result.get("drift_findings") in (None, [])


def test_missing_full_drift_sections_sets_partial_result(monkeypatch):
    _patch_entity(monkeypatch)
    _FakePG.empty_drift_sections = True

    result = _run(
        "how did risk language change between 2022 and 2023",
        _llm(_DRIFT_PAYLOAD),
    )

    assert result["partial_result"] is True
    assert result["partial_result_reason"] == (
        "missing evidence for one side of the comparison (current=0 prior=0)"
    )
    _FakePG.empty_drift_sections = False


def test_multi_fact_sub_queries_each_retrieved_and_ranked_separately(monkeypatch):
    """Regression: two-fact question (Amazon stores + employees). Each
    sub-query must run its own retrieval, no shared hint, and its best
    chunk must not be buried under the other sub-query's chunks."""
    _patch_entity(monkeypatch)
    queries: list[str] = []
    rerank_queries: list[str] = []

    def fake_retrieve(**kw):
        queries.append(kw["query"])
        rerank_queries.append(kw["rerank_query"])
        tag, base = ("a", 0.9) if "stores" in kw["rerank_query"] else ("b", 0.1)
        return [
            _fake_hit(f"{tag}{i}", f"{tag} text {i}", base - i * 0.01)
            for i in range(4)
        ]

    monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", fake_retrieve)

    result = _run(
        "how many physical stores and employees does the company have",
        _llm(
            {
                "query_type": "general",
                "years": [],
                "search_hint": "kw",
                "sub_queries": [
                    "How many physical stores?",
                    "How many employees?",
                ],
            }
        ),
    )

    assert len(set(rerank_queries)) == 2  # one retrieval per sub-query
    assert all("kw" not in q for q in queries)  # shared hint dropped
    ids = [c["chunk_id"].split(":")[0] for c in result["evidence_pack"]["chunks"]]
    assert ids.index("b0") < 2  # old global ranking put b0 at index 4

def test_sub_query_years_scope_each_sub_query_to_its_own_year(monkeypatch):
    _patch_entity(monkeypatch)
    calls = []

    def fake_retrieve(**kw):
        fy = kw["filters"]["fiscal_year"]
        calls.append((kw["rerank_query"], fy))
        return [_fake_hit(f"x{len(calls)}", "t", filing_id=fy)]

    monkeypatch.setattr("findocgpt.agents.supervisor.retrieve", fake_retrieve)

    _run(
        "stores in 2022 and employees in 2023",
        _llm(
            {
                "query_type": "general",
                "years": [2022, 2023],
                "sub_queries": ["How many physical stores?", "How many employees?"],
                "sub_query_years": [[2022], [2023]],
            }
        ),
    )

    assert set(calls) == {
        ("How many physical stores?", 2022),
        ("How many employees?", 2023),
    }
