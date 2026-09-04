"""Supervisor -- routes only, no data tools bound. DESIGN.md section 8.2.
Pipeline order: entity_resolution -> query_decomposer -> year_resolution
-> retrieval -> drift_agent (conditional) -> END.
"""

from __future__ import annotations

from typing import Callable

from langgraph.graph import END, StateGraph

from findocgpt.agents.drift_agent import DriftAgent
from findocgpt.agents.entity_resolution import entity_resolution_node
from findocgpt.agents.query_decomposer import query_decomposer_node
from findocgpt.agents.state import FinDocState, new_state
from findocgpt.agents.synthesis import synthesis_node
from findocgpt.agents.answer_verifier import answer_verifier_node
from findocgpt.agents.tool_bindings import get_tools_for_agent
from findocgpt.agents.year_resolution import year_resolution_node
from findocgpt.retrieval.retriever import (
    RetrievalConfig,
    load_retrieval_config,
    retrieve,
)
from findocgpt.verification.citation_checker import EntailmentChecker


def _route_after_resolution(state: FinDocState) -> str:
    if state.get("resolved_cik") is None:
        return "resolution_failed"
    return "year_resolution"


def _route_after_year_resolution(state: FinDocState) -> str:
    # year_resolution.py now owns the "enough years" decision per query_type
    # (drift=2, else=1). If it already flagged partial_result, don't burn
    # retrieval calls on a request that's already doomed -- drift_agent
    # would just catch it later and overwrite the reason (see Progress.md
    # known-issue on partial_result_reason ordering).
    if state.get("partial_result"):
        return "end"
    return "retrieval"


def _resolution_failed_node(state: FinDocState) -> FinDocState:
    state["partial_result"] = True
    state["partial_result_reason"] = (
        state.get("resolution_error") or "entity resolution failed"
    )
    return state


def _hit_to_chunk_dict(hit, fiscal_year: int) -> dict:
    return {
        "chunk_id": hit.chunk_id,
        "filing_id": hit.filing_id,
        "text": hit.parent_text,
        "score": hit.rerank_score,
        "fiscal_year": fiscal_year,
    }


def make_retrieval_node(
    embedder, pg, pc, bm25, reranker, config: RetrievalConfig | None = None
):
    config = config or load_retrieval_config()

    def retrieval_node(state: FinDocState) -> FinDocState:
        cik = state.get("resolved_cik")
        years = state.get("resolved_years") or []

        if not years:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "retrieval node: no resolved_years to filter on"
            )
            return state

        all_chunks = []
        for year in years:
            for sub_q in state.get("sub_queries") or [state["query"]]:
                hits = retrieve(
                    query=sub_q,
                    embedder=embedder,
                    pg=pg,
                    pc=pc,
                    bm25=bm25,
                    reranker=reranker,
                    config=config,
                    filters={"cik": cik, "fiscal_year": year},
                )
                all_chunks.extend(_hit_to_chunk_dict(h, year) for h in hits)

        if not all_chunks:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"retrieval returned zero chunks for cik={cik} years={years}"
            )

        seen = set()
        deduped_chunks = []
        for c in all_chunks:
            if c["chunk_id"] not in seen:
                seen.add(c["chunk_id"])
                deduped_chunks.append(c)
        state["evidence_pack"] = {"chunks": deduped_chunks}
        return state

    return retrieval_node


def build_graph(
    call_llm: Callable[[str, str], str],
    embedder,
    pg,
    pc,
    bm25,
    reranker,
    retrieval_config: RetrievalConfig | None = None,
    entailment_checker: EntailmentChecker | None = None,
) -> StateGraph:
    """entailment_checker: injected separately from call_llm so tests (and
    any future non-LLM entailment path) don't have to make one callable
    serve two structurally different prompts. Defaults to None, which
    DriftAgent turns into a real LLMJudgeEntailmentChecker(call_llm)."""
    assert (
        get_tools_for_agent("supervisor") == []
    ), "supervisor must have zero bound tools (section 8.2)"

    drift_agent = DriftAgent(call_llm=call_llm, entailment_checker=entailment_checker)
    retrieval_node = make_retrieval_node(
        embedder, pg, pc, bm25, reranker, retrieval_config
    )

    graph = StateGraph(FinDocState)
    graph.add_node("entity_resolution", entity_resolution_node)
    graph.add_node("query_decomposer", query_decomposer_node)
    graph.add_node("resolution_failed", _resolution_failed_node)
    graph.add_node("year_resolution", year_resolution_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("drift_agent", drift_agent.run)

    graph.set_entry_point("entity_resolution")
    graph.add_edge("entity_resolution", "query_decomposer")
    graph.add_conditional_edges(
        "query_decomposer",
        _route_after_resolution,
        {
            "resolution_failed": "resolution_failed",
            "year_resolution": "year_resolution",
        },
    )
    graph.add_edge("resolution_failed", END)
    graph.add_conditional_edges(
        "year_resolution",
        _route_after_year_resolution,
        {"end": END, "retrieval": "retrieval"},
    )
    graph.add_node("synthesis", synthesis_node(call_llm))
    graph.add_node(
        "answer_verifier", answer_verifier_node(call_llm, entailment_checker)
    )

    def _route_after_retrieval(state: FinDocState) -> str:
        return "drift_agent" if state.get("query_type") == "drift" else "synthesis"

    graph.add_conditional_edges(
        "retrieval",
        _route_after_retrieval,
        {"drift_agent": "drift_agent", "synthesis": "synthesis"},
    )
    graph.add_edge("drift_agent", "synthesis")
    graph.add_edge("synthesis", "answer_verifier")
    graph.add_edge("answer_verifier", END)
    return graph


def run_query(
    query: str,
    call_llm: Callable[[str, str], str],
    embedder,
    pg,
    pc,
    bm25,
    reranker,
    company_query: str | None = None,
    entailment_checker: EntailmentChecker | None = None,
):
    state = new_state(query)
    if company_query:
        state["company_query"] = company_query
    compiled = build_graph(
        call_llm,
        embedder,
        pg,
        pc,
        bm25,
        reranker,
        entailment_checker=entailment_checker,
    ).compile()
    return compiled.invoke(state)
