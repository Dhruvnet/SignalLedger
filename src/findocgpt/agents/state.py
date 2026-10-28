# """Shared LangGraph state. Single object passed node-to-node.
# DESIGN.md §8.1: query, resolved_cik, resolved_years, evidence_pack,
# numeric_verifications, citation_checks, drift_findings, agent_trace.
# """
# from __future__ import annotations

# import datetime
# from typing import Any, Literal, TypedDict


# class TraceEvent(TypedDict):
#     step: str
#     agent: str
#     input_summary: str
#     output_summary: str
#     timestamp: str


# class FinDocState(TypedDict, total=False):
#     query: str

#     company_query: str
#     company_name: str | None
#     resolved_cik: str | None
#     resolved_years: list[int]
#     resolution_error: str | None

#     query_type: Literal["drift", "numeric", "general"]
#     sub_queries: list[str]
#     sub_query_years: list[list[int]]
            
#     concept: str | None
#     concepts: list[str]
#     section_hint: str | None
#     search_all_years: bool
#     year_kind: Literal["fiscal", "calendar"]

#     # set/read by year_resolution; were previously untyped (type: ignore)
#     year_resolution_error: str | None
#     ingest_triggers: dict[int, dict[str, Any]]
#     trigger_ingest_fn: Any

#     evidence_pack: dict[str, Any] | None
#     numeric_verifications: list[dict[str, Any]]
#     citation_checks: list[dict[str, Any]]

#     drift_findings: list[dict[str, Any]]
#     report: dict[str, Any] | None
    
#     search_hint: str | None
    
#     answer: str | None
#     citations: list[str]
#     prose_claims: list 
#     verification_report: list 

#     agent_trace: list[TraceEvent]

#     partial_result: bool
#     partial_result_reason: str | None
    
#     _debug_raw_llm_output: str | None
#     _debug_synthesis_prompt: str | None
    
#     synthesis_views: dict

#     conflicts: list[dict[str, Any]]
#     demoted_chunk_ids: list[str]
#     quarantined_chunks: list[dict[str, Any]]


# def new_state(query: str) -> FinDocState:
#     return FinDocState(
#         query=query,
#         company_query="",
#         company_name=None,
#         resolved_cik=None,
#         resolved_years=[],
#         resolution_error=None,
#         query_type="general",
#         sub_queries=[],
#         sub_query_years=[],
#         concept=None,
#         concepts=[],
#         section_hint=None,
#         search_all_years=False,
#         year_kind="fiscal",
#         evidence_pack=None,
#         numeric_verifications=[],
#         citation_checks=[],
#         drift_findings=[],
#         report=None,
#         search_hint=None,
#         answer=None,
#         citations=[],
#         prose_claims=[],
#         verification_report=[],
#         agent_trace=[],
#         partial_result=False,
#         partial_result_reason=None,
#         conflicts=[],
#         demoted_chunk_ids=[],
#         quarantined_chunks=[],
#     )


# def log_trace(state: FinDocState, step: str, agent: str, in_summary: str, out_summary: str) -> None:
#     state.setdefault("agent_trace", []).append(
#         TraceEvent(
#             step=step,
#             agent=agent,
#             input_summary=in_summary[:300],
#             output_summary=out_summary[:300],
#             timestamp=datetime.datetime.utcnow().isoformat(),
#         )
#     )



"""Shared LangGraph state. Single object passed node-to-node.
DESIGN.md §8.1: query, resolved_cik, resolved_years, evidence_pack,
numeric_verifications, citation_checks, drift_findings, agent_trace.
"""
from __future__ import annotations

import datetime
from typing import Any, Literal, TypedDict


class TraceEvent(TypedDict):
    step: str
    agent: str
    input_summary: str
    output_summary: str
    timestamp: str


class FinDocState(TypedDict, total=False):
    query: str

    company_query: str
    company_name: str | None
    resolved_cik: str | None
    resolved_years: list[int]
    resolution_error: str | None

    query_type: Literal["drift", "numeric", "general"]
    sub_queries: list[str]
    sub_query_years: list[list[int]]
            
    concept: str | None
    concepts: list[str]
    section_hint: str | None
    search_all_years: bool
    year_kind: Literal["fiscal", "calendar"]

    # set/read by year_resolution; were previously untyped (type: ignore)
    year_resolution_error: str | None
    ingest_triggers: dict[int, dict[str, Any]]
    trigger_ingest_fn: Any

    evidence_pack: dict[str, Any] | None
    numeric_verifications: list[dict[str, Any]]
    citation_checks: list[dict[str, Any]]

    drift_findings: list[dict[str, Any]]
    drift_candidates: list[dict[str, Any]]
    drift_coverage: dict[str, int]
    report: dict[str, Any] | None
    
    search_hint: str | None
    
    answer: str | None
    citations: list[str]
    prose_claims: list 
    verification_report: list 

    agent_trace: list[TraceEvent]

    partial_result: bool
    partial_result_reason: str | None
    
    _debug_raw_llm_output: str | None
    _debug_synthesis_prompt: str | None
    
    synthesis_views: dict

    conflicts: list[dict[str, Any]]
    demoted_chunk_ids: list[str]
    quarantined_chunks: list[dict[str, Any]]


def new_state(query: str) -> FinDocState:
    return FinDocState(
        query=query,
        company_query="",
        company_name=None,
        resolved_cik=None,
        resolved_years=[],
        resolution_error=None,
        query_type="general",
        sub_queries=[],
        sub_query_years=[],
        concept=None,
        concepts=[],
        section_hint=None,
        search_all_years=False,
        year_kind="fiscal",
        evidence_pack=None,
        numeric_verifications=[],
        citation_checks=[],
        drift_findings=[],
        drift_candidates=[],
        drift_coverage={},
        report=None,
        search_hint=None,
        answer=None,
        citations=[],
        prose_claims=[],
        verification_report=[],
        agent_trace=[],
        partial_result=False,
        partial_result_reason=None,
        conflicts=[],
        demoted_chunk_ids=[],
        quarantined_chunks=[],
    )


def log_trace(state: FinDocState, step: str, agent: str, in_summary: str, out_summary: str) -> None:
    state.setdefault("agent_trace", []).append(
        TraceEvent(
            step=step,
            agent=agent,
            input_summary=in_summary[:300],
            output_summary=out_summary[:300],
            timestamp=datetime.datetime.utcnow().isoformat(),
        )
    )
