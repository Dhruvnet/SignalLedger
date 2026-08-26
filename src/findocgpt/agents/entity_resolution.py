"""Entity Resolution node. ticker/name -> CIK. DESIGN.md §4 pipeline stage 1.
Resolution only, never fetches filings.
"""
from __future__ import annotations

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.ingestion.cik_resolver import ResolutionError, resolve


def entity_resolution_node(state: FinDocState) -> FinDocState:
    company_query = state.get("company_query") or state["query"]

    try:
        entity = resolve(company_query)
    except ResolutionError as exc:
        state["resolved_cik"] = None
        state["resolution_error"] = str(exc)
        log_trace(state, "entity_resolution", "entity_resolution",
                  company_query, f"FAILED: {exc}")
        return state

    state["resolved_cik"] = entity.cik
    state["resolution_error"] = None
    log_trace(state, "entity_resolution", "entity_resolution", company_query,
              f"cik={entity.cik} ticker={entity.ticker} title={entity.title}")
    return state
