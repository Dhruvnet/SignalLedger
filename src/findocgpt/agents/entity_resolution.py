"""Entity Resolution node. ticker/name -> CIK. DESIGN.md §4 pipeline stage 1.
Resolution only, never fetches filings.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.ingestion.cik_resolver import ResolutionError, resolve

_EXTRACTION_SYSTEM_PROMPT = """You extract company identifiers from financial
questions. Given a question, respond with ONLY a JSON object, no other text:

{"company": "<ticker symbol or company name mentioned, exactly as it would
appear in a stock listing>"}

If no company is mentioned, respond: {"company": null}
Do not guess a company that isn't referenced. Do not add commentary."""


def _extract_company_via_llm(call_llm: Callable[[str, str], str], query: str) -> str | None:
    """LLM-based extraction -- general, not a hardcoded lookup. The
    resolve() call downstream still validates against the real SEC ticker
    index, so a wrong/hallucinated extraction here fails resolution
    cleanly rather than silently matching the wrong company."""
    raw = call_llm(_EXTRACTION_SYSTEM_PROMPT, query)
    cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
        company = data.get("company")
        return company.strip() if company else None
    except (json.JSONDecodeError, AttributeError):
        # extraction is a best-effort hint, not a contract -- a malformed
        # response here should fail resolution downstream via ResolutionError,
        # not crash the node
        return None


def make_entity_resolution_node(call_llm: Callable[[str, str], str]):
    def entity_resolution_node(state: FinDocState) -> FinDocState:
        company_query = state.get("company_query")
        resolution_input = company_query

        if not resolution_input:
            resolution_input = _extract_company_via_llm(call_llm, state["query"])
            if resolution_input is None:
                state["resolved_cik"] = None
                state["resolution_error"] = (
                    "no company_query provided and no company mention "
                    f"extracted from query text: {state['query']!r}"
                )
                log_trace(state, "entity_resolution", "entity_resolution",
                          state["query"], f"FAILED: {state['resolution_error']}")
                return state

        try:
            entity = resolve(resolution_input)
        except ResolutionError as exc:
            state["resolved_cik"] = None
            state["resolution_error"] = str(exc)
            log_trace(state, "entity_resolution", "entity_resolution",
                      resolution_input, f"FAILED: {exc}")
            return state

        state["resolved_cik"] = entity.cik
        state["company_name"] = entity.title
        state["resolution_error"] = None
        log_trace(state, "entity_resolution", "entity_resolution", resolution_input,
                  f"cik={entity.cik} ticker={entity.ticker} title={entity.title}")
        return state

    return entity_resolution_node