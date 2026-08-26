"""Year Resolution node. DESIGN.md §4 pipeline — real box, was missing until
now (query_decomposer's regex-extracted years were never validated against
an actual filed 10-K). Uses fiscal_year_matcher.py's match on report_date,
not filing_date (non-calendar-FY correctness, §2 gotcha #3).

Runs after entity_resolution (needs cik) and query_decomposer (needs
query_type, to know whether "no years stated" should default to "most
recent two" for a drift query).
"""
from __future__ import annotations

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.ingestion.fiscal_year_matcher import (
    NoMatchingFilingError,
    get_10k_filings,
    match_fiscal_year,
)


def year_resolution_node(state: FinDocState) -> FinDocState:
    cik = state.get("resolved_cik")
    if cik is None:
        # entity resolution already failed upstream, nothing to do here —
        # supervisor's routing sends this straight to resolution_failed anyway
        return state

    requested_years = state.get("resolved_years") or []
    query_type = state.get("query_type", "general")

    if requested_years:
        confirmed: list[int] = []
        errors: list[str] = []
        for y in requested_years:
            try:
                match_fiscal_year(cik, y)
                confirmed.append(y)
            except NoMatchingFilingError as exc:
                errors.append(str(exc))
        state["resolved_years"] = confirmed
        if errors:
            state["year_resolution_error"] = "; ".join(errors)  # type: ignore[typeddict-item]
        log_trace(state, "year_resolution", "year_resolution",
                  f"requested={requested_years}", f"confirmed={confirmed} errors={len(errors)}")
        return state

    if query_type == "drift":
        # no years stated in query text — default to most recent two fiscal
        # years that actually have a filed 10-K, don't guess a calendar year
        filings = get_10k_filings(cik)
        years = sorted({m.report_date.year for m in filings}, reverse=True)[:2]
        state["resolved_years"] = sorted(years)
        if len(years) < 2:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"cik {cik} has fewer than 2 filed 10-Ks on record — drift needs 2"
            )
        log_trace(state, "year_resolution", "year_resolution",
                  "no years in query, defaulting to most recent 2", f"years={years}")

    return state