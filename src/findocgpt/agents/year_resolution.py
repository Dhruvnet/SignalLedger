"""Year Resolution node. DESIGN.md §4 pipeline.

Owns the single "is this enough years" decision for the whole pipeline —
previously split across this file and query_decomposer.py with two
different thresholds, causing two real bugs:
  (a) drift query with exactly 1 stated year silently resolved to 1 year,
      no partial_result set, drift_agent got an undefined single-year diff.
  (b) requested years that don't match any filed 10-K (e.g. FY2025, not
      yet ingested) dropped resolved_years to [] but never set
      partial_result in the "requested_years" branch — only the
      "no years stated" branch had that check. Pipeline continued
      silently with empty years instead of failing gracefully.

Fix: one shared check, applied after either branch computes `confirmed`,
using query_type to decide the required count (drift=2, else=1).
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
    min_needed = 2 if query_type == "drift" else 1

    confirmed: list[int] = []
    errors: list[str] = []

    if requested_years:
        for y in requested_years:
            try:
                match_fiscal_year(cik, y)
                confirmed.append(y)
            except NoMatchingFilingError as exc:
                errors.append(str(exc))
        log_trace(
            state,
            "year_resolution",
            "year_resolution",
            f"requested={requested_years}",
            f"confirmed={confirmed} errors={len(errors)}",
        )

    elif query_type == "drift":
        # no years stated at all — this is the ONLY case that auto-resolves,
        # per query_decomposer's own sub_query text for the 0-years path.
        filings = get_10k_filings(cik)
        years = sorted({m.report_date.year for m in filings}, reverse=True)[:2]
        confirmed = sorted(years)
        log_trace(
            state,
            "year_resolution",
            "year_resolution",
            "no years in query, defaulting to most recent 2",
            f"years={confirmed}",
        )

    else:
        # general/numeric query, no year stated in text — default to most
        # recent ingested year for this CIK instead of hard-failing.
        filings = get_10k_filings(cik)
        years = sorted({m.report_date.year for m in filings}, reverse=True)
        if years:
            confirmed = [years[0]]
        log_trace(
            state,
            "year_resolution",
            "year_resolution",
            "no year in query, defaulting to most recent ingested year",
            f"years={confirmed}",
        )

    state["resolved_years"] = confirmed

    if errors:
        state["year_resolution_error"] = "; ".join(errors)  # type: ignore[typeddict-item]

    # single shared sufficiency check — replaces the two independent,
    # inconsistent checks that used to live in each branch separately
    if len(confirmed) < min_needed:
        state["partial_result"] = True
        if errors:
            state["partial_result_reason"] = state["year_resolution_error"]
        elif query_type == "drift":
            state["partial_result_reason"] = (
                f"drift needs 2 confirmed years, got {len(confirmed)} "
                f"(requested={requested_years or 'none stated'}) — not guessing the rest"
            )
        else:
            state["partial_result_reason"] = (
                f"cik {cik} has fewer than {min_needed} usable resolved year(s)"
            )

    return state
