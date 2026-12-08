"""Year Resolution node. DESIGN.md §4 pipeline.

Owns the single "is this enough years" decision for the whole pipeline.
One shared check, applied after either branch computes `confirmed`, using
query_type to decide the required count (drift=2, else=1).

year_kind (set by query_decomposer):
  "fiscal"   -> requested year Y maps to filing FY Y only.
  "calendar" -> a calendar date in year Y can fall in FY Y or FY Y+1
                (off-cycle fiscal years, e.g. NVDA FY ends late January),
                so both are candidates.
KNOWN LIMITATION: calendar widening is a heuristic. Exact mapping needs the
company's FY-end month (see ingestion/fiscal_year_matcher.py).

Auto-ingest: `trigger_ingest_fn` is read from state (injected by api/main.py).
Signature: (cik, fiscal_year) -> {"status": "pending"|"ingesting"|"complete"|
"error", "filing_id": int|None, "detail": str|None}. None in tests/offline.
"""

from __future__ import annotations

from findocgpt.agents.state import FinDocState, log_trace


def make_year_resolution_node(pg):
    def year_resolution_node(state: FinDocState) -> FinDocState:
        cik = state.get("resolved_cik")
        if cik is None:
            return state

        requested_years = state.get("resolved_years") or []
        query_type = state.get("query_type", "general")
        year_kind = state.get("year_kind", "fiscal")
        min_needed = 2 if query_type == "drift" else 1

        confirmed: list[int] = []
        errors: list[str] = []
        ingest_triggers: dict[int, dict] = {}

        def _handle_missing(y: int) -> None:
            trigger_ingest = state.get("trigger_ingest_fn")
            if trigger_ingest is None:
                errors.append(
                    f"FY{y} not ingested for cik={cik} "
                    f"(POST /ingest with company_query + fiscal_year={y} first)"
                )
                return
            result = trigger_ingest(cik, y)
            ingest_triggers[y] = result
            if result.get("status") == "error":
                errors.append(
                    f"FY{y} not ingested for cik={cik} — auto-ingest "
                    f"failed: {result.get('detail')}"
                )
            else:
                errors.append(
                    f"FY{y} not ingested for cik={cik} — ingestion "
                    f"{result.get('status')} (filing_id={result.get('filing_id')}). "
                    f"Retry this query in ~30-60s."
                )

        if requested_years:
            ingested = set(pg.get_ingested_years(cik))
            for y in requested_years:
                candidates = [y, y + 1] if year_kind == "calendar" else [y]
                hits = [c for c in candidates if c in ingested]
                if hits:
                    confirmed.extend(hits)
                else:
                    _handle_missing(y)
            confirmed = sorted(set(confirmed))
            log_trace(
                state,
                "year_resolution",
                "year_resolution",
                f"requested={requested_years} kind={year_kind}",
                f"confirmed={confirmed} errors={len(errors)} ingest_triggers={ingest_triggers}",
            )

        elif query_type == "drift":
            years = pg.get_ingested_years(cik)[:2]
            confirmed = sorted(years)
            log_trace(
                state,
                "year_resolution",
                "year_resolution",
                "no years in query, defaulting to most recent 2 ingested",
                f"years={confirmed}",
            )
        else:
            years = pg.get_ingested_years(cik)
            if years:
                if state.get("search_all_years"):
                    confirmed = years
                else:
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
            state["year_resolution_error"] = "; ".join(errors)
        if ingest_triggers:
            state["ingest_triggers"] = ingest_triggers

        if query_type == "drift" and len(confirmed) > 2:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"drift compares exactly 2 fiscal years, got {confirmed}. "
                "Name the two years to compare."
            )
            return state
        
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

    return year_resolution_node