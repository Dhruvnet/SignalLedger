"""Evidence guard node. Runs right after retrieval, before numeric_verification.
Code only: scrub injection text, then find cross-chunk conflicts."""
from __future__ import annotations

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.security.chunk_sanitizer import quarantine_chunks
from findocgpt.verification.conflict_check import demoted_ids, find_conflicts


def evidence_guard_node(state: FinDocState) -> FinDocState:
    state["conflicts"] = []  # type: ignore[typeddict-item]
    state["demoted_chunk_ids"] = []  # type: ignore[typeddict-item]
    state["quarantined_chunks"] = []  # type: ignore[typeddict-item]
    # Drift aligns complete sections in code and screens each block itself before
    # any text reaches a model. Dropping chunks here would punch holes that read
    # as false "new"/"removed" findings.
    if state.get("query_type") == "drift":
        return state

    pack = state.get("evidence_pack")
    chunks = pack.get("chunks") if isinstance(pack, dict) else None
    if not chunks:
        return state

    kept, report = quarantine_chunks(chunks)
    if report:
        pack["chunks"] = kept
        state["quarantined_chunks"] = report  # type: ignore[typeddict-item]
        ids = [r["chunk_id"] for r in report]
        log_trace(
            state, "evidence_guard", "evidence_guard", state["query"],
            f"quarantined {len(report)} chunk(s) {ids} actions={[r['action'] for r in report]}",
        )
        if not kept:
            state["partial_result"] = True
            state["partial_result_reason"] = "all retrieved evidence failed the injection screen"
            return state

    # drift compares wording across years: same-year conflict check is not meaningful there
    if state.get("query_type") != "drift":
        conflicts = find_conflicts(kept)
        state["conflicts"] = conflicts  # type: ignore[typeddict-item]
        state["demoted_chunk_ids"] = sorted(demoted_ids(conflicts))  # type: ignore[typeddict-item]
        if conflicts:
            log_trace(
                state, "evidence_guard", "conflict_check", state["query"],
                f"{len(conflicts)} conflict(s): "
                + "; ".join(f"{c['type']} {c['a']['chunk_id']} vs {c['b']['chunk_id']}" for c in conflicts),
            )
    return state