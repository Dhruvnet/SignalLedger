"""Numeric Verification node — new. Wires numeric_verifier.py into the
live graph for the first time; previously dead code, callable only from
tests/eval, never invoked by any pipeline node (confirmed via audit —
synthesis.py and answer_verifier.py both only do entailment/citation
checks, neither calls verify_numeric_claim).

Runs for query_type == "numeric" only, gated on query_decomposer.py having
resolved a numeric_concept. Uses evidence_pack chunk .text as Path A input
-- same text source synthesis_node reads (retriever.py's parent_text ->
Postgres chunks.content, written at ingestion by html_parser.py). The
html_parser table-serialization fix therefore applies here automatically
for any filing ingested AFTER that fix -- it does NOT retroactively fix
already-ingested AAPL/MSFT/TSLA chunks already sitting in Postgres with
pre-fix flattened table text. Re-run ingestion_pipeline.py against the
existing corpus before trusting Path A results for those filings; not
done as part of this change.

v1 scope, explicit: this node populates state["numeric_verifications"]
only. It does NOT block, flag, or rewrite state["answer"] -- synthesis_node
runs independently and does not currently read this field. Wiring
numeric_verifications into the synthesis prompt (so e.g. a CONFLICTING_
EVIDENCE result actually changes what the user sees) is a separate,
not-yet-done step -- flag if that's wanted next."""

from __future__ import annotations
import logging
from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.agents.synthesis import _question_is_consolidated_only
from findocgpt.verification.numeric_verifier import (
    NumericVerifierError,
    verify_numeric_claim,
)
logger = logging.getLogger(__name__)

def _norm(s: str | None) -> str:
    return " ".join((s or "").lower().split())


def _resolve_proof_child(pg, parent_id, context, fallback_id):
    if pg is None or not parent_id or not context:
        logger.warning("proof resolve skipped: pg=%s parent=%s ctx=%s",
                       pg is not None, parent_id, bool(context))
        return fallback_id
    stem = parent_id.replace(":parent:", ":child:") + ":"
    try:
        found = pg.get_chunks_by_ids([f"{stem}{n:04d}" for n in range(40)])
    except Exception as e:  # noqa: BLE001
        logger.warning("proof resolve DB error: %r", e)
        return fallback_id
    import re
    nums = re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+", context)
    label = context.split("|")[0].strip().lower()
    for cid in sorted(found):
        txt = found[cid].content
        low = txt.lower()
        if label and label in low and nums and all(n in txt for n in nums):
            return cid
    logger.warning("proof resolve: no child of %s holds label=%r nums=%r", parent_id, label, nums)
    return fallback_id

def numeric_verification_node(state: FinDocState, pg=None) -> FinDocState:
    if state.get("query_type") != "numeric":
        return state
    if not _question_is_consolidated_only(state):
        log_trace(
            state, "numeric_verification", "numeric_verification",
            state["query"],
            "SKIPPED: scoped question, XBRL holds consolidated totals only",
        )
        return state

    concepts = state.get("concepts") or (
        [state["concept"]] if state.get("concept") else []
    )
    if not concepts:
        log_trace(
            state, "numeric_verification", "numeric_verification",
            state["query"], "SKIPPED: no concept classified",
        )
        return state

    cik = state.get("resolved_cik")
    years = state.get("resolved_years") or []
    chunks = (state.get("evidence_pack") or {}).get("chunks", [])

    if cik is None or not years or not chunks:
        log_trace(
            state, "numeric_verification", "numeric_verification",
            state["query"], "SKIPPED: missing cik/years/evidence",
        )
        return state

    demoted = set(state.get("demoted_chunk_ids") or [])
    results = []
    for concept in concepts:
        for year in years:
            all_year = [c for c in chunks if c.get("fiscal_year") == year]
            year_chunks = [c for c in all_year if c["chunk_id"] not in demoted] or all_year
            if not year_chunks:
                continue
            try:
                result = verify_numeric_claim(
                    concept=concept,
                    cik=cik,
                    fiscal_year=year,
                    filing_chunks=year_chunks,
                )
            except NumericVerifierError as exc:
                log_trace(
                    state, "numeric_verification", "numeric_verification",
                    f"{concept}/{year}", f"ERROR: {exc}",
                )
                continue
            _src = result.path_a.source_chunk_id if result.path_a else None
            _parent = next(
                (c.get("parent_chunk_id") for c in year_chunks if c["chunk_id"] == _src),
                None,
            )
            _proof = _resolve_proof_child(
                pg, _parent,
                result.path_a.context_snippet if result.path_a else None,
                _src,
            )
            results.append(
                {
                    "concept": result.concept,
                    "fiscal_year": result.fiscal_year,
                    "status": result.status.value,
                    "path_a_value": result.path_a.value if result.path_a else None,
                    "path_b_value": result.path_b.value if result.path_b else None,
                    "source_chunk_id": result.path_a.source_chunk_id if result.path_a else None,
                    "proof_chunk_id": _proof,
                    "path_a_context": result.path_a.context_snippet if result.path_a else None,
                    "path_b_tag": result.path_b.tag if result.path_b else None,
                    "path_b_accession": result.path_b.accession_number if result.path_b else None,
                    "path_b_period": (
                        f"{result.path_b.start}..{result.path_b.end}" if result.path_b else None
                    ),
                    "path_b_form": result.path_b.form if result.path_b else None,
                    "delta_pct": result.delta_pct,
                    "notes": result.notes,
                }
            )

    state["numeric_verifications"] = results  # type: ignore[typeddict-item]
    log_trace(
        state, "numeric_verification", "numeric_verification",
        f"{','.join(concepts)} years={years}",
        f"{len(results)} result(s)",
    )
    return state
