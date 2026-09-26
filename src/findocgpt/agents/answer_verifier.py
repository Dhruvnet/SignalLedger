"""Answer Verifier node — ADDITION.md §3.2. Wires the citation-accuracy
guardrail into the live pipeline (previously eval-only per Progress.md).

Two paths, same split as synthesis.py:
  - drift queries: state["report"] already carries entailment-checked
    findings (drift_agent.run() ran check_citations_batch/check_comparison
    itself). This node does NOT re-check them — re-verifying an
    already-verified claim is redundant work, and citation_label on each
    finding is already an EntailmentLabel.value string ("entail"/
    "contradict"/"neutral"), confirmed against citation_checker.py's enum,
    not guessed. This node just reshapes those into verification_report.
  - non-drift queries: state["prose_claims"] (from synthesis_node) get
    checked for the first time here, via the real check_citations_batch.

v1 policy (ADDITION.md §3.2, explicit choice made there): flag inline,
don't regenerate. Failed claims stay in state["answer"] with an
"[unverified: <label>]" marker appended after their citation tag, rather
than being stripped and re-generated.

xbrl / numeric_verified routing (Q4 fix): claims cited as "xbrl:<concept>
FY<year>" or "numeric_verified:<chunk_id>" never go through the entailment
checker below -- they're checked against numeric_verifier's own
VerificationStatus instead (already computed upstream in
numeric_verification_node, carried in state["numeric_verifications"]).
"numeric_verified:" claims only ever exist because synthesis_node's
override already confirmed status==VERIFIED before rewriting the
citation, so they pass unconditionally; plain "xbrl:" claims look their
status up by (concept, fiscal_year) and only pass if VERIFIED. This
marking must happen regardless of whether any non-xbrl prose_claims also
exist this turn -- an xbrl/numeric_verified-only answer has an empty
`claims` list after filtering, which used to skip the marking loop
entirely because it lived after the early "no claims" return. Fixed by
computing and applying xbrl marking BEFORE that early return, not after.
"""

from __future__ import annotations

import re
from typing import Callable

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.verification.citation_checker import (
    CitationCheckerError,
    EntailmentChecker,
    LLMJudgeEntailmentChecker,
    check_citations_batch,
)

_XBRL_TAG_RE = re.compile(r"^(.+?)\s+FY(\d{4})$")


def _verification_report_from_drift_report(report: dict) -> list[dict]:
    all_findings = report.get("findings_passed", []) + report.get(
        "findings_flagged", []
    )
    return [
        {
            "claim_id": f"finding-{i}",
            "cited_chunk_id": f.get("cited_chunk_id"),
            "label": f.get("citation_label"),
            "passed": f.get("citation_passed"),
        }
        for i, f in enumerate(all_findings)
    ]


def _xbrl_status(cited_chunk_id: str, status_by_key: dict[tuple[str, int], str]) -> str | None:
    if cited_chunk_id.startswith("numeric_verified:"):
        return "VERIFIED"  # override only fires when status was already VERIFIED
    xbrl_ref = cited_chunk_id[len("xbrl:"):].strip()
    m = _XBRL_TAG_RE.match(xbrl_ref)
    if not m:
        return None
    concept, year = m.group(1).strip(), int(m.group(2))
    return status_by_key.get((concept, year))


def _apply_xbrl_markers(answer: str, xbrl_claims: list, xbrl_verification_entries: list[dict]) -> str:
    """Inline-flag any failed xbrl/numeric_verified claim, same v1 policy
    as the chunk-claim loop below. Search target differs by claim type:
    numeric_verified claims appear in the answer already rewritten to
    "[chunk_id: X]" by synthesis.py's override; plain xbrl claims still
    appear as "[xbrl: X]"."""
    for c, entry in zip(xbrl_claims, xbrl_verification_entries):
        if entry["passed"]:
            continue
        if c.cited_chunk_id.startswith("numeric_verified:"):
            search_ref = c.cited_chunk_id.removeprefix("numeric_verified:")
        else:
            search_ref = c.cited_chunk_id[len("xbrl:"):].strip()
        marker = f" [unverified: {entry['label']}]"
        idx = answer.find(search_ref)
        if idx != -1:
            close = answer.find("]", idx)
            insert_at = close + 1 if close != -1 else idx + len(search_ref)
            answer = answer[:insert_at] + marker + answer[insert_at:]
        else:
            answer += marker
    return answer


def answer_verifier_node(
    call_llm: Callable[[str, str], str],
    entailment_checker: EntailmentChecker | None = None,
) -> Callable[[FinDocState], FinDocState]:
    def _node(state: FinDocState) -> FinDocState:
        report = state.get("report")

        # drift path: findings already checked inside drift_agent.run(),
        # just reshape into the shared verification_report schema
        if report is not None:
            state["verification_report"] = _verification_report_from_drift_report(report)  # type: ignore[typeddict-item]
            log_trace(
                state,
                "answer_verifier",
                "answer_verifier",
                state["query"],
                "drift path: reused drift_agent's existing entailment checks",
            )
            return state

        claims = state.get("prose_claims") or []
        chunks = (state.get("evidence_pack") or {}).get("chunks", [])

        # xbrl-sourced (and numeric_verified-routed) claims are checked
        # against numeric_verifier's own status, never re-run through
        # entailment -- see module docstring.
        xbrl_claims = [
            c for c in claims
            if c.cited_chunk_id.startswith("xbrl:")
            or c.cited_chunk_id.startswith("numeric_verified:")
        ]
        claims = [
            c for c in claims
            if not c.cited_chunk_id.startswith("xbrl:")
            and not c.cited_chunk_id.startswith("numeric_verified:")
        ]

        numeric_verifications = state.get("numeric_verifications") or []
        status_by_key: dict[tuple[str, int], str] = {
            (v["concept"], v["fiscal_year"]): v.get("status")
            for v in numeric_verifications
        }

        xbrl_verification_entries = []
        for c in xbrl_claims:
            status = _xbrl_status(c.cited_chunk_id, status_by_key)
            xbrl_verification_entries.append(
                {
                    "claim_id": c.claim_id,
                    "cited_chunk_id": c.cited_chunk_id.removeprefix("numeric_verified:"),
                    "label": status or "xbrl_status_unknown",
                    "passed": status == "VERIFIED",
                }
            )

        # Apply xbrl/numeric_verified markers to the answer BEFORE the
        # early-return below -- an xbrl-only answer has an empty `claims`
        # list at this point and would otherwise skip marking entirely.
        answer = state.get("answer") or ""
        answer = _apply_xbrl_markers(answer, xbrl_claims, xbrl_verification_entries)
        state["answer"] = answer  # type: ignore[typeddict-item]

        if not claims:
            # either no evidence (synthesis already set partial_result) or
            # the answer made zero non-xbrl cited claims -- nothing further
            # to entailment-check either way
            state["verification_report"] = xbrl_verification_entries  # type: ignore[typeddict-item]
            log_trace(
                state,
                "answer_verifier",
                "answer_verifier",
                state["query"],
                "no prose_claims to verify",
            )
            return state

        checker = entailment_checker or LLMJudgeEntailmentChecker(call_llm=call_llm)
        chunk_text_by_id = {c["chunk_id"]: c["text"] for c in chunks}

        try:
            results = check_citations_batch(
                claims, get_chunk_text=chunk_text_by_id.get, checker=checker
            )
        except CitationCheckerError as exc:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"answer verifier judge failed to parse: {exc}"
            )
            log_trace(
                state,
                "answer_verifier",
                "answer_verifier",
                "citation_checker",
                f"FAILED: {exc}",
            )
            return state

        state["verification_report"] = xbrl_verification_entries + [  # type: ignore[typeddict-item]
            {
                "claim_id": r.claim_id,
                "cited_chunk_id": r.cited_chunk_id,
                "label": r.label.value,  # confirmed: matches eval/metrics.py::citation_accuracy's expected strings
                "passed": r.passed,
            }
            for r in results
        ]

        # v1 policy: flag inline, don't regenerate (ADDITION.md §3.2)
        answer = state.get("answer") or ""
        for claim, result in zip(claims, results):
            if not result.passed:
                marker = f" [unverified: {result.label.value}]"
                # Don't rebuild the citation tag string -- synthesis may have
                # emitted either bracket style (ASCII "[chunk_id: X]" or CJK
                # "【X】", see synthesis.py's dual _CLAIM_RE branches / bug e).
                # Match on the raw chunk_id itself, whichever wrapper it's in.
                cid = claim.cited_chunk_id
                idx = answer.find(cid)
                if idx != -1:
                    # insert marker after the closing bracket that follows cid
                    close = answer.find("]", idx)
                    close_cjk = answer.find("】", idx)
                    candidates = [c for c in (close, close_cjk) if c != -1]
                    insert_at = min(candidates) + 1 if candidates else idx + len(cid)
                    answer = answer[:insert_at] + marker + answer[insert_at:]
                else:
                    # citation tag not found verbatim at all -- still surface
                    # the failure instead of silently shipping unflagged
                    answer += marker
        state["answer"] = answer  # type: ignore[typeddict-item]

        log_trace(
            state,
            "answer_verifier",
            "answer_verifier",
            state["query"],
            f"{sum(1 for r in results if r.passed)} passed / "
            f"{sum(1 for r in results if not r.passed)} flagged of {len(results)} claims",
        )
        return state

    return _node