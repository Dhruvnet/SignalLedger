
# """Answer Verifier node — ADDITION.md §3.2. Wires the citation-accuracy
# guardrail into the live pipeline (previously eval-only per Progress.md).

# Two paths, same split as synthesis.py:
#   - drift queries: state["report"] already carries entailment-checked
#     findings (drift_agent.run() ran check_citations_batch/check_comparison
#     itself). This node does NOT re-check them — re-verifying an
#     already-verified claim is redundant work, and citation_label on each
#     finding is already an EntailmentLabel.value string ("entail"/
#     "contradict"/"neutral"), confirmed against citation_checker.py's enum,
#     not guessed. This node just reshapes those into verification_report.
#   - non-drift queries: state["prose_claims"] (from synthesis_node) get
#     checked for the first time here, via the real check_citations_batch.

# v1 policy (ADDITION.md §3.2, explicit choice made there): flag inline,
# don't regenerate. Failed claims stay in state["answer"] with an
# "[unverified: <label>]" marker appended after their citation tag, rather
# than being stripped and re-generated.

# xbrl / numeric_verified routing (Q4 fix): claims cited as "xbrl:<concept>
# FY<year>" or "numeric_verified:<chunk_id>" never go through the entailment
# checker below -- they're checked against numeric_verifier's own
# VerificationStatus instead (already computed upstream in
# numeric_verification_node, carried in state["numeric_verifications"]).
# "numeric_verified:" claims only ever exist because synthesis_node's
# override already confirmed status==VERIFIED before rewriting the
# citation, so they pass unconditionally; plain "xbrl:" claims look their
# status up by (concept, fiscal_year) and only pass if VERIFIED. This
# marking must happen regardless of whether any non-xbrl prose_claims also
# exist this turn -- an xbrl/numeric_verified-only answer has an empty
# `claims` list after filtering, which used to skip the marking loop
# entirely because it lived after the early "no claims" return. Fixed by
# computing and applying xbrl marking BEFORE that early return, not after.
# """

# from __future__ import annotations
# import re
# from concurrent.futures import ThreadPoolExecutor
# from typing import Callable

# from findocgpt.agents.state import FinDocState, log_trace
# from findocgpt.verification.answer_relevance import check_answer_relevance
# from findocgpt.verification.citation_checker import (
#     CitationCheckerError,
#     EntailmentChecker,
#     LLMJudgeEntailmentChecker,
#     ProseClaim,
#     check_citations_batch,
#     normalize_company_mentions,
# )
# from findocgpt.verification.xbrl_verdict import (
#     annotate_year_blocks,
#     derived_change_lines,
#     xbrl_claim_verdict,
# )
# from findocgpt.agents.synthesis import _find_derived_sentences
# from findocgpt.agents.output_guard import apply_output_guard
# from findocgpt.verification.conflict_check import claim_is_disputed

# _SENT_SPLIT_RE = re.compile(r"(?<=[.!?\]】])\s+(?![\[【])")
# _CITE_TAG_RE = re.compile(r"\[(?:chunk_id|xbrl|unverified)|【")


# def _flag_uncited(answer: str, derived: list[str] | None = None) -> str:
#     """Append [unverified: uncited] to sentences with no citation tag.
#     Split keeps a trailing '[chunk_id: ...]' glued to its sentence, even
#     when LLM puts it AFTER the period."""
#     body = answer.split("\n\n", 1)[-1] if answer.startswith("Note:") else answer
#     for sent in _SENT_SPLIT_RE.split(body.strip()):
#         if not sent or _CITE_TAG_RE.search(sent):
#             continue
#         # if sent.strip().startswith("Not found in the provided filings"):
#         if "Not found in the provided filings" in sent:
#             continue  # system's own refusal sentinel, nothing to cite
#         if any(sent.strip() == d.strip() for d in (derived or [])):
#             continue  # numbers are arithmetic over cited figures, code-checked
#         answer = answer.replace(sent, f"{sent} [unverified: uncited]", 1)
#     return answer


# def _verification_report_from_drift_report(report: dict) -> list[dict]:
#     all_findings = report.get("findings_passed", []) + report.get(
#         "findings_flagged", []
#     )
#     return [
#         {
#             "claim_id": f"finding-{i}",
#             "cited_chunk_id": f.get("cited_chunk_id"),
#             "label": f.get("citation_label"),
#             "passed": f.get("citation_passed"),
#             "category": f.get("category"),
#         }
#         for i, f in enumerate(all_findings)
#     ]


# def _apply_xbrl_markers(
#     answer: str, xbrl_claims: list, xbrl_verification_entries: list[dict]
# ) -> str:
#     """Inline-flag any failed xbrl/numeric_verified claim, same v1 policy
#     as the chunk-claim loop below. Search target differs by claim type:
#     numeric_verified claims appear in the answer already rewritten to
#     "[chunk_id: X]" by synthesis.py's override; plain xbrl claims still
#     appear as "[xbrl: X]"."""
#     for c, entry in zip(xbrl_claims, xbrl_verification_entries):
#         if entry["passed"]:
#             continue
#         if c.cited_chunk_id.startswith("numeric_verified:"):
#             search_ref = c.cited_chunk_id.removeprefix("numeric_verified:")
#         else:
#             search_ref = c.cited_chunk_id[len("xbrl:") :].strip()
#         marker = f" [unverified: {entry['label']}]"
#         idx = answer.find(search_ref)
#         if idx != -1:
#             closers = [
#                 x for x in (answer.find("]", idx), answer.find("】", idx)) if x != -1
#             ]
#             insert_at = min(closers) + 1 if closers else idx + len(search_ref)
#             answer = answer[:insert_at] + marker + answer[insert_at:]
#         else:
#             answer += marker
#     return answer


# def answer_verifier_node(
#     call_llm: Callable[[str, str], str],
#     entailment_checker: EntailmentChecker | None = None,
# ) -> Callable[[FinDocState], FinDocState]:
#     def _inner(state: FinDocState) -> FinDocState:
#         report = state.get("report")

#         # drift path: findings already checked inside drift_agent.run(),
#         # just reshape into the shared verification_report schema
#         if report is not None and (
#             report.get("findings_passed") or report.get("findings_flagged")
#         ):
#             state["verification_report"] = _verification_report_from_drift_report(report)  # type: ignore[typeddict-item]
#             log_trace(
#                 state,
#                 "answer_verifier",
#                 "answer_verifier",
#                 state["query"],
#                 "drift path: reused drift_agent's existing entailment checks",
#             )
#             return state

#         claims = state.get("prose_claims") or []
#         chunks = (state.get("evidence_pack") or {}).get("chunks", [])

#         # xbrl-sourced (and numeric_verified-routed) claims are checked
#         # against numeric_verifier's own status, never re-run through
#         # entailment -- see module docstring.
#         xbrl_claims = [
#             c
#             for c in claims
#             if c.cited_chunk_id.startswith("xbrl:")
#             or c.cited_chunk_id.startswith("numeric_verified:")
#         ]
#         claims = [
#             c
#             for c in claims
#             if not c.cited_chunk_id.startswith("xbrl:")
#             and not c.cited_chunk_id.startswith("numeric_verified:")
#         ]

#         numeric_verifications = state.get("numeric_verifications") or []

#         xbrl_verification_entries = []
#         for c in xbrl_claims:
#             label, passed = xbrl_claim_verdict(
#                 c.cited_chunk_id, c.claim_text, numeric_verifications
#             )
#             xbrl_verification_entries.append(
#                 {
#                     "claim_id": c.claim_id,
#                     "cited_chunk_id": c.cited_chunk_id.removeprefix(
#                         "numeric_verified:"
#                     ),
#                     "label": label,
#                     "passed": passed,
#                 }
#             )

#         # Apply xbrl/numeric_verified markers to the answer BEFORE the
#         # early-return below -- an xbrl-only answer has an empty `claims`
#         # list at this point and would otherwise skip marking entirely.
#         answer = state.get("answer") or ""
#         answer = _apply_xbrl_markers(answer, xbrl_claims, xbrl_verification_entries)
#         state["answer"] = answer  # type: ignore[typeddict-item]

#         if (
#             xbrl_verification_entries
#             and not any(e["passed"] for e in xbrl_verification_entries)
#             and not [c for c in claims]
#         ):
#             state["partial_result"] = True
#             state["partial_result_reason"] = (
#                 "answer rests only on unverified single-source XBRL data "
#                 "(no filing-text confirmation)"
#             )

#         if not claims:
#             # either no evidence (synthesis already set partial_result) or
#             # the answer made zero non-xbrl cited claims -- nothing further
#             # to entailment-check either way
#             state["verification_report"] = xbrl_verification_entries  # type: ignore[typeddict-item]
#             log_trace(
#                 state,
#                 "answer_verifier",
#                 "answer_verifier",
#                 state["query"],
#                 "no prose_claims to verify",
#             )
#             return state

#         checker = entailment_checker or LLMJudgeEntailmentChecker(call_llm=call_llm)
#         # Chunks that Path A verified must be checked against their FULL text
#         # (the table row lives there, not in focus_text) plus code-computed
#         # change lines, so derived figures like "decreased by $377 million"
#         # can be grounded. Same text synthesis showed the LLM.
#         pinned = {
#             v["source_chunk_id"]
#             for v in numeric_verifications
#             if v.get("source_chunk_id")
#         }
#         derived = "\n".join(
#             "[computed from XBRL-verified values] " + ln
#             for ln in derived_change_lines(numeric_verifications)
#         )
        
#         views = state.get("synthesis_views") or {}
#         chunk_text_by_id = {}
#         for c in chunks:
#             full = c["text"]
#             shown = views.get(c["chunk_id"])
#             if shown:
#                 # judge must see the SAME text the LLM answered from
#                 text = shown + (
#                     f"\n{derived}" if derived and c["chunk_id"] in pinned else ""
#                 )
#             elif c["chunk_id"] in pinned:
#                 text = annotate_year_blocks(
#                     full + (f"\n{derived}" if derived else "")
#                 )
#             else:
#                 tagged = annotate_year_blocks(full)
#                 text = tagged if tagged != full else (c.get("focus_text") or full)
#             fy = c.get("fiscal_year")
#             header = (
#                 f"[Source context: SEC 10-K filing, fiscal year {fy}. The company is "
#                 "the one named in the question; this excerpt is from that company's filing.]\n"
#             )
#             chunk_text_by_id[c["chunk_id"]] = header + text
#         parent_by_id = {c["chunk_id"]: c.get("parent_chunk_id") for c in chunks}
        
#         company_name = state.get("company_name")
#         check_claims = [
#             ProseClaim(
#                 c.claim_id,
#                 normalize_company_mentions(c.claim_text, company_name),
#                 c.cited_chunk_id,
#             )
#             for c in claims
#         ]

#         # Run relevance check and citation batch concurrently — they are
#         # fully independent: relevance checks answer vs query, citations
#         # check claims vs chunks. Running them in parallel saves the full
#         # relevance check time (~3-5s) on every non-drift query.
#         with ThreadPoolExecutor(max_workers=2) as pool:
#             years = sorted({c["fiscal_year"] for c in chunks if c.get("fiscal_year")})
#             scope = (
#                 f"Evidence is drawn from SEC 10-K filings (fiscal years in evidence: {years}). "
#                 "A claim is in scope when a filing states it, including "
#                 "third-party rankings or events that the filing reports. "
#                 "Company, fiscal year and filing scope are already enforced by "
#                 "retrieval: do NOT flag an answer for omitting the year or the "
#                 "company name."
#             )
#             relevance_future = pool.submit(
#                 check_answer_relevance, state["query"], answer, call_llm, scope
#             )
#             citations_future = pool.submit(
#                 check_citations_batch,
#                 check_claims,
#                 chunk_text_by_id.get,
#                 checker,
#             )
#             is_relevant, scope_mismatch = relevance_future.result()
#             try:
#                 results = citations_future.result()
#             except CitationCheckerError as exc:
#                 state["partial_result"] = True
#                 state["partial_result_reason"] = (
#                     f"answer verifier judge failed to parse: {exc}"
#                 )
#                 log_trace(
#                     state,
#                     "answer_verifier",
#                     "answer_verifier",
#                     "citation_checker",
#                     f"FAILED: {exc}",
#                 )
#                 return state

#         # Relevance gate: if the answer is off-topic, discard it regardless
#         # of whether citations technically passed.
#         if not is_relevant:
#             reason = scope_mismatch or "answer off-topic for the question"
#             state["answer"] = (
#                 f"Not found in the provided filings. "
#                 f"(The retrieved evidence did not contain the requested information: {reason})"
#             )
#             state["partial_result"] = True
#             state["partial_result_reason"] = f"answer relevance check failed: {reason}"
#             state["verification_report"] = []
#             log_trace(
#                 state,
#                 "answer_verifier",
#                 "answer_verifier",
#                 state["query"],
#                 f"RELEVANCE FAILED: {reason}",
#             )
#             return state

#         state["verification_report"] = xbrl_verification_entries + [  # type: ignore[typeddict-item]
#             {
#                 "claim_id": r.claim_id,
#                 "cited_chunk_id": r.cited_chunk_id,
#                 "label": r.label.value,
#                 "passed": r.passed,
#                 "rationale": r.rationale,
#                 "evidence_quote": r.evidence_quote,
#                 "parent_chunk_id": parent_by_id.get(r.cited_chunk_id),
#             }
#             for r in results
#         ]

#         # v1 policy: flag inline, don't regenerate (ADDITION.md §3.2)
#         answer = state.get("answer") or ""
#         conflicts = state.get("conflicts")
#         disputed_claim_ids: set[str] = set()
#         cursor = 0
#         for claim, result in zip(claims, results):
#             cid = claim.cited_chunk_id
#             flag = None
#             if not result.passed:
#                 flag = result.label.value
#             elif claim_is_disputed(conflicts, cid, claim.claim_text):
#                 flag = "conflicting evidence"  # entailed, but a conflicting sentence is about this claim
#                 disputed_claim_ids.add(claim.claim_id)
#             idx = answer.find(cid, cursor)
#             if idx == -1:
#                 if flag:
#                     answer += f" [unverified: {flag}]"
#                 continue
#             closers = [
#                 x for x in (answer.find("]", idx), answer.find("】", idx)) if x != -1
#             ]
#             end = (min(closers) + 1) if closers else idx + len(cid)
#             if flag:
#                 marker = f" [unverified: {flag}]"
#                 answer = answer[:end] + marker + answer[end:]
#                 end += len(marker)
#             cursor = end

#         for r in state["verification_report"]:
#             if r.get("claim_id") in disputed_claim_ids and r.get("passed"):
#                 r["passed"] = False
#                 r["label"] = "conflicting_evidence"

#         # flag sentences that carry no citation tag at all, except
#         # sentences whose numbers are arithmetic over cited figures
#         derived_sents = _find_derived_sentences(answer)
#         answer = _flag_uncited(answer, derived_sents)
#         for d in derived_sents:
#             state["verification_report"].append(
#                 {"claim_id": "derived", "cited_chunk_id": None,
#                  "label": "derived", "passed": True, "rationale": d}
#             )
#         state["answer"] = answer  # type: ignore[typeddict-item]

#         # If every claim failed verification, the answer is unreliable.
#         if results and not any(r.passed for r in results):
#             state["partial_result"] = True
#             state["partial_result_reason"] = "all claims failed citation verification"

#         if scope_mismatch:
#             state["answer"] = f"Note: {scope_mismatch}\n\n{state['answer']}"
#             log_trace(
#                 state, "answer_verifier", "scope_note", state["query"], scope_mismatch
#             )

#         log_trace(
#             state,
#             "answer_verifier",
#             "answer_verifier",
#             state["query"],
#             f"{sum(1 for r in results if r.passed)} passed / "
#             f"{sum(1 for r in results if not r.passed)} flagged of {len(results)} claims",
#         )
#         return state

#     def _node(state: FinDocState) -> FinDocState:
#         return apply_output_guard(_inner(state))

#     return _node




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
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
import contextvars

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.verification.answer_relevance import check_answer_relevance
from findocgpt.verification.citation_checker import (
    CitationCheckerError,
    EntailmentChecker,
    LLMJudgeEntailmentChecker,
    ProseClaim,
    check_citations_batch,
    normalize_company_mentions,
)
from findocgpt.verification.xbrl_verdict import (
    annotate_year_blocks,
    derived_change_lines,
    xbrl_claim_verdict,
)
from findocgpt.agents.synthesis import _find_derived_sentences
from findocgpt.agents.output_guard import apply_output_guard
from findocgpt.verification.conflict_check import claim_is_disputed

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\]】])\s+(?![\[【])")
_CITE_TAG_RE = re.compile(r"\[(?:chunk_id|xbrl|unverified)|【")


def _flag_uncited(answer: str, derived: list[str] | None = None) -> str:
    """Append [unverified: uncited] to sentences with no citation tag.
    Split keeps a trailing '[chunk_id: ...]' glued to its sentence, even
    when LLM puts it AFTER the period."""
    body = answer.split("\n\n", 1)[-1] if answer.startswith("Note:") else answer
    for sent in _SENT_SPLIT_RE.split(body.strip()):
        if not sent or _CITE_TAG_RE.search(sent):
            continue
        # if sent.strip().startswith("Not found in the provided filings"):
        if "Not found in the provided filings" in sent:
            continue  # system's own refusal sentinel, nothing to cite
        if any(sent.strip() == d.strip() for d in (derived or [])):
            continue  # numbers are arithmetic over cited figures, code-checked
        answer = answer.replace(sent, f"{sent} [unverified: uncited]", 1)
    return answer


# def _verification_report_from_drift_report(report: dict) -> list[dict]:
#     """Reshape only. No re-verification. `passed` is True only when a model
#     summary's quote was found verbatim in the source excerpt. Detected-but-not-
#     summarized blocks are NOT passed: nothing about them was checked."""
#     out = []
#     shown = [f for f in report.get("findings", []) if not f.get("numeric_only")][:10]
#     for i, f in enumerate(shown):
#         status = f.get("summary_status")
#         cur = f.get("current_chunk_ids") or []
#         pri = f.get("prior_chunk_ids") or []
#         label = "detected_not_summarized" if status == "unsummarized" else status
#         out.append(
#             {
#                 "claim_id": f.get("block_id", f"finding-{i}"),
#                 "cited_chunk_id": (cur or pri or [None])[0],
#                 "prior_chunk_ids": pri,
#                 "current_chunk_ids": cur,
#                 "label": label,
#                 "passed": status == "quote_anchored",
#                 "category": f.get("category"),
#                 "evidence_quote": f.get("evidence_quote", ""),
#                 "rationale": f.get("rationale", ""),
#             }
#         )
#     return out

def _verification_report_from_drift_report(report: dict) -> list[dict]:
    """Reshape only, one entry per topic GROUP. `passed` is True only when the
    group summary's quote was found verbatim in its excerpts. No cap."""
    out = []
    for i, g in enumerate(report.get("groups", [])):
        status = g.get("summary_status")
        pri = g.get("cite_prior_chunk_ids") or g.get("prior_chunk_ids") or []
        cur = g.get("cite_current_chunk_ids") or g.get("current_chunk_ids") or []
        cats = [c for c, n in (g.get("category_counts") or {}).items() if n]
        out.append(
            {
                "claim_id": g.get("group_id", f"group-{i}"),
                "cited_chunk_id": (cur or pri or [None])[0],
                "prior_chunk_ids": pri,
                "current_chunk_ids": cur,
                "label": "detected_not_summarized" if status == "unsummarized" else status,
                "passed": status == "quote_anchored",
                "category": cats[0] if len(cats) == 1 else "mixed",
                "evidence_quote": g.get("evidence_quote", ""),
                "rationale": g.get("rationale", ""),
            }
        )
    return out   
    
def _apply_xbrl_markers(
    answer: str, xbrl_claims: list, xbrl_verification_entries: list[dict]
) -> str:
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
            search_ref = c.cited_chunk_id[len("xbrl:") :].strip()
        marker = f" [unverified: {entry['label']}]"
        idx = answer.find(search_ref)
        if idx != -1:
            closers = [
                x for x in (answer.find("]", idx), answer.find("】", idx)) if x != -1
            ]
            insert_at = min(closers) + 1 if closers else idx + len(search_ref)
            answer = answer[:insert_at] + marker + answer[insert_at:]
        else:
            answer += marker
    return answer


def answer_verifier_node(
    call_llm: Callable[[str, str], str],
    entailment_checker: EntailmentChecker | None = None,
) -> Callable[[FinDocState], FinDocState]:
    def _inner(state: FinDocState) -> FinDocState:
        report = state.get("report")

        # drift path: findings already checked inside drift_agent.run(),
        # just reshape into the shared verification_report schema
        if state.get("query_type") == "drift":
            state["verification_report"] = _verification_report_from_drift_report(report or {})  # type: ignore[typeddict-item]
            log_trace(
                state,
                "answer_verifier",
                "answer_verifier",
                state["query"],
                "drift path: reshaped drift block statuses (no re-verification)",
            )
            return state

        claims = state.get("prose_claims") or []
        chunks = (state.get("evidence_pack") or {}).get("chunks", [])

        # xbrl-sourced (and numeric_verified-routed) claims are checked
        # against numeric_verifier's own status, never re-run through
        # entailment -- see module docstring.
        xbrl_claims = [
            c
            for c in claims
            if c.cited_chunk_id.startswith("xbrl:")
            or c.cited_chunk_id.startswith("numeric_verified:")
        ]
        claims = [
            c
            for c in claims
            if not c.cited_chunk_id.startswith("xbrl:")
            and not c.cited_chunk_id.startswith("numeric_verified:")
        ]

        numeric_verifications = state.get("numeric_verifications") or []

        chunk_by_id = {c["chunk_id"]: c for c in chunks}
        proof_by_chunk: dict = {}
        for v in numeric_verifications:
            for k in (v.get("proof_chunk_id"), v.get("source_chunk_id")):
                if k:
                    proof_by_chunk.setdefault(k, v)

        xbrl_verification_entries = []
        for c in xbrl_claims:
            label, passed = xbrl_claim_verdict(
                c.cited_chunk_id, c.claim_text, numeric_verifications
            )
            real_id = c.cited_chunk_id.removeprefix("numeric_verified:")
            proof = proof_by_chunk.get(real_id) or {}
            src_chunk = chunk_by_id.get(real_id) or {}

            rationale = None
            if proof:
                rationale = (
                    f"Filing text {proof.get('path_a_value'):,.0f} vs "
                    f"XBRL {proof.get('path_b_tag')} {proof.get('path_b_value'):,.0f} "
                    f"(delta {proof.get('delta_pct')}%)"
                    if proof.get("path_a_value") is not None
                    and proof.get("path_b_value") is not None
                    else proof.get("notes") or None
                )

            xbrl_verification_entries.append(
                {
                    "claim_id": c.claim_id,
                    "cited_chunk_id": real_id,
                    "label": label,
                    "passed": passed,
                    "rationale": rationale,
                    "evidence_quote": proof.get("path_a_context") or "",
                    "parent_chunk_id": src_chunk.get("parent_chunk_id")
                    or (
                        real_id.replace(":child:", ":parent:").rsplit(":", 1)[0]
                        if ":child:" in real_id
                        else None
                    ),
                }
            )

        # Apply xbrl/numeric_verified markers to the answer BEFORE the
        # early-return below -- an xbrl-only answer has an empty `claims`
        # list at this point and would otherwise skip marking entirely.
        answer = state.get("answer") or ""
        answer = _apply_xbrl_markers(answer, xbrl_claims, xbrl_verification_entries)
        state["answer"] = answer  # type: ignore[typeddict-item]

        if (
            xbrl_verification_entries
            and not any(e["passed"] for e in xbrl_verification_entries)
            and not [c for c in claims]
        ):
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "answer rests only on unverified single-source XBRL data "
                "(no filing-text confirmation)"
            )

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
        # Chunks that Path A verified must be checked against their FULL text
        # (the table row lives there, not in focus_text) plus code-computed
        # change lines, so derived figures like "decreased by $377 million"
        # can be grounded. Same text synthesis showed the LLM.
        pinned = {
            v["source_chunk_id"]
            for v in numeric_verifications
            if v.get("source_chunk_id")
        }
        derived = "\n".join(
            "[computed from XBRL-verified values] " + ln
            for ln in derived_change_lines(numeric_verifications)
        )
        
        views = state.get("synthesis_views") or {}
        chunk_text_by_id = {}
        for c in chunks:
            full = c["text"]
            shown = views.get(c["chunk_id"])
            if shown:
                # judge must see the SAME text the LLM answered from
                text = shown + (
                    f"\n{derived}" if derived and c["chunk_id"] in pinned else ""
                )
            elif c["chunk_id"] in pinned:
                text = annotate_year_blocks(
                    full + (f"\n{derived}" if derived else "")
                )
            else:
                tagged = annotate_year_blocks(full)
                text = tagged if tagged != full else (c.get("focus_text") or full)
            fy = c.get("fiscal_year")
            header = (
                f"[Source context: SEC 10-K filing, fiscal year {fy}. The company is "
                "the one named in the question; this excerpt is from that company's filing.]\n"
            )
            chunk_text_by_id[c["chunk_id"]] = header + text
        parent_by_id = {c["chunk_id"]: c.get("parent_chunk_id") for c in chunks}
        
        company_name = state.get("company_name")
        check_claims = [
            ProseClaim(
                c.claim_id,
                normalize_company_mentions(c.claim_text, company_name),
                c.cited_chunk_id,
            )
            for c in claims
        ]

        # Run relevance check and citation batch concurrently — they are
        # fully independent: relevance checks answer vs query, citations
        # check claims vs chunks. Running them in parallel saves the full
        # relevance check time (~3-5s) on every non-drift query.
        with ThreadPoolExecutor(max_workers=2) as pool:
            years = sorted({c["fiscal_year"] for c in chunks if c.get("fiscal_year")})
            scope = (
                f"Evidence is drawn from SEC 10-K filings (fiscal years in evidence: {years}). "
                "A claim is in scope when a filing states it, including "
                "third-party rankings or events that the filing reports. "
                "Company, fiscal year and filing scope are already enforced by "
                "retrieval: do NOT flag an answer for omitting the year or the "
                "company name."
            )
            relevance_future = pool.submit(
                contextvars.copy_context().run,
                check_answer_relevance, state["query"], answer, call_llm, scope,
            )
            citations_future = pool.submit(
                contextvars.copy_context().run,
                check_citations_batch,
                check_claims,
                chunk_text_by_id.get,
                checker,
            )
            is_relevant, scope_mismatch = relevance_future.result()
            try:
                results = citations_future.result()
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

        # Relevance gate: if the answer is off-topic, discard it regardless
        # of whether citations technically passed.
        if not is_relevant:
            reason = scope_mismatch or "answer off-topic for the question"
            state["answer"] = (
                f"Not found in the provided filings. "
                f"(The retrieved evidence did not contain the requested information: {reason})"
            )
            state["partial_result"] = True
            state["partial_result_reason"] = f"answer relevance check failed: {reason}"
            state["verification_report"] = []
            log_trace(
                state,
                "answer_verifier",
                "answer_verifier",
                state["query"],
                f"RELEVANCE FAILED: {reason}",
            )
            return state

        state["verification_report"] = xbrl_verification_entries + [  # type: ignore[typeddict-item]
            {
                "claim_id": r.claim_id,
                "cited_chunk_id": r.cited_chunk_id,
                "label": r.label.value,
                "passed": r.passed,
                "rationale": r.rationale,
                "evidence_quote": r.evidence_quote,
                "parent_chunk_id": parent_by_id.get(r.cited_chunk_id),
            }
            for r in results
        ]

        # v1 policy: flag inline, don't regenerate (ADDITION.md §3.2)
        answer = state.get("answer") or ""
        conflicts = state.get("conflicts")
        disputed_claim_ids: set[str] = set()
        cursor = 0
        for claim, result in zip(claims, results):
            cid = claim.cited_chunk_id
            flag = None
            if not result.passed:
                flag = result.label.value
            elif claim_is_disputed(conflicts, cid, claim.claim_text):
                flag = "conflicting evidence"  # entailed, but a conflicting sentence is about this claim
                disputed_claim_ids.add(claim.claim_id)
            idx = answer.find(cid, cursor)
            if idx == -1:
                if flag:
                    answer += f" [unverified: {flag}]"
                continue
            closers = [
                x for x in (answer.find("]", idx), answer.find("】", idx)) if x != -1
            ]
            end = (min(closers) + 1) if closers else idx + len(cid)
            if flag:
                marker = f" [unverified: {flag}]"
                answer = answer[:end] + marker + answer[end:]
                end += len(marker)
            cursor = end

        for r in state["verification_report"]:
            if r.get("claim_id") in disputed_claim_ids and r.get("passed"):
                r["passed"] = False
                r["label"] = "conflicting_evidence"

        # flag sentences that carry no citation tag at all, except
        # sentences whose numbers are arithmetic over cited figures
        derived_sents = _find_derived_sentences(answer)
        answer = _flag_uncited(answer, derived_sents)
        for d in derived_sents:
            state["verification_report"].append(
                {"claim_id": "derived", "cited_chunk_id": None,
                 "label": "derived", "passed": True, "rationale": d}
            )
        state["answer"] = answer  # type: ignore[typeddict-item]

        # If every claim failed verification, the answer is unreliable.
        if results and not any(r.passed for r in results):
            state["partial_result"] = True
            state["partial_result_reason"] = "all claims failed citation verification"

        if scope_mismatch:
            state["answer"] = f"Note: {scope_mismatch}\n\n{state['answer']}"
            log_trace(
                state, "answer_verifier", "scope_note", state["query"], scope_mismatch
            )

        log_trace(
            state,
            "answer_verifier",
            "answer_verifier",
            state["query"],
            f"{sum(1 for r in results if r.passed)} passed / "
            f"{sum(1 for r in results if not r.passed)} flagged of {len(results)} claims",
        )
        return state

    def _node(state: FinDocState) -> FinDocState:
        return apply_output_guard(_inner(state))

    return _node
