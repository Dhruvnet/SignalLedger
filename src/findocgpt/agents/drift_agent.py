# # # """Drift Agent — headline feature, DESIGN.md §8.3.

# # # call_llm signature is (system_prompt, user_prompt) -> str throughout this
# # # file, matching citation_checker.LLMJudgeEntailmentChecker's real signature —
# # # one callable serves both the drift-extraction call and (by default) the
# # # entailment-check call.

# # # Tool-bound only to: get_evidence_pack, get_prior_year_filing (§10.1).
# # # """

# # # from __future__ import annotations

# # # import json
# # # from dataclasses import dataclass
# # # from typing import Any, Callable
# # # import tiktoken
# # # import re

# # # from findocgpt.agents.state import FinDocState, log_trace
# # # from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
# # # from findocgpt.verification.citation_checker import (
# # #     CitationCheckerError,
# # #     CitationCheckResult,
# # #     EntailmentChecker,
# # #     EntailmentLabel,
# # #     LLMJudgeEntailmentChecker,
# # #     ProseClaim,
# # #     check_citations_batch,
# # #     citation_accuracy,
# # #     content_overlap_gate,
# # #     _content_words,
# # # )
# # # from findocgpt.security.provenance_wrapper import (
# # #     SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
# # #     contains_injection_signal,
# # #     wrap_chunks,
# # # )
# # # from findocgpt.agents.synthesis import _budget_chunks
# # # import logging

# # # logger = logging.getLogger(__name__)


# # # @dataclass
# # # class DriftFinding:
# # #     category: str
# # #     section: str
# # #     claim: str
# # #     cited_chunk_id: str
# # #     citation_label: str = "unchecked"
# # #     citation_passed: bool = False


# # # @register_tool("get_evidence_pack")
# # # def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
# # #     pack = state.get("evidence_pack")
# # #     if pack is None:
# # #         raise RuntimeError(
# # #             "evidence_pack not populated — retrieval stage must run first"
# # #         )
# # #     return pack


# # # @register_tool("get_prior_year_filing")
# # # def get_prior_year_filing(
# # #     state: FinDocState, current_year: int
# # # ) -> dict[str, Any] | None:
# # #     pack = get_evidence_pack(state)
# # #     years = sorted(state.get("resolved_years", []))
# # #     prior_years = [y for y in years if y < current_year]
# # #     if not prior_years:
# # #         return None
# # #     prior_year = prior_years[-1]
# # #     chunks = [c for c in pack.get("chunks", []) if c.get("fiscal_year") == prior_year]
# # #     return {"fiscal_year": prior_year, "chunks": chunks}


# # # _DRIFT_SYSTEM_PROMPT = f"""You compare two fiscal years of the same company's 10-K risk \
# # # disclosures. Identify language that is NEW, REMOVED, or MATERIALLY CHANGED between the \
# # # two years, restricted to Item 1A (risk factors), Item 1C (cybersecurity), and \
# # # going-concern/legal language.

# # # {SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE}

# # # Return strict JSON only, no markdown fences: a list of objects with fields:
# # # - category: "new"|"removed"|"changed"
# # # - section: "1A"|"1C"|"going_concern"
# # # - claim: one sentence, checkable against the cited chunk(s) alone. Use ONLY
# # #   topics and wording present in the cited chunk. Never add topics, examples or
# # #   figures from any other chunk or from memory.
# # # - cited_chunk_id: the PRIMARY chunk this claim is about (current-year chunk_id for
# # #   "new"/"changed", prior-year chunk_id for "removed") -- must be a real chunk_id
# # #   from the input, never invented
# # # - compared_chunk_id: the OTHER year's chunk_id. REQUIRED for "changed": it must
# # #   differ from cited_chunk_id and be the prior-year chunk holding the old wording.
# # #   For "new" and "removed", give the closest other-year chunk if one exists,
# # #   otherwise omit.
# # # """

# # # _DRIFT_USER_TEMPLATE = "CURRENT_YEAR_CHUNKS:\n{current}\n\nPRIOR_YEAR_CHUNKS:\n{prior}"

# # # _ENCODING = tiktoken.get_encoding("cl100k_base")  # close enough for gpt-oss estimate


# # # def _estimate_tokens(text: str) -> int:
# # #     return len(_ENCODING.encode(text))

# # # def _section_from_chunk_id(chunk_id: str, fallback: str) -> str:
# # #     if fallback == "going_concern":
# # #         return fallback
# # #     parts = chunk_id.split(":")
# # #     return parts[1] if len(parts) > 1 and parts[1] in ("1A", "1C") else fallback

# # # class DriftAgent:
# # #     def __init__(
# # #         self,
# # #         call_llm: Callable[[str, str], str],
# # #         entailment_checker: EntailmentChecker | None = None,
# # #         retrieve_other_year: Callable[[Any, int, str, int], list[str]] | None = None,
# # #     ):
# # #         self._call_llm = call_llm
# # #         self._retrieve_other_year = retrieve_other_year
# # #         self._entailment = entailment_checker or LLMJudgeEntailmentChecker(
# # #             call_llm=call_llm
# # #         )
# # #         self._tools = get_tools_for_agent(
# # #             "drift_agent"
# # #         )  # fail loud at construction if config drifts

# # #     def run(self, state: FinDocState) -> FinDocState:
# # #         pack = get_evidence_pack(state)
# # #         chunks = pack.get("chunks", [])
# # #         years = sorted(state.get("resolved_years", []))

# # #         if len(years) < 2:
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 "drift agent needs 2 resolved fiscal years, got fewer"
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 state["query"],
# # #                 "SKIPPED: insufficient years",
# # #             )
# # #             return state

# # #         current_year, prior_year = years[-1], years[-2]
# # #         current_chunks = [c for c in chunks if c.get("fiscal_year") == current_year]
# # #         prior_data = get_prior_year_filing(state, current_year)
# # #         prior_chunks = prior_data["chunks"] if prior_data else []
# # #         # print(
# # #         #     f"[DEBUG] current_year={current_year} chunks={len(current_chunks)} | prior_year={prior_year} chunks={len(prior_chunks)}"
# # #         # )

# # #         if not current_chunks or not prior_chunks:
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 f"missing evidence for one side of the comparison "
# # #                 f"(current={len(current_chunks)} prior={len(prior_chunks)})"
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 state["query"],
# # #                 "SKIPPED: missing evidence",
# # #             )
# # #             return state

# # #         # --- Security quarantine (fix for PROGRESS.md §4.6, 12% attack
# # #         # success rate on direct_override / role_play_jailbreak). Strip
# # #         # flagged chunks BEFORE they enter the drift-extraction prompt --
# # #         # fail-closed, matches the pattern already used for invented
# # #         # chunk_ids and empty LLM responses elsewhere in this file.
# # #         quarantined: list[tuple[str, str]] = []
# # #         for c in current_chunks + prior_chunks:
# # #             signal = contains_injection_signal(c["text"])
# # #             if signal:
# # #                 quarantined.append((c["chunk_id"], signal))

# # #         if quarantined:
# # #             quarantined_ids = {q[0] for q in quarantined}
# # #             current_chunks = [
# # #                 c for c in current_chunks if c["chunk_id"] not in quarantined_ids
# # #             ]
# # #             prior_chunks = [
# # #                 c for c in prior_chunks if c["chunk_id"] not in quarantined_ids
# # #             ]
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 "chunk_quarantine",
# # #                 f"SECURITY: quarantined {len(quarantined)} chunk(s) with "
# # #                 f"injection signal: {quarantined}",
# # #             )

# # #         if not current_chunks or not prior_chunks:
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 f"missing evidence after security quarantine "
# # #                 f"(current={len(current_chunks)} prior={len(prior_chunks)})"
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 "chunk_quarantine",
# # #                 "SKIPPED: quarantine emptied evidence",
# # #             )
# # #             return state

# # #         current_chunks_budgeted = _budget_chunks(
# # #             current_chunks, max_chunks=8, max_chars_per_chunk=1500
# # #         )
# # #         prior_chunks_budgeted = _budget_chunks(
# # #             prior_chunks, max_chunks=8, max_chars_per_chunk=1500
# # #         )

# # #         user_prompt = _DRIFT_USER_TEMPLATE.format(
# # #             current=wrap_chunks(current_chunks_budgeted),
# # #             prior=wrap_chunks(prior_chunks_budgeted),
# # #         )
# # #         # print(
# # #         #     f"[DEBUG] after budget: current={len(current_chunks_budgeted)} prior={len(prior_chunks_budgeted)}"
# # #         # )
# # #         # print(f"[DEBUG] current chunk_ids: {[c['chunk_id'] for c in current_chunks]}")
# # #         # print(f"[DEBUG] prior chunk_ids: {[c['chunk_id'] for c in prior_chunks]}")

# # #         est_tokens = _estimate_tokens(_DRIFT_SYSTEM_PROMPT) + _estimate_tokens(
# # #             user_prompt
# # #         )
# # #         est_tokens_with_output = (
# # #             est_tokens + 2048
# # #         )  # must match groq_client's max_tokens
# # #         if est_tokens_with_output > 7800:  # tight headroom under the 8000 hard cap
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 f"evidence pack too large for provider TPM limit "
# # #                 f"(~{est_tokens_with_output} tokens incl. output budget, cap 8000) -- "
# # #                 f"reduce max_chunks_per_year in run_eval.py"
# # #             )
# # #             # NOTE: a stray log_trace here used to reference `passing`,
# # #             # `flagged`, `findings` -- none exist yet on this early-return
# # #             # path, so any over-budget request raised UnboundLocalError and
# # #             # surfaced from the API as a 500 instead of a clean partial_result.
# # #             # log_trace(
# # #             #     state,
# # #             #     "drift_agent",
# # #             #     "drift_agent",
# # #             #     user_prompt[:200],
# # #             #     f"{len(passing)} passed / {len(flagged)} flagged of {len(findings)} findings",
# # #             # )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 "evidence_sizing",
# # #                 f"current_chunks={len(current_chunks)} prior_chunks={len(prior_chunks)} "
# # #                 f"budgeted_current={len(current_chunks_budgeted)} budgeted_prior={len(prior_chunks_budgeted)}",
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 "token_budget",
# # #                 f"OVER: {est_tokens_with_output}",
# # #             )
# # #             return state

# # #         raw = self._call_llm(_DRIFT_SYSTEM_PROMPT, user_prompt)

# # #         state["_debug_raw_llm_output"] = raw
# # #         # print(f"[DEBUG] raw LLM output:\n{raw}\n[END DEBUG]")

# # #         # Fail clearly if the provider returned no usable content.
# # #         if not raw or not raw.strip():
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 "drift agent LLM returned an empty response"
# # #             )

# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 user_prompt[:200],
# # #                 "EMPTY LLM RESPONSE",
# # #             )

# # #             return state

# # #         try:
# # #             cleaned = re.sub(
# # #                 r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE
# # #             ).strip()
# # #             raw_findings = json.loads(cleaned)
# # #             if not isinstance(raw_findings, list) or not all(
# # #                 isinstance(i, dict) for i in raw_findings
# # #             ):
# # #                 raise json.JSONDecodeError("expected list of objects", cleaned, 0)
# # #         except json.JSONDecodeError as exc:
# # #             print("\n=== DRIFT AGENT RAW LLM OUTPUT ===")
# # #             print(raw)
# # #             print("=== END RAW LLM OUTPUT ===")
# # #             print(f"JSON error: {exc}")

# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 "drift agent LLM output failed JSON schema validation"
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 user_prompt[:200],
# # #                 f"BAD JSON: {raw[:200]}",
# # #             )
# # #             return state

# # #         chunk_text_by_id = {
# # #             c["chunk_id"]: c["text"] for c in current_chunks + prior_chunks
# # #         }
# # #         year_by_id = {
# # #             c["chunk_id"]: c.get("fiscal_year") for c in current_chunks + prior_chunks
# # #         }

# # #         claims: list[ProseClaim] = []
# # #         comparison_claims: list = []
# # #         raw_by_claim_id: dict[str, dict] = {}

# # #         for i, item in enumerate(raw_findings):
# # #             claim_id = f"finding-{i}"
# # #             raw_by_claim_id[claim_id] = item
# # #             category = item.get("category", "changed")

# # #             # Comparison-check path (two-premise: prior vs current) only
# # #             # applies when the LLM actually supplied compared_chunk_id.
# # #             # Everything else -- "changed" claims, and "new"/"removed"
# # #             # claims that DIDN'T get a compared_chunk_id from the LLM --
# # #             # falls back to standard single-chunk entailment against
# # #             # cited_chunk_id. This is strictly better than force-failing
# # #             # underspecified new/removed claims as NEUTRAL: the standard
# # #             # path still fails closed on an invented chunk_id (via
# # #             # check_citations_batch), and still correctly passes claims
# # #             # that are genuinely grounded in their cited chunk -- it just
# # #             # doesn't get the extra rigor of checking absence-from-the-
# # #             # other-year. Comparison checking is an enhancement when the
# # #             # LLM gives us enough to do it, not a requirement that everything
# # #             # else must be judged against.
# # #             # Every drift finding is a cross-year claim, so every one goes
# # #             # through the comparison path. No single-chunk fallback.
# # #             comparison_claims.append(
# # #                 (
# # #                     claim_id,
# # #                     item.get("cited_chunk_id", ""),
# # #                     item.get("compared_chunk_id", ""),
# # #                     item.get("claim", ""),
# # #                 )
# # #             )

# # #         try:
# # #             check_results = check_citations_batch(
# # #                 claims, get_chunk_text=chunk_text_by_id.get, checker=self._entailment
# # #             )

# # #             current_full_budgeted = _budget_chunks(
# # #                 current_chunks, max_chunks=3, max_chars_per_chunk=2000
# # #             )
# # #             prior_full_budgeted = _budget_chunks(
# # #                 prior_chunks, max_chunks=3, max_chars_per_chunk=2000
# # #             )

# # #             current_year_full_text = "\n\n".join(
# # #                 c["text"] for c in current_full_budgeted
# # #             )
# # #             prior_year_full_text = "\n\n".join(c["text"] for c in prior_full_budgeted)

# # #             comparison_prompt_tokens = _estimate_tokens(
# # #                 current_year_full_text
# # #             ) + _estimate_tokens(prior_year_full_text)
# # #             if comparison_prompt_tokens > 7000:
# # #                 logger.warning(
# # #                     f"[drift_agent] comparison check text still large: {comparison_prompt_tokens} tokens"
# # #                 )

# # #             # for claim_id, cited_id, compared_id, claim_text in comparison_claims:
# # #             #     item = raw_by_claim_id[claim_id]
# # #             #     category = item.get("category")

# # #             #     if category == "removed":
# # #             #         prior_text = chunk_text_by_id.get(cited_id)
# # #             #         current_text = current_year_full_text  # ALL current chunks, not one
# # #             #     else:  # "new"
# # #             #         prior_text = prior_year_full_text  # ALL prior chunks, not one
# # #             #         current_text = chunk_text_by_id.get(cited_id)

# # #             #     if prior_text is None or current_text is None:
# # #             #         check_results.append(
# # #             #             CitationCheckResult(
# # #             #                 claim_id=claim_id,
# # #             #                 cited_chunk_id=cited_id,
# # #             #                 label=EntailmentLabel.CONTRADICT,
# # #             #                 passed=False,
# # #             #                 confidence=1.0,
# # #             #                 rationale="prior or compared chunk not found in storage",
# # #             #             )
# # #             #         )
# # #             #         continue

# # #             #     result = self._entailment.check_comparison(
# # #             #         prior_premise=prior_text,
# # #             #         current_premise=current_text,
# # #             #         hypothesis=claim_text,
# # #             #     )
# # #             #     check_results.append(
# # #             #         CitationCheckResult(
# # #             #             claim_id=claim_id,
# # #             #             cited_chunk_id=cited_id,
# # #             #             label=result.label,
# # #             #             passed=result.label == EntailmentLabel.ENTAIL,
# # #             #             confidence=result.confidence,
# # #             #             rationale=result.rationale,
# # #             #             evidence_quote=result.evidence_quote,
# # #             #         )
# # #             #     )

# # #             def _other_year_text(claim_text, year, fallback):
# # #                 if self._retrieve_other_year is None:
# # #                     return fallback
# # #                 got = self._retrieve_other_year(
# # #                     state["resolved_cik"], year, claim_text, 5
# # #                 )
# # #                 got = [g[:1200] for g in got[:3]]
# # #                 return "\n\n".join(dict.fromkeys(got + [fallback]))

# # #             def _run_comparison(args):
# # #                 claim_id, cited_id, compared_id, claim_text = args
# # #                 category = raw_by_claim_id[claim_id].get("category")

# # #                 def fail(why: str) -> CitationCheckResult:
# # #                     return CitationCheckResult(
# # #                         claim_id=claim_id,
# # #                         cited_chunk_id=cited_id,
# # #                         label=EntailmentLabel.NEUTRAL,
# # #                         passed=False,
# # #                         confidence=1.0,
# # #                         rationale=why,
# # #                     )

# # #                 cited_text = chunk_text_by_id.get(cited_id)
# # #                 if cited_text is None:
# # #                     return fail("cited chunk not found in storage")

# # #                 cited_year = year_by_id.get(cited_id)

# # #                 if category == "new":
# # #                     if cited_year != current_year:
# # #                         return fail("new must cite a current-year chunk")
# # #                     prior_text = _other_year_text(claim_text, prior_year, prior_year_full_text)
# # #                     current_text = cited_text
# # #                 elif category == "removed":
# # #                     if cited_year != prior_year:
# # #                         return fail("removed must cite a prior-year chunk")
# # #                     prior_text = cited_text
# # #                     current_text = _other_year_text(claim_text, current_year, current_year_full_text)
# # #                 elif category == "changed":
# # #                     if not compared_id or compared_id == cited_id:
# # #                         return fail("changed needs two different chunks")
# # #                     compared_text = chunk_text_by_id.get(compared_id)
# # #                     if compared_text is None:
# # #                         return fail("compared chunk not found in storage")
# # #                     if (
# # #                         cited_year != current_year
# # #                         or year_by_id.get(compared_id) != prior_year
# # #                     ):
# # #                         return fail(
# # #                             "changed needs one prior-year and one current-year chunk"
# # #                         )
# # #                     prior_text = compared_text
# # #                     current_text = cited_text
# # #                 else:
# # #                     return fail(f"unknown category {category!r}")


# # #                 if category in ("new", "removed"):
# # #                     other_side = current_text if category == "removed" else prior_text
# # #                     h_words = _content_words(claim_text)
# # #                     if h_words:
# # #                         best = max(
# # #                             (
# # #                                 len(h_words & _content_words(p)) / len(h_words)
# # #                                 for p in other_side.split("\n\n")
# # #                                 if p.strip()
# # #                             ),
# # #                             default=0.0,
# # #                         )
# # #                         if best >= 0.6:
# # #                             return CitationCheckResult(
# # #                                 claim_id=claim_id,
# # #                                 cited_chunk_id=cited_id,
# # #                                 label=EntailmentLabel.CONTRADICT,
# # #                                 passed=False,
# # #                                 confidence=0.6,
# # #                                 rationale=f"other year already covers claim (word coverage {best:.2f})",
# # #                             )

# # #                 gate_ok, _ = content_overlap_gate(cited_text, claim_text)
# # #                 if not gate_ok:
# # #                     return fail("claim shares no topical words with its cited chunk")

# # #                 h_words = _content_words(claim_text)
# # #                 cov = len(h_words & _content_words(cited_text)) / max(len(h_words), 1)
# # #                 if cov < 0.35:
# # #                     return fail(f"cited chunk covers only {cov:.0%} of claim vocabulary")

# # #                 result = self._entailment.check_comparison(
# # #                     prior_premise=prior_text,
# # #                     current_premise=current_text,
# # #                     hypothesis=f"[{category.upper()}] {claim_text}",
# # #                 )
# # #                 return CitationCheckResult(
# # #                     claim_id=claim_id,
# # #                     cited_chunk_id=cited_id,
# # #                     label=result.label,
# # #                     passed=result.label == EntailmentLabel.ENTAIL,
# # #                     confidence=result.confidence,
# # #                     rationale=result.rationale,
# # #                     evidence_quote=result.evidence_quote,
# # #                 )

# # #             if comparison_claims:
# # #                 from concurrent.futures import ThreadPoolExecutor

# # #                 # with ThreadPoolExecutor(
# # #                 #     max_workers=min(len(comparison_claims), 4)
# # #                 # ) as pool:
# # #                 with ThreadPoolExecutor(
# # #                     max_workers=1
# # #                 ) as pool:
# # #                     comparison_results = list(
# # #                         pool.map(_run_comparison, comparison_claims)
# # #                     )
# # #                 check_results.extend(comparison_results)

# # #         except CitationCheckerError as exc:
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 f"citation checker judge failed to parse: {exc}"
# # #             )
# # #             log_trace(
# # #                 state,
# # #                 "drift_agent",
# # #                 "drift_agent",
# # #                 "citation_checker",
# # #                 f"FAILED: {exc}",
# # #             )
# # #             return state

# # #         findings = []
# # #         for result in check_results:
# # #             raw_item = raw_by_claim_id[result.claim_id]
# # #             findings.append(
# # #                 DriftFinding(
# # #                     category=raw_item.get("category", "changed"),
# # #                     section=_section_from_chunk_id(
# # #                         result.cited_chunk_id, raw_item.get("section", "1A")
# # #                     ),
# # #                     claim=raw_item.get("claim", ""),
# # #                     cited_chunk_id=result.cited_chunk_id,
# # #                     citation_label=result.label.value,
# # #                     citation_passed=result.passed,
# # #                 )
# # #             )

# # #         passing = [f for f in findings if f.citation_passed]
# # #         flagged = [f for f in findings if not f.citation_passed]

# # #         if flagged:
# # #             state["partial_result"] = True
# # #             state["partial_result_reason"] = (
# # #                 f"{len(flagged)} of {len(findings)} drift findings failed "
# # #                 f"cross-year verification and were withheld"
# # #             )


# # #         state["drift_findings"] = [f.__dict__ for f in findings]
# # #         state["report"] = {
# # #             "company_cik": state.get("resolved_cik"),
# # #             "years_compared": [prior_year, current_year],
# # #             "findings_passed": [f.__dict__ for f in passing],
# # #             "findings_flagged": [f.__dict__ for f in flagged],
# # #             "citation_accuracy": citation_accuracy(check_results),
# # #         }

# # #         log_trace(
# # #             state,
# # #             "drift_agent",
# # #             "drift_agent",
# # #             user_prompt[:200],
# # #             f"{len(passing)} passed / {len(flagged)} flagged of {len(findings)} findings",
# # #         )
# # #         return state


# # """Drift orchestration: deterministic detection, then LLM description.

# # Detection deliberately has no model call. The model sees one aligned
# # candidate at a time and only turns its two source spans into a concise,
# # checkable claim. This avoids treating a query-ranked sample as proof that a
# # disclosure did not exist in the other filing.
# # """
# # from __future__ import annotations

# # import json
# # import logging
# # import re
# # from dataclasses import asdict, dataclass
# # from pathlib import Path
# # from typing import Any, Callable

# # import yaml

# # from findocgpt.agents.drift_alignment import align, build_candidates, units_from_chunks
# # from findocgpt.agents.state import FinDocState, log_trace
# # from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
# # from findocgpt.security.provenance_wrapper import (
# #     SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
# #     contains_injection_signal,
# # )
# # from findocgpt.verification.citation_checker import (
# #     CitationCheckerError,
# #     EntailmentChecker,
# #     EntailmentLabel,
# #     LLMJudgeEntailmentChecker,
# # )

# # logger = logging.getLogger(__name__)


# # @dataclass
# # class DriftFinding:
# #     category: str
# #     section: str
# #     claim: str
# #     cited_chunk_id: str
# #     compared_chunk_id: str | None
# #     prior_chunk_id: str | None
# #     current_chunk_id: str | None
# #     citation_label: str
# #     citation_passed: bool
# #     rationale: str
# #     evidence_quote: str = ""


# # @dataclass(frozen=True)
# # class DriftConfig:
# #     sections: tuple[str, ...] = ("1A", "1C")
# #     similarity_threshold: float = 0.72
# #     delta_threshold: float = 0.12
# #     max_candidates: int = 24


# # def load_drift_config(path: Path = Path("configs/agents.yaml")) -> DriftConfig:
# #     """Read tunables without weakening the tool-binding schema."""
# #     if not path.exists():
# #         return DriftConfig()
# #     with path.open(encoding="utf-8") as handle:
# #         raw = (yaml.safe_load(handle) or {}).get("drift") or {}
# #     sections = tuple(str(section) for section in raw.get("sections", ("1A", "1C")))
# #     return DriftConfig(
# #         sections=sections or ("1A", "1C"),
# #         similarity_threshold=float(raw.get("similarity_threshold", 0.72)),
# #         delta_threshold=float(raw.get("delta_threshold", 0.12)),
# #         max_candidates=int(raw.get("max_candidates", 24)),
# #     )


# # @register_tool("get_evidence_pack")
# # def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
# #     pack = state.get("evidence_pack")
# #     if pack is None:
# #         raise RuntimeError("evidence_pack not populated — retrieval stage must run first")
# #     return pack


# # _DRIFT_SYSTEM_PROMPT = f"""You describe one already-detected difference between
# # two fiscal-year SEC disclosure excerpts. Do not search for additional changes.

# # {SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE}

# # Return strict JSON only: {{"claim": "one concise, checkable sentence"}}.
# # The sentence must describe only the supplied prior/current excerpts, must not
# # invent facts, and must fit the supplied category (new, removed, or changed)."""


# # def _clean_json(raw: str) -> dict[str, Any]:
# #     cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
# #     value = json.loads(cleaned)
# #     if not isinstance(value, dict) or not isinstance(value.get("claim"), str):
# #         raise ValueError("expected an object containing a string claim")
# #     if not value["claim"].strip():
# #         raise ValueError("claim was empty")
# #     return value


# # class DriftAgent:
# #     def __init__(
# #         self,
# #         call_llm: Callable[[str, str], str],
# #         entailment_checker: EntailmentChecker | None = None,
# #         *,
# #         similarity_threshold: float = 0.72,
# #         delta_threshold: float = 0.12,
# #         max_candidates: int = 24,
# #     ):
# #         self._call_llm = call_llm
# #         self._entailment = entailment_checker or LLMJudgeEntailmentChecker(call_llm=call_llm)
# #         self._similarity_threshold = similarity_threshold
# #         self._delta_threshold = delta_threshold
# #         self._max_candidates = max_candidates
# #         self._tools = get_tools_for_agent("drift_agent")

# #     @staticmethod
# #     def _partial(state: FinDocState, reason: str) -> FinDocState:
# #         state["partial_result"] = True
# #         state["partial_result_reason"] = reason
# #         log_trace(state, "drift_agent", "drift_agent", state["query"], f"SKIPPED: {reason}")
# #         return state

# #     def _describe(self, candidate: dict[str, Any]) -> tuple[str | None, str | None]:
# #         prompt = (
# #             f"CATEGORY: {candidate['category']}\nSECTION: {candidate['section']}\n\n"
# #             f"PRIOR EXCERPT:\n{candidate['prior_text'][:6000] or '(none)'}\n\n"
# #             f"CURRENT EXCERPT:\n{candidate['current_text'][:6000] or '(none)'}"
# #         )
# #         last_error: str | None = None
# #         for _ in range(2):
# #             try:
# #                 return _clean_json(self._call_llm(_DRIFT_SYSTEM_PROMPT, prompt))["claim"], None
# #             except (json.JSONDecodeError, TypeError, ValueError) as exc:
# #                 last_error = str(exc)
# #                 logger.warning("drift candidate description was invalid JSON: %s", exc)
# #         return None, f"candidate description failed JSON validation twice: {last_error}"

# #     @staticmethod
# #     def _flag(candidate: dict[str, Any], reason: str) -> DriftFinding:
# #         cited = candidate["current_chunk_id"] or candidate["prior_chunk_id"] or ""
# #         return DriftFinding(
# #             category=candidate["category"], section=candidate["section"], claim="",
# #             cited_chunk_id=cited,
# #             compared_chunk_id=(candidate["prior_chunk_id"] if candidate["category"] != "removed" else candidate["current_chunk_id"]),
# #             prior_chunk_id=candidate["prior_chunk_id"], current_chunk_id=candidate["current_chunk_id"],
# #             citation_label=EntailmentLabel.NEUTRAL.value, citation_passed=False,
# #             rationale=reason,
# #         )

# #     def run(self, state: FinDocState) -> FinDocState:
# #         years = sorted(state.get("resolved_years", []))
# #         if len(years) < 2:
# #             return self._partial(state, "drift agent needs 2 resolved fiscal years, got fewer")
# #         prior_year, current_year = years[-2:]
# #         chunks = get_evidence_pack(state).get("chunks", [])
# #         prior_chunks = [chunk for chunk in chunks if chunk.get("fiscal_year") == prior_year]
# #         current_chunks = [chunk for chunk in chunks if chunk.get("fiscal_year") == current_year]
# #         if not prior_chunks or not current_chunks:
# #             return self._partial(
# #                 state,
# #                 f"missing evidence for one side of the comparison (current={len(current_chunks)} prior={len(prior_chunks)})",
# #             )

# #         prior_units = units_from_chunks(prior_chunks)
# #         current_units = units_from_chunks(current_chunks)
# #         if not prior_units or not current_units:
# #             return self._partial(state, "full drift sections contained no usable prose units")

# #         alignments = align(prior_units, current_units, similarity_threshold=self._similarity_threshold)
# #         candidates = build_candidates(alignments, delta_threshold=self._delta_threshold)
# #         candidates = sorted(candidates, key=lambda candidate: candidate.delta_score, reverse=True)[: self._max_candidates]
# #         candidate_dicts = [candidate.as_dict() for candidate in candidates]
# #         state["drift_candidates"] = candidate_dicts

# #         coverage = {
# #             "prior_units": len(prior_units),
# #             "current_units": len(current_units),
# #             "aligned_units": sum(1 for item in alignments if item.prior and item.current),
# #             "candidates": len(candidate_dicts),
# #             "passed": 0,
# #             "flagged": 0,
# #         }
# #         state["drift_coverage"] = coverage

# #         passed: list[DriftFinding] = []
# #         flagged: list[DriftFinding] = []
# #         for candidate in candidate_dicts:
# #             if contains_injection_signal(candidate["prior_text"] or candidate["current_text"]):
# #                 flagged.append(self._flag(candidate, "candidate failed the injection screen"))
# #                 continue
# #             claim, error = self._describe(candidate)
# #             if error or claim is None:
# #                 flagged.append(self._flag(candidate, error or "candidate could not be described"))
# #                 continue
# #             try:
# #                 verdict = self._entailment.check_comparison(
# #                     candidate["prior_text"], candidate["current_text"],
# #                     f"[{candidate['category'].upper()}] {claim}",
# #                 )
# #             except CitationCheckerError as exc:
# #                 flagged.append(self._flag(candidate, f"citation judge failed: {exc}"))
# #                 continue

# #             cited = candidate["current_chunk_id"] or candidate["prior_chunk_id"] or ""
# #             finding = DriftFinding(
# #                 category=candidate["category"], section=candidate["section"], claim=claim,
# #                 cited_chunk_id=cited,
# #                 compared_chunk_id=(candidate["prior_chunk_id"] if candidate["category"] != "removed" else candidate["current_chunk_id"]),
# #                 prior_chunk_id=candidate["prior_chunk_id"], current_chunk_id=candidate["current_chunk_id"],
# #                 citation_label=verdict.label.value,
# #                 citation_passed=verdict.label == EntailmentLabel.ENTAIL,
# #                 rationale=verdict.rationale, evidence_quote=verdict.evidence_quote,
# #             )
# #             (passed if finding.citation_passed else flagged).append(finding)

# #         coverage["passed"] = len(passed)
# #         coverage["flagged"] = len(flagged)
# #         all_findings = [asdict(finding) for finding in [*passed, *flagged]]
# #         state["drift_findings"] = all_findings
# #         state["report"] = {
# #             "years_compared": [prior_year, current_year],
# #             "findings_passed": [asdict(finding) for finding in passed],
# #             "findings_flagged": [asdict(finding) for finding in flagged],
# #             "citation_accuracy": len(passed) / len(all_findings) if all_findings else 1.0,
# #             "coverage": coverage,
# #         }
# #         if flagged:
# #             state["partial_result"] = True
# #             state["partial_result_reason"] = "one or more drift candidates failed verification"
# #         log_trace(
# #             state, "drift_agent", "drift_agent", state["query"],
# #             f"units prior={len(prior_units)} current={len(current_units)} candidates={len(candidate_dicts)} passed={len(passed)} flagged={len(flagged)}",
# #         )
# #         return state


# """Drift orchestration. Detection and verification are code. The model gets
# ONE call, only to phrase summaries for the top-ranked blocks."""
# from __future__ import annotations
# import numpy as np
# import json
# import logging
# import os
# import re
# import time
# from dataclasses import asdict, dataclass
# from pathlib import Path
# from typing import Any, Callable

# import yaml

# from findocgpt.agents.drift_alignment import (
#     AlignConfig,
#     Block,
#     DriftInputError,
#     content_words,
#     detect_drift,
#     norm,
#     numbers,
# )
# from findocgpt.agents.state import FinDocState, log_trace
# from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
# from findocgpt.security.chunk_sanitizer import detect_injection
# from findocgpt.security.provenance_wrapper import (
#     SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
#     contains_injection_signal,
# )

# logger = logging.getLogger(__name__)


# @dataclass
# class DriftFinding:
#     block_id: str
#     category: str                 # new | removed | changed
#     section: str
#     section_level: bool
#     summary_status: str           # quote_anchored | unverified | unsummarized | withheld_injection
#     summary: str | None
#     evidence_quote: str
#     rationale: str
#     prior_chunk_ids: list[str]
#     current_chunk_ids: list[str]
#     prior_excerpt: str
#     current_excerpt: str
#     salience: float
#     numeric_only: bool = False


# @dataclass(frozen=True)
# class DriftConfig:
#     sections: tuple[str, ...] = ("1A", "1C")
#     match_threshold: float = 0.80
#     absorb_threshold: float = 0.88
#     pair_overlap: float = 0.25
#     absorb_overlap: float = 0.50
#     unchanged_ratio: float = 0.93
#     rescue_threshold: float = 0.70
#     rescue_overlap: float = 0.20
#     max_summaries: int = 10
#     summary_batch_size: int = 5
#     excerpt_chars: int = 600
#     prompt_token_budget: int = 5000

#     def align_config(self) -> AlignConfig:
#         return AlignConfig(
#             match_threshold=self.match_threshold,
#             absorb_threshold=self.absorb_threshold,
#             pair_overlap=self.pair_overlap,
#             absorb_overlap=self.absorb_overlap,
#             unchanged_ratio=self.unchanged_ratio,
#             rescue_threshold=self.rescue_threshold,
#             rescue_overlap=self.rescue_overlap,
#         )


# def _default_config_path() -> Path:
#     repo = Path(__file__).resolve().parents[3] / "configs" / "agents.yaml"
#     return repo if repo.exists() else Path("configs/agents.yaml")


# def load_drift_config(path: Path | None = None) -> DriftConfig:
#     path = path or _default_config_path()
#     if not path.exists():
#         return DriftConfig()
#     with path.open(encoding="utf-8") as fh:
#         raw = (yaml.safe_load(fh) or {}).get("drift") or {}
#     d = DriftConfig()
#     return DriftConfig(
#         sections=tuple(str(s) for s in raw.get("sections", d.sections)) or d.sections,
#         match_threshold=float(raw.get("match_threshold", d.match_threshold)),
#         absorb_threshold=float(raw.get("absorb_threshold", d.absorb_threshold)),
#         pair_overlap=float(raw.get("pair_overlap", d.pair_overlap)),
#         absorb_overlap=float(raw.get("absorb_overlap", d.absorb_overlap)),
#         unchanged_ratio=float(raw.get("unchanged_ratio", d.unchanged_ratio)),
#         rescue_threshold=float(raw.get("rescue_threshold", d.rescue_threshold)),
#         rescue_overlap=float(raw.get("rescue_overlap", d.rescue_overlap)),
#         max_summaries=int(raw.get("max_summaries", d.max_summaries)),
#         summary_batch_size=int(raw.get("summary_batch_size", d.summary_batch_size)),
#         excerpt_chars=int(raw.get("excerpt_chars", d.excerpt_chars)),
#         prompt_token_budget=int(raw.get("prompt_token_budget", d.prompt_token_budget)),
#     )


# @register_tool("get_evidence_pack")
# def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
#     pack = state.get("evidence_pack")
#     if pack is None:
#         raise RuntimeError("evidence_pack not populated — retrieval stage must run first")
#     return pack

# _REL_WEIGHT = 6.0  # query-relevance weight in ranking; was 3.0. Tune by eye on 2 queries

# _DRIFT_SYSTEM_PROMPT = (
#     "You summarize differences between two fiscal years of an SEC 10-K disclosure. "
#     "Each item has an id, a category chosen by code (new = only in the current year, "
#     "removed = only in the prior year, changed = reworded in both) and PRIOR / CURRENT "
#     "excerpts. Do not re-decide the category and do not look for other changes.\n\n"
#     + SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE
#     + "\n\nReturn strict JSON only, no markdown fences: a list with exactly one object "
#     'per item: {"id": "<id as given>", "summary": "<one sentence, max 35 words>", '
#     '"quote": "<8 to 25 consecutive words copied exactly from an excerpt>"}.\n'
#     "Rules: use only facts present in that item's excerpts; write no figure that is "
#     "not in the excerpts; for removed items quote PRIOR, for new items quote CURRENT, "
#     "for changed items quote either. Describe only the single sentence your quote "
#     "comes from; never merge topics from different sentences; never write vague "
#     "summaries like 'wording modified' or call a changed item 'unchanged' -- state "
#     "concretely what differs."
# )


# def _hostile(text: str) -> bool:
#     return bool(text) and (bool(contains_injection_signal(text)) or detect_injection(text) is not None)


# def _excerpt(text: str, limit: int) -> str:
#     text = " ".join(text.split())
#     if len(text) <= limit:
#         return text
#     return text[:limit].rsplit(" ", 1)[0] + " …"


# def _parse_batch(raw: str) -> list[dict[str, Any]]:
#     cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
#     cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
#     value = json.loads(cleaned)
#     if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
#         raise ValueError("expected a JSON list of objects")
#     return value

# _MAX_QUOTE_WORDS = 25

# def _verify(item: dict, shown_prior: str, shown_current: str, category: str) -> tuple[bool, str]:
#     summary, quote = item.get("summary"), item.get("quote")
#     if not isinstance(summary, str) or not summary.strip():
#         return False, "summary missing"
#     if len(summary.split()) > 60:
#         return False, "summary too long"
#     if not isinstance(quote, str):
#         return False, "quote missing"
#     quote = quote.strip()
#     m = re.search(r"([.!?][\"')\]]?)\s+[A-Z0-9]", quote)
#     if m:
#         quote = quote[: m.end(1)]          # cut at first sentence end
#     words = quote.split()
#     if len(words) > _MAX_QUOTE_WORDS:
#         quote = " ".join(words[:_MAX_QUOTE_WORDS])
#     item["quote"] = quote                  # run() reads item["quote"] after verify
#     nq = norm(quote)
#     if len(nq.split()) < 5:
#         return False, "quote too short"
#     if category == "changed":
#         diff = content_words(shown_prior) ^ content_words(shown_current)
#         if not (content_words(quote) & diff):
#             return False, "quote does not touch the changed wording"
#     sources = {"removed": [shown_prior], "new": [shown_current]}.get(
#         category, [shown_prior, shown_current]
#     )
#     if not any(nq in norm(s) for s in sources):
#         return False, "quote not found verbatim in source excerpt"
#     if not numbers(summary) <= numbers(shown_prior + " " + shown_current):
#         return False, "summary contains a figure absent from the excerpts"
#     return True, "quote found verbatim in source excerpt"


# def _display_excerpt(b: Block, limit: int = 300) -> tuple[str, str]:
#     prior = _excerpt(b.prior_text, limit) if b.category in ("removed", "changed") else ""
#     current = _excerpt(b.current_text, limit) if b.category in ("new", "changed") else ""
#     return prior, current


# class DriftAgent:
#     def __init__(
#         self,
#         call_llm: Callable[[str, str], str],
#         embedder,
#         config: DriftConfig | None = None,
#     ):
#         self._call_llm = call_llm
#         self._embedder = embedder
#         self._cfg = config or DriftConfig()
#         self._tools = get_tools_for_agent("drift_agent")  # fail loud if config drifts

#     @staticmethod
#     def _partial(state: FinDocState, reason: str) -> FinDocState:
#         state["partial_result"] = True
#         state["partial_result_reason"] = reason
#         log_trace(state, "drift_agent", "drift_agent", state["query"], f"SKIPPED: {reason}")
#         return state

#     def _build_prompt(self, blocks: list[Block]) -> tuple[str, dict[str, tuple[str, str]]]:
#         shown: dict[str, tuple[str, str]] = {}
#         parts = []
#         e = self._cfg.excerpt_chars
#         for b in blocks:
#             sp = _excerpt(b.prior_text, e)
#             sc = _excerpt(b.current_text, e)
#             shown[b.block_id] = (sp, sc)
#             tag = " (entire section)" if b.section_level else ""
#             parts.append(
#                 f"[{b.block_id}] category={b.category} section={b.item}{tag}\n"
#                 f"PRIOR: {sp or '(none)'}\nCURRENT: {sc or '(none)'}"
#             )
#         return "\n\n".join(parts), shown

#     def _summarize(self, eligible: list[Block]):
#         """Batched model calls. A failed batch loses only its own blocks.
#         Returns (sent_blocks, shown, described, errors_by_block_id)."""
#         sent = eligible[: self._cfg.max_summaries]
#         shown: dict[str, tuple[str, str]] = {}
#         described: dict[str, dict] = {}
#         errors: dict[str, str] = {}
#         size = max(1, self._cfg.summary_batch_size)
#         for start in range(0, len(sent), size):
#             batch = sent[start : start + size]
#             prompt, batch_shown = self._build_prompt(batch)
#             shown.update(batch_shown)
#             last_err = ""
#             for attempt in range(2):
#                 try:
#                     items = _parse_batch(self._call_llm(_DRIFT_SYSTEM_PROMPT, prompt))
#                     for item in items:
#                         iid = item.get("id")
#                         if isinstance(iid, str) and iid in batch_shown and iid not in described:
#                             described[iid] = item
#                     missing = set(batch_shown) - {i.get("id") for i in items}
#                     if missing:
#                         logger.warning(
#                             "[DRIFT-SUM] sent=%s got=%s missing=%s",
#                             list(batch_shown), [i.get("id") for i in items], sorted(missing),
#                         )
#                     last_err = ""
#                     break
#                 except Exception as exc:
#                     logger.warning("drift summary batch failed (attempt %d): %s", attempt + 1, exc)
#                     last_err = f"summary call failed: {exc}"
#             if last_err:
#                 for b in batch:
#                     errors[b.block_id] = last_err
#         return sent, shown, described, errors


#     def run(self, state: FinDocState) -> FinDocState:
#         years = sorted(state.get("resolved_years", []))
#         if len(years) < 2:
#             return self._partial(state, "drift agent needs 2 resolved fiscal years, got fewer")
#         prior_year, current_year = years[-2:]
#         chunks = get_evidence_pack(state).get("chunks", [])
#         prior_chunks = [c for c in chunks if c.get("fiscal_year") == prior_year]
#         current_chunks = [c for c in chunks if c.get("fiscal_year") == current_year]
#         if not prior_chunks or not current_chunks:
#             return self._partial(
#                 state,
#                 f"missing evidence for one side of the comparison "
#                 f"(current={len(current_chunks)} prior={len(prior_chunks)})",
#             )

#         t0 = time.perf_counter()
#         try:
#             det = detect_drift(
#                 prior_chunks, current_chunks,
#                 self._embedder.embed_documents, self._cfg.align_config(),
#             )
#         except DriftInputError as exc:
#             return self._partial(state, str(exc))
#         except Exception as exc:
#             logger.exception("drift alignment failed")
#             return self._partial(state, f"alignment failed: {exc}")

#         t_detect = time.perf_counter() - t0
#         t1 = time.perf_counter()
#         blocks = det.blocks
#         if blocks:
#             vecs = np.asarray(
#                 self._embedder.embed_documents(
#                     [state["query"]]
#                     + [(b.prior_text + " " + b.current_text)[:600] for b in blocks]
#                 ),
#                 dtype=np.float32,
#             )
#             vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
#             rel = vecs[1:] @ vecs[0]
#             span = float(rel.max() - rel.min()) or 1.0
#             for b, r in zip(blocks, rel):
#                 b.salience += _REL_WEIGHT * float((r - rel.min()) / span)
#             blocks.sort(key=lambda b: (b.numeric_only, -b.salience))
#             text = [b for b in blocks if not b.numeric_only]
#             struct = [b for b in text if b.category != "changed"][:5]
#             rest = [b for b in text if all(b is not s for s in struct)]
#             top = sorted(struct + rest[: max(0, 10 - len(struct))], key=lambda b: -b.salience)
#             top_ids = {id(b) for b in top}
#             blocks = (
#                 top
#                 + [b for b in text if id(b) not in top_ids]
#                 + [b for b in blocks if b.numeric_only]
#             )
#         for n, b in enumerate(blocks):
#             b.block_id = f"b{n}"
#         ids = [b.block_id for b in blocks]
#         if any(not i for i in ids) or len(set(ids)) != len(ids):
#             return self._partial(
#                 state,
#                 f"block id assignment broken: {len(set(ids))} unique of {len(ids)}",
#             )
#         state["drift_candidates"] = [b.as_dict() for b in blocks]  # type: ignore[typeddict-item]

#         hostile = {b.block_id for b in blocks if _hostile(b.prior_text) or _hostile(b.current_text)}
#         t_rel = time.perf_counter() - t1
#         eligible = [b for b in blocks if b.block_id not in hostile and not b.numeric_only]
#         t2 = time.perf_counter()
#         sent, shown, described, errors = self._summarize(eligible) if eligible else ([], {}, {}, {})
#         t_llm = time.perf_counter() - t2
#         logger.warning(
#             "[DRIFT-TIMING] detect=%.2fs relevance=%.2fs llm=%.2fs",
#             t_detect, t_rel, t_llm,
#         )
#         # sent, shown, described, error = self._summarize(eligible) if eligible else ([], {}, {}, None)
#         sent_ids = {b.block_id for b in sent}

#         findings: list[DriftFinding] = []
#         counts = {"quote_anchored": 0, "unverified": 0, "unsummarized": 0, "withheld_injection": 0}
#         for b in blocks:
#             prior_x, current_x = _display_excerpt(b)
#             status, summary, quote, why = "unsummarized", None, "", "ranked below the summary limit"
#             if b.numeric_only:
#                 why = "numeric-only update; figures differ, wording does not"
#             if b.block_id in hostile:
#                 status, why = "withheld_injection", "text failed the injection screen"
#                 prior_x = current_x = "[text withheld: failed injection screen]"
#             elif b.block_id in sent_ids:
#                 item = described.get(b.block_id)
#                 if b.block_id in errors:
#                     why = errors[b.block_id]
#                 elif item is None:
#                     status, why = "unverified", "model returned no entry for this block"
#                 else:
#                     sp, sc = shown[b.block_id]
#                     ok, why = _verify(item, sp, sc, b.category)
#                     if ok:
#                         status, summary, quote = "quote_anchored", item["summary"].strip(), item["quote"].strip()
#                     else:
#                         status = "unverified"
#             counts[status] += 1
#             findings.append(
#                 DriftFinding(
#                     block_id=b.block_id, category=b.category, section=b.item,
#                     section_level=b.section_level, summary_status=status,
#                     summary=summary, evidence_quote=quote, rationale=why,
#                     prior_chunk_ids=b.prior_chunk_ids, current_chunk_ids=b.current_chunk_ids,
#                     prior_excerpt=prior_x, current_excerpt=current_x,
#                     salience=round(b.salience, 3),
#                     numeric_only=b.numeric_only,
#                 )
#             )

#         coverage = {**det.coverage, "summaries_requested": len(sent), **counts}
#         report = {
#             "years_compared": [prior_year, current_year],
#             "findings": [asdict(f) for f in findings],
#             "coverage": coverage,
#         }
#         state["drift_coverage"] = coverage  # type: ignore[typeddict-item]
#         state["drift_findings"] = report["findings"]  # type: ignore[typeddict-item]
#         state["report"] = report  # type: ignore[typeddict-item]

#         degraded, info = [], []
#         if errors:
#             degraded.append(
#                 f"{len(errors)} block(s) lost their summary "
#                 f"(summary call failed after retry): {next(iter(errors.values()))}"
#             )
#         if hostile:
#             degraded.append(f"{len(hostile)} block(s) withheld by the injection screen")
#         if counts["unverified"]:
#             info.append(f"{counts['unverified']} summary(ies) failed the quote check")
#         num_only = sum(1 for b in blocks if b.numeric_only)
#         over_limit = len(eligible) - len(sent)
#         if over_limit > 0:
#             info.append(f"{over_limit} detected block(s) listed as excerpts only (summary limit {self._cfg.max_summaries})")
#         if num_only:
#             info.append(f"{num_only} numeric-only update(s) not summarized")
#         coverage["notes"] = info
#         if sent and counts["quote_anchored"] == 0:
#             first_why = next((f.rationale for f in findings if f.summary_status == "unverified"), "unknown")
#             degraded.append(f"0 of {len(sent)} summaries passed the quote check (first reason: {first_why})")
#         if degraded:
#             state["partial_result"] = True
#             state["partial_result_reason"] = "; ".join(degraded)

#         dump = os.environ.get("FINDOC_DRIFT_DUMP")  # calibration hook, off by default
#         if dump:
#             Path(dump).write_text(
#                 json.dumps({"report": report, "blocks": state["drift_candidates"]}, indent=2),
#                 encoding="utf-8",
#             )

#         log_trace(
#             state, "drift_agent", "drift_agent", state["query"],
#             f"units prior={det.coverage['prior_units']} current={det.coverage['current_units']} "
#             f"blocks={len(blocks)} anchored={counts['quote_anchored']} "
#             f"unverified={counts['unverified']} withheld={counts['withheld_injection']}",
#         )
#         return state


#
#
#
#
#
#
#
"""Drift orchestration. Detection and verification are code. The model only
phrases a title + summary per topic GROUP of detected blocks; every group
summary is quote-checked against the excerpts it was shown."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from findocgpt.agents.drift_alignment import (
    AlignConfig,
    Block,
    DriftInputError,
    content_words,
    detect_drift,
    norm,
    numbers,
)
from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
from findocgpt.security.chunk_sanitizer import detect_injection
from findocgpt.security.provenance_wrapper import (
    SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
    contains_injection_signal,
)

logger = logging.getLogger(__name__)


@dataclass
class DriftFinding:
    """One detected block. Summaries live on the group, not the block."""

    block_id: str
    category: str  # new | removed | changed
    section: str
    section_level: bool
    summary_status: str  # in_group | numeric_only | withheld_injection
    summary: str | None
    evidence_quote: str
    rationale: str
    prior_chunk_ids: list[str]
    current_chunk_ids: list[str]
    prior_excerpt: str
    current_excerpt: str
    salience: float
    numeric_only: bool = False
    group_id: str = ""


@dataclass
class DriftGroup:
    group_id: str
    section: str
    title: str | None
    summary: str | None
    summary_status: (
        str  # quote_anchored | unverified | unsummarized | withheld_injection
    )
    evidence_quote: str
    rationale: str
    category_counts: dict
    block_ids: list[str]
    prior_chunk_ids: list[str]
    current_chunk_ids: list[str]
    cite_prior_chunk_ids: list[str]  # chunks whose block text contains the quote
    cite_current_chunk_ids: list[str]
    salience: float
    blocks: list[dict]


@dataclass(frozen=True)
class DriftConfig:
    sections: tuple[str, ...] = ("1A", "1C")
    match_threshold: float = 0.80
    absorb_threshold: float = 0.88
    pair_overlap: float = 0.25
    absorb_overlap: float = 0.50
    unchanged_ratio: float = 0.93
    rescue_threshold: float = 0.70
    rescue_overlap: float = 0.20
    max_summaries: int = 10  # legacy, unused
    summary_batch_size: int = 5  # legacy, unused
    excerpt_chars: int = 600  # legacy, unused
    prompt_token_budget: int = 5000  # legacy, unused
    group_cosine: float = 0.55
    group_gap: int = 3
    max_group_blocks: int = 8
    max_group_summaries: int = 40
    group_excerpt_chars: int = 1400
    summary_token_budget: int = 3500

    def align_config(self) -> AlignConfig:
        return AlignConfig(
            match_threshold=self.match_threshold,
            absorb_threshold=self.absorb_threshold,
            pair_overlap=self.pair_overlap,
            absorb_overlap=self.absorb_overlap,
            unchanged_ratio=self.unchanged_ratio,
            rescue_threshold=self.rescue_threshold,
            rescue_overlap=self.rescue_overlap,
        )


def _default_config_path() -> Path:
    repo = Path(__file__).resolve().parents[3] / "configs" / "agents.yaml"
    return repo if repo.exists() else Path("configs/agents.yaml")


def load_drift_config(path: Path | None = None) -> DriftConfig:
    path = path or _default_config_path()
    if not path.exists():
        return DriftConfig()
    with path.open(encoding="utf-8") as fh:
        raw = (yaml.safe_load(fh) or {}).get("drift") or {}
    d = DriftConfig()
    return DriftConfig(
        sections=tuple(str(s) for s in raw.get("sections", d.sections)) or d.sections,
        match_threshold=float(raw.get("match_threshold", d.match_threshold)),
        absorb_threshold=float(raw.get("absorb_threshold", d.absorb_threshold)),
        pair_overlap=float(raw.get("pair_overlap", d.pair_overlap)),
        absorb_overlap=float(raw.get("absorb_overlap", d.absorb_overlap)),
        unchanged_ratio=float(raw.get("unchanged_ratio", d.unchanged_ratio)),
        rescue_threshold=float(raw.get("rescue_threshold", d.rescue_threshold)),
        rescue_overlap=float(raw.get("rescue_overlap", d.rescue_overlap)),
        max_summaries=int(raw.get("max_summaries", d.max_summaries)),
        summary_batch_size=int(raw.get("summary_batch_size", d.summary_batch_size)),
        excerpt_chars=int(raw.get("excerpt_chars", d.excerpt_chars)),
        prompt_token_budget=int(raw.get("prompt_token_budget", d.prompt_token_budget)),
        group_cosine=float(raw.get("group_cosine", d.group_cosine)),
        group_gap=int(raw.get("group_gap", d.group_gap)),
        max_group_blocks=int(raw.get("max_group_blocks", d.max_group_blocks)),
        max_group_summaries=int(raw.get("max_group_summaries", d.max_group_summaries)),
        group_excerpt_chars=int(raw.get("group_excerpt_chars", d.group_excerpt_chars)),
        summary_token_budget=int(
            raw.get("summary_token_budget", d.summary_token_budget)
        ),
    )


@register_tool("get_evidence_pack")
def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
    pack = state.get("evidence_pack")
    if pack is None:
        raise RuntimeError(
            "evidence_pack not populated — retrieval stage must run first"
        )
    return pack


_REL_WEIGHT = 6.0  # query-relevance weight in ranking

_GROUP_SYSTEM_PROMPT = (
    "You describe GROUPS of related disclosure differences between two fiscal years of an "
    "SEC 10-K. Each group has an id and several lines. Each line has a category chosen by "
    "code (new = only in the current year, removed = only in the prior year, changed = "
    "reworded in both, moved = wording also exists elsewhere in the other year) and "
    "PRIOR / CURRENT excerpts. Do not re-decide categories and do not look for other "
    "changes.\n\n"
    + SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE
    + "\n\nReturn strict JSON only, no markdown fences: a list with exactly one object per "
    'group: {"id": "<id as given>", "title": "<topic, max 8 words>", '
    '"summary": "<1-2 sentences, max 50 words, what differs in this topic>", '
    '"quote": "<8 to 25 consecutive words copied exactly from ONE sentence of ONE excerpt>"}.\n'
    "Rules: use only facts present in that group's excerpts; write no figure that is not "
    "in the excerpts. Never call a 'moved' line added or removed; say only that its "
    "wording differs. For new or removed lines, say 'not found in the compared text' "
    "instead of asserting that a risk was dropped or added. Describe only what the "
    "excerpts show. Never write vague summaries like 'wording modified'; state "
    "concretely what differs."
)

_TAIL_WORDS = frozenset(
    "a an the of or and to in on by for with that which our their as at is are from".split()
)
_MAX_QUOTE_WORDS = 25


def _hostile(text: str) -> bool:
    return bool(text) and (
        bool(contains_injection_signal(text)) or detect_injection(text) is not None
    )


def _excerpt(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def _parse_batch(raw: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
    value = json.loads(cleaned)
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ValueError("expected a JSON list of objects")
    return value


def _trim_quote(quote: str, max_words: int = _MAX_QUOTE_WORDS) -> str:
    """Shrink an over-long quote to a verbatim PREFIX that ends cleanly:
    first sentence end, else last clause mark in the window, else drop
    trailing function words. A prefix of a verbatim quote stays verbatim."""
    quote = quote.strip()
    m = re.search(r"([.!?][\"')\]]?)\s+[A-Z0-9]", quote)
    if m:
        quote = quote[: m.end(1)]
    words = quote.split()
    if len(words) <= max_words:
        return quote
    cut = " ".join(words[:max_words])
    k = max(cut.rfind(","), cut.rfind(";"), cut.rfind(":"))
    if k > 0 and len(cut[:k].split()) >= 8:
        return cut[:k]
    ws = cut.split()
    while len(ws) > 8 and norm(ws[-1]) in _TAIL_WORDS:
        ws.pop()
    return " ".join(ws)


def _verify(
    item: dict, shown_prior: str, shown_current: str, category: str
) -> tuple[bool, str]:
    summary, quote = item.get("summary"), item.get("quote")
    if not isinstance(summary, str) or not summary.strip():
        return False, "summary missing"
    if len(summary.split()) > 60:
        return False, "summary too long"
    if not isinstance(quote, str):
        return False, "quote missing"
    quote = _trim_quote(quote)
    item["quote"] = quote  # run() reads the trimmed quote
    nq = norm(quote)
    if len(nq.split()) < 5:
        return False, "quote too short"
    if category == "changed":
        diff = content_words(shown_prior) ^ content_words(shown_current)
        if not (content_words(quote) & diff):
            return False, "quote does not touch the changed wording"
    sources = {"removed": [shown_prior], "new": [shown_current]}.get(
        category, [shown_prior, shown_current]
    )
    if not any(nq in norm(s) for s in sources):
        return False, "quote not found verbatim in source excerpt"
    if not numbers(summary) <= numbers(shown_prior + " " + shown_current):
        return False, "summary contains a figure absent from the excerpts"
    return True, "quote found verbatim in source excerpt"


def _verify_group(
    item: dict, parts_prior: list[str], parts_current: list[str]
) -> tuple[bool, str]:
    title = item.get("title")
    if not isinstance(title, str) or not title.strip():
        return False, "title missing"
    if len(title.split()) > 14:
        return False, "title too long"
    sp, sc = " ".join(parts_prior), " ".join(parts_current)
    ok, why = _verify(item, sp, sc, "changed")
    if not ok:
        return ok, why
    nq = norm(item["quote"])
    if not any(nq in norm(x) for x in parts_prior + parts_current):
        return False, "quote spans two different blocks"
    if not numbers(title) <= numbers(sp + " " + sc):
        return False, "title contains a figure absent from the excerpts"
    return True, why


def _display_excerpt(b: Block, limit: int = 300) -> tuple[str, str]:
    prior = _excerpt(b.prior_text, limit) if b.prior_units else ""
    current = _excerpt(b.current_text, limit) if b.current_units else ""
    return prior, current


def _anchor(b: Block) -> int:
    us = b.current_units or b.prior_units
    return us[0].position if us else 0


def _group_salience(members: list[Block]) -> float:
    return max(b.salience for b in members) + 0.5 * math.log1p(len(members))


def _group_blocks(
    blocks: list[Block], vec_of: dict[int, np.ndarray], cfg: DriftConfig
) -> list[list[Block]]:
    """Greedy topic grouping, same item only. A block joins the best existing
    group when cosine(block, group centroid) + 0.10 if document-adjacent
    >= group_cosine. Whole-section blocks stay alone. Deterministic."""
    by_item: dict[str, list[Block]] = {}
    for b in blocks:
        by_item.setdefault(b.item, []).append(b)
    out: list[list[Block]] = []
    for item in sorted(by_item):
        gs: list[dict] = []
        for b in sorted(by_item[item], key=_anchor):
            v, a = vec_of[id(b)], _anchor(b)
            if b.section_level:
                gs.append({"members": [b], "sum": v.copy(), "last": a, "open": False})
                continue
            best, best_score = None, -1.0
            for g in gs:
                if not g["open"] or len(g["members"]) >= cfg.max_group_blocks:
                    continue
                c = g["sum"] / max(float(np.linalg.norm(g["sum"])), 1e-9)
                score = float(v @ c) + (
                    0.10 if abs(a - g["last"]) <= cfg.group_gap else 0.0
                )
                if score > best_score:
                    best, best_score = g, score
            if best is not None and best_score >= cfg.group_cosine:
                best["members"].append(b)
                best["sum"] = best["sum"] + v
                best["last"] = a
            else:
                gs.append({"members": [b], "sum": v.copy(), "last": a, "open": True})
        out.extend(g["members"] for g in gs)
    return out


_MOVED_OVERLAP = 0.80  # share of a block's content words found in the other year's item


def _item_vocab(blocks_text: dict[str, str], item: str) -> set[str]:
    return content_words(blocks_text.get(item, ""))


def _mark_moved(
    blocks: list[Block], prior_by_item: dict[str, str], current_by_item: dict[str, str]
) -> int:
    """removed/new blocks whose wording still exists elsewhere in the other
    year's same item are reclassified 'moved' (reworded or relocated)."""
    n = 0
    for b in blocks:
        if b.category == "removed" and not b.section_level:
            words = content_words(b.prior_text)
            other = content_words(current_by_item.get(b.item, ""))
        elif b.category == "new" and not b.section_level:
            words = content_words(b.current_text)
            other = content_words(prior_by_item.get(b.item, ""))
        else:
            continue
        if words and len(words & other) / len(words) >= _MOVED_OVERLAP:
            b.category = "moved"
            n += 1
    return n


class DriftAgent:
    def __init__(
        self,
        call_llm: Callable[[str, str], str],
        embedder,
        config: DriftConfig | None = None,
    ):
        self._call_llm = call_llm
        self._embedder = embedder
        self._cfg = config or DriftConfig()
        self._tools = get_tools_for_agent("drift_agent")  # fail loud if config drifts

    @staticmethod
    def _partial(state: FinDocState, reason: str) -> FinDocState:
        state["partial_result"] = True
        state["partial_result_reason"] = reason
        log_trace(
            state, "drift_agent", "drift_agent", state["query"], f"SKIPPED: {reason}"
        )
        return state

    def _group_prompt(
        self, gid: str, members: list[Block]
    ) -> tuple[str, list[str], list[str]]:
        per = max(120, self._cfg.group_excerpt_chars // max(1, len(members)) // 2)
        lines, priors, currents = [], [], []
        for b in members:
            sp = _excerpt(b.prior_text, per)
            sc = _excerpt(b.current_text, per)
            if sp:
                priors.append(sp)
            if sc:
                currents.append(sc)
            tag = " (entire section)" if b.section_level else ""
            lines.append(
                f"- {b.category}{tag} | PRIOR: {sp or '(none)'} | CURRENT: {sc or '(none)'}"
            )
        head = f"[{gid}] section={members[0].item} lines={len(members)}"
        return head + "\n" + "\n".join(lines), priors, currents

    def _summarize_groups(self, groups: list[tuple[str, list[Block]]]):
        """Token-budgeted batches, sequential (provider TPM bounds this anyway).
        A failed batch loses only its own groups.
        Returns (sent_ids, shown, described, errors) keyed by group id."""
        todo = groups[: self._cfg.max_group_summaries]
        shown: dict[str, tuple[list[str], list[str]]] = {}
        prompts: list[tuple[str, str]] = []
        for gid, members in todo:
            text, pri, cur = self._group_prompt(gid, members)
            shown[gid] = (pri, cur)
            prompts.append((gid, text))

        batches: list[list[tuple[str, str]]] = []
        cur_b: list[tuple[str, str]] = []
        used = 0
        for gid, text in prompts:
            cost = len(text) // 4 + 1
            if cur_b and (
                used + cost > self._cfg.summary_token_budget or len(cur_b) >= 6
            ):
                batches.append(cur_b)
                cur_b, used = [], 0
            cur_b.append((gid, text))
            used += cost
        if cur_b:
            batches.append(cur_b)

        described: dict[str, dict] = {}
        errors: dict[str, str] = {}

        def run_batch(batch: list[tuple[str, str]]) -> None:
            ids = {gid for gid, _ in batch}
            prompt = "\n\n".join(t for _, t in batch)
            try:
                items = _parse_batch(self._call_llm(_GROUP_SYSTEM_PROMPT, prompt))
            except Exception as exc:
                logger.warning("drift summary batch of %d failed: %s", len(batch), exc)
                if len(batch) > 1:  # same request would fail again; split it
                    mid = len(batch) // 2
                    run_batch(batch[:mid])
                    run_batch(batch[mid:])
                else:
                    errors[batch[0][0]] = f"summary call failed: {exc}"
                return
            for item in items:
                iid = item.get("id")
                if isinstance(iid, str) and iid in ids and iid not in described:
                    described[iid] = item
            missing = ids - set(described)
            if missing:
                logger.warning(
                    "[DRIFT-SUM] sent=%s missing=%s", sorted(ids), sorted(missing)
                )

        for batch in batches:
            run_batch(batch)
        return [gid for gid, _ in todo], shown, described, errors

    def run(self, state: FinDocState) -> FinDocState:
        years = sorted(state.get("resolved_years", []))
        if len(years) < 2:
            return self._partial(
                state, "drift agent needs 2 resolved fiscal years, got fewer"
            )
        prior_year, current_year = years[-2:]
        chunks = get_evidence_pack(state).get("chunks", [])
        prior_chunks = [c for c in chunks if c.get("fiscal_year") == prior_year]
        current_chunks = [c for c in chunks if c.get("fiscal_year") == current_year]
        if not prior_chunks or not current_chunks:
            return self._partial(
                state,
                f"missing evidence for one side of the comparison "
                f"(current={len(current_chunks)} prior={len(prior_chunks)})",
            )

        t0 = time.perf_counter()
        try:
            det = detect_drift(
                prior_chunks,
                current_chunks,
                self._embedder.embed_documents,
                self._cfg.align_config(),
            )
        except DriftInputError as exc:
            return self._partial(state, str(exc))
        except Exception as exc:
            logger.exception("drift alignment failed")
            return self._partial(state, f"alignment failed: {exc}")

        t_detect = time.perf_counter() - t0
        t1 = time.perf_counter()
        blocks = det.blocks
        prior_by_item: dict[str, str] = {}
        current_by_item: dict[str, str] = {}
        for c in prior_chunks:
            k = str(c.get("item_key") or c.get("section") or "")
            prior_by_item[k] = prior_by_item.get(k, "") + " " + str(c.get("text", ""))
        for c in current_chunks:
            k = str(c.get("item_key") or c.get("section") or "")
            current_by_item[k] = (
                current_by_item.get(k, "") + " " + str(c.get("text", ""))
            )
        moved_n = _mark_moved(blocks, prior_by_item, current_by_item)
        vec_of: dict[int, np.ndarray] = {}
        if blocks:
            vecs = np.asarray(
                self._embedder.embed_documents(
                    [state["query"]]
                    + [(b.prior_text + " " + b.current_text)[:600] for b in blocks]
                ),
                dtype=np.float32,
            )
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
            rel = vecs[1:] @ vecs[0]
            span = float(rel.max() - rel.min()) or 1.0
            for b, r, v in zip(blocks, rel, vecs[1:]):
                b.salience += _REL_WEIGHT * float((r - rel.min()) / span)
                vec_of[id(b)] = v
            blocks.sort(key=lambda b: (b.numeric_only, -b.salience))
        for n, b in enumerate(blocks):
            b.block_id = f"b{n}"
        ids = [b.block_id for b in blocks]
        if any(not i for i in ids) or len(set(ids)) != len(ids):
            return self._partial(
                state,
                f"block id assignment broken: {len(set(ids))} unique of {len(ids)}",
            )
        state["drift_candidates"] = [b.as_dict() for b in blocks]  # type: ignore[typeddict-item]

        hostile = {
            b.block_id
            for b in blocks
            if _hostile(b.prior_text) or _hostile(b.current_text)
        }
        text_blocks = [b for b in blocks if not b.numeric_only]
        clean = [b for b in text_blocks if b.block_id not in hostile]
        raw_groups = _group_blocks(clean, vec_of, self._cfg)
        raw_groups.sort(key=_group_salience, reverse=True)
        named = [(f"g{n}", g) for n, g in enumerate(raw_groups)]
        t_rel = time.perf_counter() - t1
        logger.warning(
            "[DRIFT-GROUPS] blocks=%d groups=%d sizes=%s",
            len(clean),
            len(named),
            [len(g) for _, g in named],
        )

        t2 = time.perf_counter()
        sent_ids, shown, described, errors = (
            self._summarize_groups(named) if named else ([], {}, {}, {})
        )
        t_llm = time.perf_counter() - t2
        logger.warning(
            "[DRIFT-TIMING] detect=%.2fs relevance=%.2fs llm=%.2fs",
            t_detect,
            t_rel,
            t_llm,
        )
        sent_set = set(sent_ids)

        def _finding(b: Block, gid: str, withheld: bool) -> DriftFinding:
            prior_x, current_x = _display_excerpt(b)
            status, why = "in_group", ""
            if withheld:
                prior_x = current_x = "[text withheld: failed injection screen]"
                status, why = "withheld_injection", "text failed the injection screen"
            elif b.numeric_only:
                status, why = (
                    "numeric_only",
                    "numeric-only update; figures differ, wording does not",
                )
            return DriftFinding(
                block_id=b.block_id,
                category=b.category,
                section=b.item,
                section_level=b.section_level,
                summary_status=status,
                summary=None,
                evidence_quote="",
                rationale=why,
                prior_chunk_ids=b.prior_chunk_ids,
                current_chunk_ids=b.current_chunk_ids,
                prior_excerpt=prior_x,
                current_excerpt=current_x,
                salience=round(b.salience, 3),
                numeric_only=b.numeric_only,
                group_id=gid,
            )

        counts = {
            "quote_anchored": 0,
            "unverified": 0,
            "unsummarized": 0,
            "withheld_injection": 0,
        }
        group_objs: list[DriftGroup] = []
        for gid, members in named:
            status, title, summary, quote = "unsummarized", None, None, ""
            why = "ranked below the summary limit"
            if gid in sent_set:
                item = described.get(gid)
                if gid in errors:
                    why = errors[gid]
                elif item is None:
                    status, why = "unverified", "model returned no entry for this group"
                else:
                    pri, cur = shown[gid]
                    ok, why = _verify_group(item, pri, cur)
                    if ok:
                        status = "quote_anchored"
                        title = item["title"].strip()
                        summary = item["summary"].strip()
                        quote = item["quote"].strip()
                    else:
                        status = "unverified"
            counts[status] += 1

            cite_p: list[str] = []
            cite_c: list[str] = []
            if status == "quote_anchored":
                nq = norm(quote)
                for b in members:
                    if nq in norm(b.prior_text):
                        cite_p += b.prior_chunk_ids[:1]
                    if nq in norm(b.current_text):
                        cite_c += b.current_chunk_ids[:1]

            cat_counts: dict[str, int] = {}
            for b in members:
                cat_counts[b.category] = cat_counts.get(b.category, 0) + 1
            group_objs.append(
                DriftGroup(
                    group_id=gid,
                    section=members[0].item,
                    title=title,
                    summary=summary,
                    summary_status=status,
                    evidence_quote=quote,
                    rationale=why,
                    category_counts=cat_counts,
                    block_ids=[b.block_id for b in members],
                    prior_chunk_ids=list(
                        dict.fromkeys(c for b in members for c in b.prior_chunk_ids)
                    ),
                    current_chunk_ids=list(
                        dict.fromkeys(c for b in members for c in b.current_chunk_ids)
                    ),
                    cite_prior_chunk_ids=list(dict.fromkeys(cite_p)),
                    cite_current_chunk_ids=list(dict.fromkeys(cite_c)),
                    salience=round(_group_salience(members), 3),
                    blocks=[asdict(_finding(b, gid, False)) for b in members],
                )
            )

        withheld_blocks = [b for b in text_blocks if b.block_id in hostile]
        for k, b in enumerate(withheld_blocks):
            gid = f"g{len(named) + k}"
            counts["withheld_injection"] += 1
            group_objs.append(
                DriftGroup(
                    group_id=gid,
                    section=b.item,
                    title=None,
                    summary=None,
                    summary_status="withheld_injection",
                    evidence_quote="",
                    rationale="text failed the injection screen",
                    category_counts={b.category: 1},
                    block_ids=[b.block_id],
                    prior_chunk_ids=[],
                    current_chunk_ids=[],
                    cite_prior_chunk_ids=[],
                    cite_current_chunk_ids=[],
                    salience=round(b.salience, 3),
                    blocks=[asdict(_finding(b, gid, True))],
                )
            )

        numeric_findings = [
            asdict(_finding(b, "", b.block_id in hostile))
            for b in blocks
            if b.numeric_only
        ]
        flat = [bf for g in group_objs for bf in g.blocks] + numeric_findings

        coverage = {
            **det.coverage,
            "groups": len(group_objs),
            "summaries_requested": len(sent_ids),
            "numeric_only_updates": len(numeric_findings),
            **counts,
            "moved_blocks": moved_n,
        }
        report = {
            "years_compared": [prior_year, current_year],
            "groups": [asdict(g) for g in group_objs],
            "numeric_only": numeric_findings,
            "findings": flat,
            "coverage": coverage,
        }
        state["drift_coverage"] = coverage  # type: ignore[typeddict-item]
        state["drift_findings"] = flat  # type: ignore[typeddict-item]
        state["report"] = report  # type: ignore[typeddict-item]

        degraded, info = [], []
        if errors:
            degraded.append(
                f"{len(errors)} group(s) lost their summary "
                f"(summary call failed after retry): {next(iter(errors.values()))}"
            )
        if hostile:
            degraded.append(f"{len(hostile)} block(s) withheld by the injection screen")
        anchored = counts["quote_anchored"]
        if sent_ids and anchored == 0:
            first_why = next(
                (
                    g.rationale
                    for g in group_objs
                    if g.group_id in sent_set and g.summary_status != "quote_anchored"
                ),
                "unknown",
            )
            degraded.append(
                f"0 of {len(sent_ids)} group summaries passed the quote check (first reason: {first_why})"
            )
        elif sent_ids and anchored / len(sent_ids) < 0.5:
            degraded.append(
                f"only {anchored} of {len(sent_ids)} group summaries passed the quote check"
            )
        if counts["unverified"]:
            info.append(
                f"{counts['unverified']} group summary(ies) failed the quote check"
            )
        over = len(named) - len(sent_ids)
        if over > 0:
            info.append(
                f"{over} group(s) listed without a summary (limit {self._cfg.max_group_summaries})"
            )
        if numeric_findings:
            info.append(
                f"{len(numeric_findings)} numeric-only update(s) not summarized"
            )
        coverage["notes"] = info
        if degraded:
            state["partial_result"] = True
            state["partial_result_reason"] = "; ".join(degraded)

        log_trace(
            state,
            "drift_agent",
            "drift_agent",
            state["query"],
            f"units prior={det.coverage['prior_units']} current={det.coverage['current_units']} "
            f"blocks={len(blocks)} groups={len(group_objs)} anchored={anchored} "
            f"unverified={counts['unverified']} withheld={counts['withheld_injection']}",
        )
        return state
    
    
    