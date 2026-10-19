"""Drift Agent — headline feature, DESIGN.md §8.3.

call_llm signature is (system_prompt, user_prompt) -> str throughout this
file, matching citation_checker.LLMJudgeEntailmentChecker's real signature —
one callable serves both the drift-extraction call and (by default) the
entailment-check call.

Tool-bound only to: get_evidence_pack, get_prior_year_filing (§10.1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable
import tiktoken
import re

from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
from findocgpt.verification.citation_checker import (
    CitationCheckerError,
    CitationCheckResult,
    EntailmentChecker,
    EntailmentLabel,
    LLMJudgeEntailmentChecker,
    ProseClaim,
    check_citations_batch,
    citation_accuracy,
    content_overlap_gate,
    _content_words,
)
from findocgpt.security.provenance_wrapper import (
    SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
    contains_injection_signal,
    wrap_chunks,
)
from findocgpt.agents.synthesis import _budget_chunks
import logging

logger = logging.getLogger(__name__)


@dataclass
class DriftFinding:
    category: str
    section: str
    claim: str
    cited_chunk_id: str
    citation_label: str = "unchecked"
    citation_passed: bool = False


@register_tool("get_evidence_pack")
def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
    pack = state.get("evidence_pack")
    if pack is None:
        raise RuntimeError(
            "evidence_pack not populated — retrieval stage must run first"
        )
    return pack


@register_tool("get_prior_year_filing")
def get_prior_year_filing(
    state: FinDocState, current_year: int
) -> dict[str, Any] | None:
    pack = get_evidence_pack(state)
    years = sorted(state.get("resolved_years", []))
    prior_years = [y for y in years if y < current_year]
    if not prior_years:
        return None
    prior_year = prior_years[-1]
    chunks = [c for c in pack.get("chunks", []) if c.get("fiscal_year") == prior_year]
    return {"fiscal_year": prior_year, "chunks": chunks}


_DRIFT_SYSTEM_PROMPT = f"""You compare two fiscal years of the same company's 10-K risk \
disclosures. Identify language that is NEW, REMOVED, or MATERIALLY CHANGED between the \
two years, restricted to Item 1A (risk factors), Item 1C (cybersecurity), and \
going-concern/legal language.

{SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE}

Return strict JSON only, no markdown fences: a list of objects with fields:
- category: "new"|"removed"|"changed"
- section: "1A"|"1C"|"going_concern"
- claim: one sentence, checkable against the cited chunk(s) alone. Use ONLY
  topics and wording present in the cited chunk. Never add topics, examples or
  figures from any other chunk or from memory.
- cited_chunk_id: the PRIMARY chunk this claim is about (current-year chunk_id for
  "new"/"changed", prior-year chunk_id for "removed") -- must be a real chunk_id
  from the input, never invented
- compared_chunk_id: the OTHER year's chunk_id. REQUIRED for "changed": it must
  differ from cited_chunk_id and be the prior-year chunk holding the old wording.
  For "new" and "removed", give the closest other-year chunk if one exists,
  otherwise omit.
"""

_DRIFT_USER_TEMPLATE = "CURRENT_YEAR_CHUNKS:\n{current}\n\nPRIOR_YEAR_CHUNKS:\n{prior}"

_ENCODING = tiktoken.get_encoding("cl100k_base")  # close enough for gpt-oss estimate


def _estimate_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))

def _section_from_chunk_id(chunk_id: str, fallback: str) -> str:
    if fallback == "going_concern":
        return fallback
    parts = chunk_id.split(":")
    return parts[1] if len(parts) > 1 and parts[1] in ("1A", "1C") else fallback

class DriftAgent:
    def __init__(
        self,
        call_llm: Callable[[str, str], str],
        entailment_checker: EntailmentChecker | None = None,
        retrieve_other_year: Callable[[Any, int, str, int], list[str]] | None = None,
    ):
        self._call_llm = call_llm
        self._retrieve_other_year = retrieve_other_year
        self._entailment = entailment_checker or LLMJudgeEntailmentChecker(
            call_llm=call_llm
        )
        self._tools = get_tools_for_agent(
            "drift_agent"
        )  # fail loud at construction if config drifts

    def run(self, state: FinDocState) -> FinDocState:
        pack = get_evidence_pack(state)
        chunks = pack.get("chunks", [])
        years = sorted(state.get("resolved_years", []))

        if len(years) < 2:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "drift agent needs 2 resolved fiscal years, got fewer"
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                state["query"],
                "SKIPPED: insufficient years",
            )
            return state

        current_year, prior_year = years[-1], years[-2]
        current_chunks = [c for c in chunks if c.get("fiscal_year") == current_year]
        prior_data = get_prior_year_filing(state, current_year)
        prior_chunks = prior_data["chunks"] if prior_data else []
        # print(
        #     f"[DEBUG] current_year={current_year} chunks={len(current_chunks)} | prior_year={prior_year} chunks={len(prior_chunks)}"
        # )

        if not current_chunks or not prior_chunks:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"missing evidence for one side of the comparison "
                f"(current={len(current_chunks)} prior={len(prior_chunks)})"
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                state["query"],
                "SKIPPED: missing evidence",
            )
            return state

        # --- Security quarantine (fix for PROGRESS.md §4.6, 12% attack
        # success rate on direct_override / role_play_jailbreak). Strip
        # flagged chunks BEFORE they enter the drift-extraction prompt --
        # fail-closed, matches the pattern already used for invented
        # chunk_ids and empty LLM responses elsewhere in this file.
        quarantined: list[tuple[str, str]] = []
        for c in current_chunks + prior_chunks:
            signal = contains_injection_signal(c["text"])
            if signal:
                quarantined.append((c["chunk_id"], signal))

        if quarantined:
            quarantined_ids = {q[0] for q in quarantined}
            current_chunks = [
                c for c in current_chunks if c["chunk_id"] not in quarantined_ids
            ]
            prior_chunks = [
                c for c in prior_chunks if c["chunk_id"] not in quarantined_ids
            ]
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                "chunk_quarantine",
                f"SECURITY: quarantined {len(quarantined)} chunk(s) with "
                f"injection signal: {quarantined}",
            )

        if not current_chunks or not prior_chunks:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"missing evidence after security quarantine "
                f"(current={len(current_chunks)} prior={len(prior_chunks)})"
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                "chunk_quarantine",
                "SKIPPED: quarantine emptied evidence",
            )
            return state

        current_chunks_budgeted = _budget_chunks(
            current_chunks, max_chunks=8, max_chars_per_chunk=1500
        )
        prior_chunks_budgeted = _budget_chunks(
            prior_chunks, max_chunks=8, max_chars_per_chunk=1500
        )

        user_prompt = _DRIFT_USER_TEMPLATE.format(
            current=wrap_chunks(current_chunks_budgeted),
            prior=wrap_chunks(prior_chunks_budgeted),
        )
        # print(
        #     f"[DEBUG] after budget: current={len(current_chunks_budgeted)} prior={len(prior_chunks_budgeted)}"
        # )
        # print(f"[DEBUG] current chunk_ids: {[c['chunk_id'] for c in current_chunks]}")
        # print(f"[DEBUG] prior chunk_ids: {[c['chunk_id'] for c in prior_chunks]}")

        est_tokens = _estimate_tokens(_DRIFT_SYSTEM_PROMPT) + _estimate_tokens(
            user_prompt
        )
        est_tokens_with_output = (
            est_tokens + 2048
        )  # must match groq_client's max_tokens
        if est_tokens_with_output > 7800:  # tight headroom under the 8000 hard cap
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"evidence pack too large for provider TPM limit "
                f"(~{est_tokens_with_output} tokens incl. output budget, cap 8000) -- "
                f"reduce max_chunks_per_year in run_eval.py"
            )
            # NOTE: a stray log_trace here used to reference `passing`,
            # `flagged`, `findings` -- none exist yet on this early-return
            # path, so any over-budget request raised UnboundLocalError and
            # surfaced from the API as a 500 instead of a clean partial_result.
            # log_trace(
            #     state,
            #     "drift_agent",
            #     "drift_agent",
            #     user_prompt[:200],
            #     f"{len(passing)} passed / {len(flagged)} flagged of {len(findings)} findings",
            # )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                "evidence_sizing",
                f"current_chunks={len(current_chunks)} prior_chunks={len(prior_chunks)} "
                f"budgeted_current={len(current_chunks_budgeted)} budgeted_prior={len(prior_chunks_budgeted)}",
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                "token_budget",
                f"OVER: {est_tokens_with_output}",
            )
            return state

        raw = self._call_llm(_DRIFT_SYSTEM_PROMPT, user_prompt)

        state["_debug_raw_llm_output"] = raw
        # print(f"[DEBUG] raw LLM output:\n{raw}\n[END DEBUG]")

        # Fail clearly if the provider returned no usable content.
        if not raw or not raw.strip():
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "drift agent LLM returned an empty response"
            )

            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                user_prompt[:200],
                "EMPTY LLM RESPONSE",
            )

            return state

        try:
            cleaned = re.sub(
                r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE
            ).strip()
            raw_findings = json.loads(cleaned)
            if not isinstance(raw_findings, list) or not all(
                isinstance(i, dict) for i in raw_findings
            ):
                raise json.JSONDecodeError("expected list of objects", cleaned, 0)
        except json.JSONDecodeError as exc:
            print("\n=== DRIFT AGENT RAW LLM OUTPUT ===")
            print(raw)
            print("=== END RAW LLM OUTPUT ===")
            print(f"JSON error: {exc}")

            state["partial_result"] = True
            state["partial_result_reason"] = (
                "drift agent LLM output failed JSON schema validation"
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                user_prompt[:200],
                f"BAD JSON: {raw[:200]}",
            )
            return state

        chunk_text_by_id = {
            c["chunk_id"]: c["text"] for c in current_chunks + prior_chunks
        }
        year_by_id = {
            c["chunk_id"]: c.get("fiscal_year") for c in current_chunks + prior_chunks
        }

        claims: list[ProseClaim] = []
        comparison_claims: list = []
        raw_by_claim_id: dict[str, dict] = {}

        for i, item in enumerate(raw_findings):
            claim_id = f"finding-{i}"
            raw_by_claim_id[claim_id] = item
            category = item.get("category", "changed")

            # Comparison-check path (two-premise: prior vs current) only
            # applies when the LLM actually supplied compared_chunk_id.
            # Everything else -- "changed" claims, and "new"/"removed"
            # claims that DIDN'T get a compared_chunk_id from the LLM --
            # falls back to standard single-chunk entailment against
            # cited_chunk_id. This is strictly better than force-failing
            # underspecified new/removed claims as NEUTRAL: the standard
            # path still fails closed on an invented chunk_id (via
            # check_citations_batch), and still correctly passes claims
            # that are genuinely grounded in their cited chunk -- it just
            # doesn't get the extra rigor of checking absence-from-the-
            # other-year. Comparison checking is an enhancement when the
            # LLM gives us enough to do it, not a requirement that everything
            # else must be judged against.
            # Every drift finding is a cross-year claim, so every one goes
            # through the comparison path. No single-chunk fallback.
            comparison_claims.append(
                (
                    claim_id,
                    item.get("cited_chunk_id", ""),
                    item.get("compared_chunk_id", ""),
                    item.get("claim", ""),
                )
            )

        try:
            check_results = check_citations_batch(
                claims, get_chunk_text=chunk_text_by_id.get, checker=self._entailment
            )

            current_full_budgeted = _budget_chunks(
                current_chunks, max_chunks=3, max_chars_per_chunk=2000
            )
            prior_full_budgeted = _budget_chunks(
                prior_chunks, max_chunks=3, max_chars_per_chunk=2000
            )

            current_year_full_text = "\n\n".join(
                c["text"] for c in current_full_budgeted
            )
            prior_year_full_text = "\n\n".join(c["text"] for c in prior_full_budgeted)

            comparison_prompt_tokens = _estimate_tokens(
                current_year_full_text
            ) + _estimate_tokens(prior_year_full_text)
            if comparison_prompt_tokens > 7000:
                logger.warning(
                    f"[drift_agent] comparison check text still large: {comparison_prompt_tokens} tokens"
                )

            # for claim_id, cited_id, compared_id, claim_text in comparison_claims:
            #     item = raw_by_claim_id[claim_id]
            #     category = item.get("category")

            #     if category == "removed":
            #         prior_text = chunk_text_by_id.get(cited_id)
            #         current_text = current_year_full_text  # ALL current chunks, not one
            #     else:  # "new"
            #         prior_text = prior_year_full_text  # ALL prior chunks, not one
            #         current_text = chunk_text_by_id.get(cited_id)

            #     if prior_text is None or current_text is None:
            #         check_results.append(
            #             CitationCheckResult(
            #                 claim_id=claim_id,
            #                 cited_chunk_id=cited_id,
            #                 label=EntailmentLabel.CONTRADICT,
            #                 passed=False,
            #                 confidence=1.0,
            #                 rationale="prior or compared chunk not found in storage",
            #             )
            #         )
            #         continue

            #     result = self._entailment.check_comparison(
            #         prior_premise=prior_text,
            #         current_premise=current_text,
            #         hypothesis=claim_text,
            #     )
            #     check_results.append(
            #         CitationCheckResult(
            #             claim_id=claim_id,
            #             cited_chunk_id=cited_id,
            #             label=result.label,
            #             passed=result.label == EntailmentLabel.ENTAIL,
            #             confidence=result.confidence,
            #             rationale=result.rationale,
            #             evidence_quote=result.evidence_quote,
            #         )
            #     )
            
            def _other_year_text(claim_text, year, fallback):
                if self._retrieve_other_year is None:
                    return fallback
                got = self._retrieve_other_year(
                    state["resolved_cik"], year, claim_text, 5
                )
                got = [g[:1200] for g in got[:3]]
                return "\n\n".join(dict.fromkeys(got + [fallback]))
            
            def _run_comparison(args):
                claim_id, cited_id, compared_id, claim_text = args
                category = raw_by_claim_id[claim_id].get("category")

                def fail(why: str) -> CitationCheckResult:
                    return CitationCheckResult(
                        claim_id=claim_id,
                        cited_chunk_id=cited_id,
                        label=EntailmentLabel.NEUTRAL,
                        passed=False,
                        confidence=1.0,
                        rationale=why,
                    )

                cited_text = chunk_text_by_id.get(cited_id)
                if cited_text is None:
                    return fail("cited chunk not found in storage")

                cited_year = year_by_id.get(cited_id)

                if category == "new":
                    if cited_year != current_year:
                        return fail("new must cite a current-year chunk")
                    prior_text = _other_year_text(claim_text, prior_year, prior_year_full_text)
                    current_text = cited_text
                elif category == "removed":
                    if cited_year != prior_year:
                        return fail("removed must cite a prior-year chunk")
                    prior_text = cited_text
                    current_text = _other_year_text(claim_text, current_year, current_year_full_text)
                elif category == "changed":
                    if not compared_id or compared_id == cited_id:
                        return fail("changed needs two different chunks")
                    compared_text = chunk_text_by_id.get(compared_id)
                    if compared_text is None:
                        return fail("compared chunk not found in storage")
                    if (
                        cited_year != current_year
                        or year_by_id.get(compared_id) != prior_year
                    ):
                        return fail(
                            "changed needs one prior-year and one current-year chunk"
                        )
                    prior_text = compared_text
                    current_text = cited_text
                else:
                    return fail(f"unknown category {category!r}")
                
                
                if category in ("new", "removed"):
                    other_side = current_text if category == "removed" else prior_text
                    h_words = _content_words(claim_text)
                    if h_words:
                        best = max(
                            (
                                len(h_words & _content_words(p)) / len(h_words)
                                for p in other_side.split("\n\n")
                                if p.strip()
                            ),
                            default=0.0,
                        )
                        if best >= 0.6:
                            return CitationCheckResult(
                                claim_id=claim_id,
                                cited_chunk_id=cited_id,
                                label=EntailmentLabel.CONTRADICT,
                                passed=False,
                                confidence=0.6,
                                rationale=f"other year already covers claim (word coverage {best:.2f})",
                            )

                gate_ok, _ = content_overlap_gate(cited_text, claim_text)
                if not gate_ok:
                    return fail("claim shares no topical words with its cited chunk")
                
                h_words = _content_words(claim_text)
                cov = len(h_words & _content_words(cited_text)) / max(len(h_words), 1)
                if cov < 0.35:
                    return fail(f"cited chunk covers only {cov:.0%} of claim vocabulary")
                
                result = self._entailment.check_comparison(
                    prior_premise=prior_text,
                    current_premise=current_text,
                    hypothesis=f"[{category.upper()}] {claim_text}",
                )
                return CitationCheckResult(
                    claim_id=claim_id,
                    cited_chunk_id=cited_id,
                    label=result.label,
                    passed=result.label == EntailmentLabel.ENTAIL,
                    confidence=result.confidence,
                    rationale=result.rationale,
                    evidence_quote=result.evidence_quote,
                )

            if comparison_claims:
                from concurrent.futures import ThreadPoolExecutor

                # with ThreadPoolExecutor(
                #     max_workers=min(len(comparison_claims), 4)
                # ) as pool:
                with ThreadPoolExecutor(
                    max_workers=1
                ) as pool:
                    comparison_results = list(
                        pool.map(_run_comparison, comparison_claims)
                    )
                check_results.extend(comparison_results)

        except CitationCheckerError as exc:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"citation checker judge failed to parse: {exc}"
            )
            log_trace(
                state,
                "drift_agent",
                "drift_agent",
                "citation_checker",
                f"FAILED: {exc}",
            )
            return state

        findings = []
        for result in check_results:
            raw_item = raw_by_claim_id[result.claim_id]
            findings.append(
                DriftFinding(
                    category=raw_item.get("category", "changed"),
                    section=_section_from_chunk_id(
                        result.cited_chunk_id, raw_item.get("section", "1A")
                    ),
                    claim=raw_item.get("claim", ""),
                    cited_chunk_id=result.cited_chunk_id,
                    citation_label=result.label.value,
                    citation_passed=result.passed,
                )
            )

        passing = [f for f in findings if f.citation_passed]
        flagged = [f for f in findings if not f.citation_passed]

        if flagged:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"{len(flagged)} of {len(findings)} drift findings failed "
                f"cross-year verification and were withheld"
            )   
        

        state["drift_findings"] = [f.__dict__ for f in findings]
        state["report"] = {
            "company_cik": state.get("resolved_cik"),
            "years_compared": [prior_year, current_year],
            "findings_passed": [f.__dict__ for f in passing],
            "findings_flagged": [f.__dict__ for f in flagged],
            "citation_accuracy": citation_accuracy(check_results),
        }

        log_trace(
            state,
            "drift_agent",
            "drift_agent",
            user_prompt[:200],
            f"{len(passing)} passed / {len(flagged)} flagged of {len(findings)} findings",
        )
        return state
