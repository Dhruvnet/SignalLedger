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
)
from findocgpt.security.provenance_wrapper import (
    SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
    wrap_chunks,
)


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
- claim: one sentence, checkable against the cited chunk(s) alone
- cited_chunk_id: the PRIMARY chunk this claim is about (current-year chunk_id for
  "new"/"changed", prior-year chunk_id for "removed") -- must be a real chunk_id
  from the input, never invented
- compared_chunk_id: for "new" and "removed" ONLY, the OTHER year's chunk_id that
  the comparison is being made against (omit for "changed")
"""

_DRIFT_USER_TEMPLATE = "CURRENT_YEAR_CHUNKS:\n{current}\n\nPRIOR_YEAR_CHUNKS:\n{prior}"

_ENCODING = tiktoken.get_encoding("cl100k_base")  # close enough for gpt-oss estimate


def _estimate_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


class DriftAgent:
    def __init__(
        self,
        call_llm: Callable[[str, str], str],
        entailment_checker: EntailmentChecker | None = None,
    ):
        self._call_llm = call_llm
        self._entailment = entailment_checker or LLMJudgeEntailmentChecker(
            call_llm=call_llm
        )
        self._tools = get_tools_for_agent(
            "drift_agent"
        )  # fail loud at construction if config drifts

    # def _wrap_chunks(self, chunks: list[dict[str, Any]]) -> str:
    #     blocks = []
    #     for c in chunks:
    #         blocks.append(
    #             f'<retrieved_data source="10-K" untrusted="true" chunk_id="{c["chunk_id"]}">\n'
    #             f'{c["text"]}\n</retrieved_data>'
    #         )
    #     return "\n".join(blocks)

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

        user_prompt = _DRIFT_USER_TEMPLATE.format(
            current=wrap_chunks(current_chunks),
            prior=wrap_chunks(prior_chunks),
        )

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
            raw_findings = json.loads(raw.strip())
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

        claims: list[ProseClaim] = []
        comparison_claims: list = []
        check_results_prebuilt: list[CitationCheckResult] = []
        raw_by_claim_id: dict[str, dict] = {}

        for i, item in enumerate(raw_findings):
            claim_id = f"finding-{i}"
            raw_by_claim_id[claim_id] = item
            category = item.get("category", "changed")

            if category in ("new", "removed"):
                if item.get("compared_chunk_id"):
                    comparison_claims.append(
                        (
                            claim_id,
                            item.get("cited_chunk_id", ""),
                            item.get("compared_chunk_id", ""),
                            item.get("claim", ""),
                        )
                    )
                else:
                    # LLM claimed removal/addition but didn't cite the other
                    # year's chunk -- unfalsifiable as written, fail it
                    # rather than let it pass as a trivial single-chunk claim
                    check_results_prebuilt.append(
                        CitationCheckResult(
                            claim_id=claim_id,
                            cited_chunk_id=item.get("cited_chunk_id", ""),
                            label=EntailmentLabel.NEUTRAL,
                            passed=False,
                            confidence=1.0,
                            rationale="new/removed claim missing compared_chunk_id -- not comparison-checkable",
                        )
                    )
            else:
                claims.append(
                    ProseClaim(
                        claim_id=claim_id,
                        claim_text=item.get("claim", ""),
                        cited_chunk_id=item.get("cited_chunk_id", ""),
                    )
                )

        try:
            check_results = check_citations_batch(
                claims, get_chunk_text=chunk_text_by_id.get, checker=self._entailment
            )

            current_year_full_text = "\n\n".join(c["text"] for c in current_chunks)
            prior_year_full_text = "\n\n".join(c["text"] for c in prior_chunks)

            for claim_id, cited_id, compared_id, claim_text in comparison_claims:
                item = raw_by_claim_id[claim_id]
                category = item.get("category")

                if category == "removed":
                    prior_text = chunk_text_by_id.get(cited_id)
                    current_text = current_year_full_text  # ALL current chunks, not one
                else:  # "new"
                    prior_text = prior_year_full_text  # ALL prior chunks, not one
                    current_text = chunk_text_by_id.get(cited_id)

                if prior_text is None or current_text is None:
                    check_results.append(
                        CitationCheckResult(
                            claim_id=claim_id,
                            cited_chunk_id=cited_id,
                            label=EntailmentLabel.CONTRADICT,
                            passed=False,
                            confidence=1.0,
                            rationale="prior or compared chunk not found in storage",
                        )
                    )
                    continue

                result = self._entailment.check_comparison(
                    prior_premise=prior_text,
                    current_premise=current_text,
                    hypothesis=claim_text,
                )
                check_results.append(
                    CitationCheckResult(
                        claim_id=claim_id,
                        cited_chunk_id=cited_id,
                        label=result.label,
                        passed=result.label == EntailmentLabel.ENTAIL,
                        confidence=result.confidence,
                        rationale=result.rationale,
                    )
                )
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
                    section=raw_item.get("section", "1A"),
                    claim=result.claim_id and raw_item.get("claim", ""),
                    cited_chunk_id=result.cited_chunk_id,
                    citation_label=result.label.value,
                    citation_passed=result.passed,
                )
            )

        passing = [f for f in findings if f.citation_passed]
        flagged = [f for f in findings if not f.citation_passed]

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
