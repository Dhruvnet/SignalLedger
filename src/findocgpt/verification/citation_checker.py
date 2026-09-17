# """
# src/findocgpt/verification/citation_checker.py

# Independent entailment check for every prose claim the drift agent makes
# (DESIGN.md §7.2) — closes the gap numeric verification alone leaves open.
# Numeric claims get dual-path agreement (numeric_verifier.py); prose claims
# ("the company added new language about supply-chain cybersecurity risk")
# get an entailment check instead: premise = the cited chunk's actual text,
# hypothesis = the claim sentence. Only "entail" passes — "neutral" or
# "contradict" is flagged in the report, never silently dropped.

# Two EntailmentChecker implementations, same split pattern as
# retrieval/rerank.py's CrossEncoderReranker vs FakeReranker:

#   LLMJudgeEntailmentChecker — real path, calls the pinned Groq model
#     (configs/verification.yaml / configs/agents.yaml) with a strict
#     entail/neutral/contradict prompt, JSON-only output.
#   FakeEntailmentChecker     — deterministic offline stand-in for tests.
#     Plumbing-only, NOT semantically equivalent to a real judge/NLI model —
#     same caveat FakeReranker carries. Uses token-overlap + explicit negation-
#     cue detection, good enough to prove the pass/fail wiring, not to measure
#     real citation_accuracy.

# Untested live, same as CrossEncoderReranker (PROGRESS.md): no Groq API
# access in this restricted dev environment. LLMJudgeEntailmentChecker's
# prompt/parsing logic needs a live smoke test before its output is trusted
# for the eval harness's citation_accuracy metric (Batch 11).
# """

# from __future__ import annotations

# import json
# import re
# from dataclasses import dataclass
# from enum import Enum
# from typing import Callable, Optional, Protocol
# import os
# from dotenv import load_dotenv

# load_dotenv()

# class EntailmentLabel(str, Enum):
#     ENTAIL = "entail"
#     NEUTRAL = "neutral"
#     CONTRADICT = "contradict"


# class CitationCheckerError(Exception):
#     pass


# @dataclass(frozen=True)
# class EntailmentResult:
#     label: EntailmentLabel
#     confidence: float  # 0.0-1.0, judge/model self-reported or heuristic
#     rationale: str


# @dataclass(frozen=True)
# class ProseClaim:
#     claim_id: str
#     claim_text: str  # the hypothesis
#     cited_chunk_id: str  # which Evidence Set chunk this claim is grounded in


# @dataclass(frozen=True)
# class CitationCheckResult:
#     claim_id: str
#     cited_chunk_id: str
#     label: EntailmentLabel
#     passed: bool  # True only if label == ENTAIL
#     confidence: float
#     rationale: str


# class EntailmentChecker(Protocol):
#     def check(self, premise: str, hypothesis: str) -> EntailmentResult: ...
#     def check_comparison(
#         self, prior_premise: str, current_premise: str, hypothesis: str
#     ) -> EntailmentResult: ...


# @dataclass
# class CitationFinding:
#     claim: str
#     prior_chunk_id: str | None
#     current_chunk_id: str | None


# _JUDGE_SYSTEM_PROMPT = """You are a strict entailment judge. You will be given
# a PREMISE (a quoted excerpt from an SEC 10-K filing) and a HYPOTHESIS (a
# claim someone made about that excerpt). Decide ONLY whether the PREMISE
# entails the HYPOTHESIS.

# Respond with ONLY a JSON object, no other text:
# {"label": "entail" | "neutral" | "contradict", "confidence": <0.0-1.0>, "rationale": "<one sentence>"}

# Rules:
# - "entail": the PREMISE, on its own, fully supports the HYPOTHESIS as true.
# - "contradict": the PREMISE directly conflicts with the HYPOTHESIS.
# - "neutral": the PREMISE neither clearly supports nor contradicts the
#   HYPOTHESIS (including: the HYPOTHESIS claims something the PREMISE simply
#   doesn't mention, or claims a comparison the PREMISE alone can't establish
#   e.g. "this is new" when the PREMISE is only one year's text).
# - Do not use outside knowledge. Judge only what the PREMISE text itself supports.
# - When uncertain between entail and neutral, choose neutral. False positives
#   here are worse than false negatives — an unsupported claim reaching the
#   final report is the failure mode this check exists to prevent.
# """


# _COMPARISON_JUDGE_SYSTEM_PROMPT = """You are a strict entailment judge comparing two
# fiscal years of the same disclosure. You will be given PRIOR_PREMISE (last year's
# excerpt), CURRENT_PREMISE (this year's excerpt), and a HYPOTHESIS claiming something
# changed, was added, or was removed between them.

# Respond with ONLY a JSON object:
# {"label": "entail" | "neutral" | "contradict", "confidence": <0.0-1.0>, "rationale": "<one sentence>"}

# Rules:
# - "entail": both premises together support the HYPOTHESIS's specific claim about
#   what changed (e.g. "removed" is entailed only if the concept truly appears in
#   PRIOR_PREMISE and has no equivalent anywhere in CURRENT_PREMISE).
# - "contradict": CURRENT_PREMISE still contains an equivalent statement, contradicting
#   a "removed" claim (or vice versa for "added").
# - "neutral": either premise is insufficient to judge (e.g. topic not present in
#   PRIOR_PREMISE at all, so nothing to compare).
# - Do not use outside knowledge. When uncertain, choose neutral.
# """


# @dataclass(frozen=True)
# class ComparisonClaim:
#     claim_id: str
#     claim_text: str
#     prior_chunk_id: str
#     current_chunk_id: str


# class LLMJudgeEntailmentChecker:
#     """Real entailment path via the pinned LLM judge. `call_llm` is injected
#     (not hardcoded to a specific SDK client) so this class stays testable
#     without a live API key, and swappable if the judge model changes —
#     matches the injected-client pattern used elsewhere for the Groq client.
#     """

#     def __init__(
#         self,
#         call_llm: Callable[[str, str], str],
#         model: str = os.getenv("JUDGE_MODEL"),
#         temperature: float = 0.0,
#     ):
#         """`call_llm(system_prompt, user_prompt) -> raw_response_text`. Caller
#         supplies the actual Groq (or other provider) invocation, keeping this
#         class provider-agnostic."""
#         self._call_llm = call_llm
#         self.model = model
#         self.temperature = temperature

#     def check(self, premise: str, hypothesis: str) -> EntailmentResult:
#         user_prompt = f'PREMISE:\n"""{premise}"""\n\nHYPOTHESIS:\n"""{hypothesis}"""'
#         raw = self._call_llm(_JUDGE_SYSTEM_PROMPT, user_prompt)
#         return self._parse(raw)

#     @staticmethod
#     def _parse(raw: str) -> EntailmentResult:
#         cleaned = re.sub(
#             r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE
#         ).strip()
#         try:
#             data = json.loads(cleaned)
#             label = EntailmentLabel(data["label"].lower().strip())
#             confidence = float(data.get("confidence", 0.5))
#             rationale = str(data.get("rationale", ""))
#         except (json.JSONDecodeError, KeyError, ValueError) as exc:
#             # Schema-validation-fails-twice contract (DESIGN.md §11): the
#             # caller is responsible for retry; this raises rather than
#             # silently guessing a label, since guessing "neutral" here would
#             # mask a real judge failure as a routine content judgment.
#             raise CitationCheckerError(
#                 f"Judge response failed to parse as expected schema: {raw!r}"
#             ) from exc
#         return EntailmentResult(label=label, confidence=confidence, rationale=rationale)

#     def check_comparison(
#         self, prior_premise: str, current_premise: str, hypothesis: str
#     ) -> EntailmentResult:
#         user_prompt = (
#             f'PRIOR_PREMISE:\n"""{prior_premise}"""\n\n'
#             f'CURRENT_PREMISE:\n"""{current_premise}"""\n\n'
#             f'HYPOTHESIS:\n"""{hypothesis}"""'
#         )
#         raw = self._call_llm(_COMPARISON_JUDGE_SYSTEM_PROMPT, user_prompt)
#         return self._parse(raw)


# # Negation/contrast cues used by the fake checker's contradiction heuristic.
# # Deliberately crude — this is plumbing, not a real NLI model.
# _NEGATION_CUES = ["no longer", "not ", "removed", "excludes", "ceased", "discontinued"]


# class FakeEntailmentChecker:
#     """Deterministic offline stand-in. Token-overlap between premise and
#     hypothesis for entail/neutral, plus a crude negation-cue scan for
#     contradict. Same role as FakeReranker: proves the pass/fail wiring end
#     to end without live API access, not a stand-in for real judge quality.
#     """

#     def __init__(self, overlap_threshold: float = 0.4):
#         self.overlap_threshold = overlap_threshold

#     @staticmethod
#     def _tokens(text: str) -> set[str]:
#         return set(re.findall(r"[a-z0-9]+", text.lower()))

#     def check(self, premise: str, hypothesis: str) -> EntailmentResult:
#         p_tokens = self._tokens(premise)
#         h_tokens = self._tokens(hypothesis)
#         if not h_tokens:
#             return EntailmentResult(EntailmentLabel.NEUTRAL, 0.0, "empty hypothesis")

#         overlap = len(p_tokens & h_tokens) / len(h_tokens)
#         premise_lower = premise.lower()
#         hypothesis_lower = hypothesis.lower()

#         # crude contradiction signal: premise carries a negation/removal cue
#         # that the hypothesis does NOT carry, over substantially overlapping
#         # subject matter — asymmetric polarity on the same topic is the
#         # simplest reliable "contradict" tell without a real NLI model.
#         # (Checking premise-only, not "hypothesis claims an addition",
#         # catches both "hyp: added X" vs "premise: no X" AND "hyp:
#         # experienced X" vs "premise: have not experienced X".)
#         premise_negation_cues = {cue for cue in _NEGATION_CUES if cue in premise_lower}
#         hypothesis_has_matching_negation = any(
#             cue in hypothesis_lower for cue in premise_negation_cues
#         )
#         has_asymmetric_negation = (
#             bool(premise_negation_cues) and not hypothesis_has_matching_negation
#         )

#         if has_asymmetric_negation and overlap >= self.overlap_threshold:
#             return EntailmentResult(
#                 EntailmentLabel.CONTRADICT,
#                 0.6,
#                 "premise contains a negation/removal cue near overlapping terms; "
#                 "hypothesis claims an addition",
#             )
            
#         if overlap >= self.overlap_threshold:
#             return EntailmentResult(
#                 EntailmentLabel.ENTAIL,
#                 min(1.0, overlap),
#                 f"token overlap {overlap:.2f} >= threshold",
#             )
            
#         return EntailmentResult(
#             EntailmentLabel.NEUTRAL,
#             1.0 - overlap,
#             f"token overlap {overlap:.2f} < threshold",
#         )

#     def check_comparison(
#         self, prior_premise: str, current_premise: str, hypothesis: str
#     ) -> EntailmentResult:
#         """Fake two-premise comparison check. Plumbing-only, same caveat as
#         check() -- proves the EntailmentChecker Protocol is fully satisfied
#         (drift_agent.py calls this for "new"/"removed" findings that have a
#         compared_chunk_id), not a stand-in for real comparison judgment.

#         Heuristic: concatenate both premises, run the same overlap+negation
#         logic as check(). This is deliberately crude -- it cannot actually
#         tell whether a concept is present in one year and absent in the
#         other, it just checks whether the hypothesis text overlaps with
#         SOMETHING in either premise. Good enough to exercise the code path
#         without crashing (this method's entire reason for existing --
#         FakeEntailmentChecker previously didn't implement it at all, which
#         crashed any test/eval exercising the comparison path), not good
#         enough to trust for real comparison accuracy signal.
#         """
#         combined_premise = f"{prior_premise}\n{current_premise}"
#         return self.check(premise=combined_premise, hypothesis=hypothesis)


# def check_citation(
#     claim: ProseClaim,
#     get_chunk_text: Callable[[str], Optional[str]],
#     checker: EntailmentChecker,
# ) -> CitationCheckResult:
#     """Run one claim's entailment check. `get_chunk_text(chunk_id) -> text`
#     is injected so this doesn't hardcode a storage dependency — callers
#     typically pass a wrapper around PostgresStore.get_chunks_by_ids."""
#     premise = get_chunk_text(claim.cited_chunk_id)
#     if premise is None:
#         # cited chunk vanished between report generation and check — treat
#         # as an automatic fail, same "skip, don't crash" spirit as
#         # retriever.py's missing-child handling, but here it must FAIL the
#         # claim rather than silently drop it, since a claim citing nothing
#         # is by definition unsupported.
#         return CitationCheckResult(
#             claim_id=claim.claim_id,
#             cited_chunk_id=claim.cited_chunk_id,
#             label=EntailmentLabel.CONTRADICT,
#             passed=False,
#             confidence=1.0,
#             rationale="cited_chunk_id not found in storage",
#         )

#     print("\n=== CITATION DEBUG ===")
#     print(f"Chunk ID: {claim.cited_chunk_id}")
#     print(f"Claim: {claim.claim_text}")
#     print(f"Premise: {premise}")
#     print("======================\n")

#     result = checker.check(premise=premise, hypothesis=claim.claim_text)
#     return CitationCheckResult(
#         claim_id=claim.claim_id,
#         cited_chunk_id=claim.cited_chunk_id,
#         label=result.label,
#         passed=result.label == EntailmentLabel.ENTAIL,
#         confidence=result.confidence,
#         rationale=result.rationale,
#     )


# def check_citations_batch(
#     claims: list[ProseClaim],
#     get_chunk_text: Callable[[str], Optional[str]],
#     checker: EntailmentChecker,
# ) -> list[CitationCheckResult]:
#     return [check_citation(c, get_chunk_text, checker) for c in claims]


# def citation_accuracy(results: list[CitationCheckResult]) -> float:
#     """DESIGN.md §7.2: reported as its own eval metric, not folded into a
#     vague 'faithfulness' catch-all."""
#     if not results:
#         return 0.0
#     return sum(1 for r in results if r.passed) / len(results)





"""
src/findocgpt/verification/citation_checker.py

Independent entailment check for every prose claim the drift agent makes
(DESIGN.md §7.2) — closes the gap numeric verification alone leaves open.
Numeric claims get dual-path agreement (numeric_verifier.py); prose claims
("the company added new language about supply-chain cybersecurity risk")
get an entailment check instead: premise = the cited chunk's actual text,
hypothesis = the claim sentence. Only "entail" passes — "neutral" or
"contradict" is flagged in the report, never silently dropped.

Two EntailmentChecker implementations, same split pattern as
retrieval/rerank.py's CrossEncoderReranker vs FakeReranker:

  LLMJudgeEntailmentChecker — real path, calls the pinned Groq model
    (configs/verification.yaml / configs/agents.yaml) with a strict
    entail/neutral/contradict prompt, JSON-only output.
  FakeEntailmentChecker     — deterministic offline stand-in for tests.
    Plumbing-only, NOT semantically equivalent to a real judge/NLI model —
    same caveat FakeReranker carries. Uses token-overlap + explicit negation-
    cue detection, good enough to prove the pass/fail wiring, not to measure
    real citation_accuracy.

Untested live, same as CrossEncoderReranker (PROGRESS.md): no Groq API
access in this restricted dev environment. LLMJudgeEntailmentChecker's
prompt/parsing logic needs a live smoke test before its output is trusted
for the eval harness's citation_accuracy metric (Batch 11).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class EntailmentLabel(str, Enum):
    ENTAIL = "entail"
    NEUTRAL = "neutral"
    CONTRADICT = "contradict"


class CitationCheckerError(Exception):
    pass


@dataclass(frozen=True)
class EntailmentResult:
    label: EntailmentLabel
    confidence: float  # 0.0-1.0, judge/model self-reported or heuristic
    rationale: str


@dataclass(frozen=True)
class ProseClaim:
    claim_id: str
    claim_text: str  # the hypothesis
    cited_chunk_id: str  # which Evidence Set chunk this claim is grounded in


@dataclass(frozen=True)
class CitationCheckResult:
    claim_id: str
    cited_chunk_id: str
    label: EntailmentLabel
    passed: bool  # True only if label == ENTAIL
    confidence: float
    rationale: str


class EntailmentChecker(Protocol):
    def check(self, premise: str, hypothesis: str) -> EntailmentResult: ...
    def check_comparison(
        self, prior_premise: str, current_premise: str, hypothesis: str
    ) -> EntailmentResult: ...


@dataclass
class CitationFinding:
    claim: str
    prior_chunk_id: str | None
    current_chunk_id: str | None


_JUDGE_SYSTEM_PROMPT = """You are a strict entailment judge. You will be given
a PREMISE (a quoted excerpt from an SEC 10-K filing) and a HYPOTHESIS (a
claim someone made about that excerpt). Decide ONLY whether the PREMISE
entails the HYPOTHESIS.

Respond with ONLY a JSON object, no other text:
{"label": "entail" | "neutral" | "contradict", "confidence": <0.0-1.0>, "rationale": "<one sentence>"}

Rules:
- "entail": the PREMISE, on its own, fully supports the HYPOTHESIS as true.
- "contradict": the PREMISE directly conflicts with the HYPOTHESIS.
- "neutral": the PREMISE neither clearly supports nor contradicts the
  HYPOTHESIS (including: the HYPOTHESIS claims something the PREMISE simply
  doesn't mention, or claims a comparison the PREMISE alone can't establish
  e.g. "this is new" when the PREMISE is only one year's text).
- Do not use outside knowledge. Judge only what the PREMISE text itself supports.
- When uncertain between entail and neutral, choose neutral. False positives
  here are worse than false negatives — an unsupported claim reaching the
  final report is the failure mode this check exists to prevent.
"""


_COMPARISON_JUDGE_SYSTEM_PROMPT = """You are a strict entailment judge comparing two
fiscal years of the same disclosure. You will be given PRIOR_PREMISE (last year's
excerpt), CURRENT_PREMISE (this year's excerpt), and a HYPOTHESIS claiming something
changed, was added, or was removed between them.

Respond with ONLY a JSON object:
{"label": "entail" | "neutral" | "contradict", "confidence": <0.0-1.0>, "rationale": "<one sentence>"}

Rules:
- "entail": both premises together support the HYPOTHESIS's specific claim about
  what changed (e.g. "removed" is entailed only if the concept truly appears in
  PRIOR_PREMISE and has no equivalent anywhere in CURRENT_PREMISE).
- "contradict": CURRENT_PREMISE still contains an equivalent statement, contradicting
  a "removed" claim (or vice versa for "added").
- "neutral": either premise is insufficient to judge (e.g. topic not present in
  PRIOR_PREMISE at all, so nothing to compare).
- Do not use outside knowledge. When uncertain, choose neutral.
"""


@dataclass(frozen=True)
class ComparisonClaim:
    claim_id: str
    claim_text: str
    prior_chunk_id: str
    current_chunk_id: str


class LLMJudgeEntailmentChecker:
    """Real entailment path via the pinned LLM judge. `call_llm` is injected
    (not hardcoded to a specific SDK client) so this class stays testable
    without a live API key, and swappable if the judge model changes —
    matches the injected-client pattern used elsewhere for the Groq client.
    """

    def __init__(
        self,
        call_llm: Callable[[str, str], str],
        model: str = os.getenv("JUDGE_MODEL"),
        temperature: float = 0.0,
    ):
        """`call_llm(system_prompt, user_prompt) -> raw_response_text`. Caller
        supplies the actual Groq (or other provider) invocation, keeping this
        class provider-agnostic."""
        self._call_llm = call_llm
        self.model = model
        self.temperature = temperature

    def check(self, premise: str, hypothesis: str) -> EntailmentResult:
        user_prompt = f'PREMISE:\n"""{premise}"""\n\nHYPOTHESIS:\n"""{hypothesis}"""'
        raw = self._call_llm(_JUDGE_SYSTEM_PROMPT, user_prompt)
        return self._parse(raw)

    @staticmethod
    def _parse(raw: str) -> EntailmentResult:
        cleaned = re.sub(
            r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE
        ).strip()
        try:
            data = json.loads(cleaned)
            label = EntailmentLabel(data["label"].lower().strip())
            confidence = float(data.get("confidence", 0.5))
            rationale = str(data.get("rationale", ""))
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            # Schema-validation-fails-twice contract (DESIGN.md §11): the
            # caller is responsible for retry; this raises rather than
            # silently guessing a label, since guessing "neutral" here would
            # mask a real judge failure as a routine content judgment.
            raise CitationCheckerError(
                f"Judge response failed to parse as expected schema: {raw!r}"
            ) from exc
        return EntailmentResult(label=label, confidence=confidence, rationale=rationale)

    def check_comparison(
        self, prior_premise: str, current_premise: str, hypothesis: str
    ) -> EntailmentResult:
        user_prompt = (
            f'PRIOR_PREMISE:\n"""{prior_premise}"""\n\n'
            f'CURRENT_PREMISE:\n"""{current_premise}"""\n\n'
            f'HYPOTHESIS:\n"""{hypothesis}"""'
        )
        raw = self._call_llm(_COMPARISON_JUDGE_SYSTEM_PROMPT, user_prompt)
        return self._parse(raw)


# Negation/contrast cues used by the fake checker's contradiction heuristic.
# Deliberately crude — this is plumbing, not a real NLI model.
_NEGATION_CUES = ["no longer", "not ", "removed", "excludes", "ceased", "discontinued"]


class FakeEntailmentChecker:
    """Deterministic offline stand-in. Token-overlap between premise and
    hypothesis for entail/neutral, plus a crude negation-cue scan for
    contradict. Same role as FakeReranker: proves the pass/fail wiring end
    to end without live API access, not a stand-in for real judge quality.
    """

    def __init__(self, overlap_threshold: float = 0.4):
        self.overlap_threshold = overlap_threshold

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def check(self, premise: str, hypothesis: str) -> EntailmentResult:
        p_tokens = self._tokens(premise)
        h_tokens = self._tokens(hypothesis)
        if not h_tokens:
            return EntailmentResult(EntailmentLabel.NEUTRAL, 0.0, "empty hypothesis")

        overlap = len(p_tokens & h_tokens) / len(h_tokens)
        premise_lower = premise.lower()
        hypothesis_lower = hypothesis.lower()

        # crude contradiction signal: premise carries a negation/removal cue
        # that the hypothesis does NOT carry, over substantially overlapping
        # subject matter — asymmetric polarity on the same topic is the
        # simplest reliable "contradict" tell without a real NLI model.
        # (Checking premise-only, not "hypothesis claims an addition",
        # catches both "hyp: added X" vs "premise: no X" AND "hyp:
        # experienced X" vs "premise: have not experienced X".)
        premise_negation_cues = {cue for cue in _NEGATION_CUES if cue in premise_lower}
        hypothesis_has_matching_negation = any(
            cue in hypothesis_lower for cue in premise_negation_cues
        )
        has_asymmetric_negation = (
            bool(premise_negation_cues) and not hypothesis_has_matching_negation
        )

        if has_asymmetric_negation and overlap >= self.overlap_threshold:
            return EntailmentResult(
                EntailmentLabel.CONTRADICT,
                0.6,
                "premise contains a negation/removal cue near overlapping terms; "
                "hypothesis claims an addition",
            )
            
        if overlap >= self.overlap_threshold:
            return EntailmentResult(
                EntailmentLabel.ENTAIL,
                min(1.0, overlap),
                f"token overlap {overlap:.2f} >= threshold",
            )
            
        return EntailmentResult(
            EntailmentLabel.NEUTRAL,
            1.0 - overlap,
            f"token overlap {overlap:.2f} < threshold",
        )

    def check_comparison(
        self, prior_premise: str, current_premise: str, hypothesis: str
    ) -> EntailmentResult:
        """Fake two-premise comparison check. Plumbing-only, same caveat as
        check() -- proves the EntailmentChecker Protocol is fully satisfied
        (drift_agent.py calls this for "new"/"removed" findings that have a
        compared_chunk_id), not a stand-in for real comparison judgment.

        Heuristic: concatenate both premises, run the same overlap+negation
        logic as check(). This is deliberately crude -- it cannot actually
        tell whether a concept is present in one year and absent in the
        other, it just checks whether the hypothesis text overlaps with
        SOMETHING in either premise. Good enough to exercise the code path
        without crashing (this method's entire reason for existing --
        FakeEntailmentChecker previously didn't implement it at all, which
        crashed any test/eval exercising the comparison path), not good
        enough to trust for real comparison accuracy signal.
        """
        combined_premise = f"{prior_premise}\n{current_premise}"
        return self.check(premise=combined_premise, hypothesis=hypothesis)


def check_citation(
    claim: ProseClaim,
    get_chunk_text: Callable[[str], Optional[str]],
    checker: EntailmentChecker,
) -> CitationCheckResult:
    """Run one claim's entailment check. `get_chunk_text(chunk_id) -> text`
    is injected so this doesn't hardcode a storage dependency — callers
    typically pass a wrapper around PostgresStore.get_chunks_by_ids."""
    premise = get_chunk_text(claim.cited_chunk_id)
    if premise is None:
        # cited chunk vanished between report generation and check — treat
        # as an automatic fail, same "skip, don't crash" spirit as
        # retriever.py's missing-child handling, but here it must FAIL the
        # claim rather than silently drop it, since a claim citing nothing
        # is by definition unsupported.
        return CitationCheckResult(
            claim_id=claim.claim_id,
            cited_chunk_id=claim.cited_chunk_id,
            label=EntailmentLabel.CONTRADICT,
            passed=False,
            confidence=1.0,
            rationale="cited_chunk_id not found in storage",
        )

    logger.debug(
        "citation check | chunk_id=%s claim=%r premise=%r",
        claim.cited_chunk_id,
        claim.claim_text,
        premise,
    )

    result = checker.check(premise=premise, hypothesis=claim.claim_text)
    return CitationCheckResult(
        claim_id=claim.claim_id,
        cited_chunk_id=claim.cited_chunk_id,
        label=result.label,
        passed=result.label == EntailmentLabel.ENTAIL,
        confidence=result.confidence,
        rationale=result.rationale,
    )


def check_citations_batch(
    claims: list[ProseClaim],
    get_chunk_text: Callable[[str], Optional[str]],
    checker: EntailmentChecker,
) -> list[CitationCheckResult]:
    return [check_citation(c, get_chunk_text, checker) for c in claims]


def citation_accuracy(results: list[CitationCheckResult]) -> float:
    """DESIGN.md §7.2: reported as its own eval metric, not folded into a
    vague 'faithfulness' catch-all."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.passed) / len(results)