"""Unit tests for agents/answer_verifier.py.

Uses a local FixedLabelChecker stub (implements EntailmentChecker Protocol)
instead of citation_checker.FakeEntailmentChecker -- the real
FakeEntailmentChecker is token-overlap/negation heuristic-based with no way
to force an exact label, so forcing entail/neutral/contradict deterministically
needs its own stub. This is a test double for OUR test's purposes, distinct
from FakeEntailmentChecker's role (proving check_citations_batch wiring with
semi-realistic behavior).
"""
import pytest
from findocgpt.agents.answer_verifier import answer_verifier_node
from findocgpt.verification.citation_checker import (
    ProseClaim,
    EntailmentResult,
    EntailmentLabel,
    CitationCheckerError,
)


class FixedLabelChecker:
    """Always returns the given label. Deterministic, for unit tests only."""
    def __init__(self, label: EntailmentLabel):
        self.label = label

    def check(self, premise: str, hypothesis: str) -> EntailmentResult:
        return EntailmentResult(label=self.label, confidence=0.9, rationale="fixed for test")

    def check_comparison(self, prior_premise, current_premise, hypothesis) -> EntailmentResult:
        return self.check(prior_premise + current_premise, hypothesis)


class BrokenChecker:
    def check(self, premise, hypothesis):
        raise CitationCheckerError("judge returned unparseable output")

    def check_comparison(self, prior_premise, current_premise, hypothesis):
        raise CitationCheckerError("judge returned unparseable output")


def base_state(**overrides):
    state = {
        "query": "What changed?",
        "report": None,
        "evidence_pack": {"chunks": []},
        "prose_claims": [],
        "answer": "",
        "agent_trace": [],
    }
    state.update(overrides)
    return state


def fail_if_called(*a, **k):
    raise AssertionError("call_llm should not be invoked in this path")


# ---------- drift path ----------

# def test_drift_path_reshapes_report_no_recheck():
#     report = {
#         "findings_passed": [
#             {"cited_chunk_id": "c1", "citation_label": "entail", "citation_passed": True},
#         ],
#         "findings_flagged": [
#             {"cited_chunk_id": "c2", "citation_label": "neutral", "citation_passed": False},
#         ],
#     }
#     state = base_state(
#         report=report,
#         query_type="drift",
#     )

#     result = answer_verifier_node(fail_if_called)(state)

#     vr = result["verification_report"]
#     assert len(vr) == 2
#     assert vr[0] == {
#         "claim_id": "finding-0",
#         "cited_chunk_id": "c1",
#         "label": "entail",
#         "passed": True,
#         "category": None,
#     }
#     assert vr[1] == {
#         "claim_id": "finding-1",
#         "cited_chunk_id": "c2",
#         "label": "neutral",
#         "passed": False,
#         "category": None,
#     }


# ---------- non-drift path ----------

def test_no_prose_claims_short_circuits():
    state = base_state(prose_claims=[])

    result = answer_verifier_node(fail_if_called)(state)

    assert result["verification_report"] == []


def test_passed_claim_leaves_answer_unmodified():
    claim = ProseClaim(claim_id="synth-0", claim_text="Revenue grew 12%.", cited_chunk_id="c1")
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "c1", "text": "Revenue grew 12% in FY23."}]},
        answer="Revenue grew 12%. [chunk_id: c1]",
    )

    result = answer_verifier_node(
        fail_if_called, entailment_checker=FixedLabelChecker(EntailmentLabel.ENTAIL)
    )(state)

    assert result["verification_report"][0]["passed"] is True
    assert result["verification_report"][0]["label"] == "entail"
    assert "[unverified" not in result["answer"]


def test_failed_claim_gets_inline_marker_appended_once():
    claim = ProseClaim(claim_id="synth-0", claim_text="Margins hit 40%.", cited_chunk_id="c1")
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "c1", "text": "Margins were roughly stable at 40%."}]},
        answer="Margins hit 40%. [chunk_id: c1]",
    )

    result = answer_verifier_node(
        fail_if_called, entailment_checker=FixedLabelChecker(EntailmentLabel.NEUTRAL)
    )(state)

    assert result["verification_report"][0]["passed"] is False
    assert result["answer"].count("[chunk_id: c1]") == 1
    assert "[unverified: neutral]" in result["answer"]


def test_missing_chunk_text_auto_fails_without_calling_checker():
    """get_chunk_text returns None -> check_citation's own contract:
    auto-fail as contradict, checker.check() never invoked."""
    claim = ProseClaim(claim_id="synth-0", claim_text="X happened.", cited_chunk_id="ghost-chunk")
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": []},  # ghost-chunk not present
        answer="X happened. [chunk_id: ghost-chunk]",
    )

    def exploding_check(*a, **k):
        raise AssertionError("checker.check must not be called when chunk text is missing")

    checker = FixedLabelChecker(EntailmentLabel.ENTAIL)
    checker.check = exploding_check  # type: ignore

    result = answer_verifier_node(fail_if_called, entailment_checker=checker)(state)

    vr = result["verification_report"][0]
    assert vr["passed"] is False
    assert vr["label"] == "contradict"
    assert "[unverified: contradict]" in result["answer"]


def test_checker_error_sets_partial_result_not_crash():
    claim = ProseClaim(claim_id="synth-0", claim_text="X.", cited_chunk_id="c1")
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "c1", "text": "X happened."}]},
        answer="X. [chunk_id: c1]",
    )

    result = answer_verifier_node(fail_if_called, entailment_checker=BrokenChecker())(state)

    assert result["partial_result"] is True
    assert "answer verifier judge failed to parse" in result["partial_result_reason"]


# ---------- numeric-verified override routing (Q4 fix) ----------

def test_numeric_verified_claim_skips_entailment_and_passes():
    claim = ProseClaim(
        claim_id="synth-0",
        claim_text="Net income was $96.995 billion.",
        cited_chunk_id="numeric_verified:5:8:child:0002:0000",
    )
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million."}]},
        answer="Net income was $96.995 billion. [chunk_id: 5:8:child:0002:0000]",
        numeric_verifications=[
            {"concept": "net_income", "fiscal_year": 2023, "status": "VERIFIED",
             "source_chunk_id": "5:8:child:0002:0000"},
        ],
    )

    def exploding_check(*a, **k):
        raise AssertionError("checker.check must not be called for numeric_verified claims")

    checker = FixedLabelChecker(EntailmentLabel.ENTAIL)
    checker.check = exploding_check  # type: ignore

    result = answer_verifier_node(fail_if_called, entailment_checker=checker)(state)

    vr = result["verification_report"][0]
    assert vr["passed"] is True
    assert vr["cited_chunk_id"] == "5:8:child:0002:0000"
    assert "[unverified" not in result["answer"]


def test_xbrl_claim_flagged_when_numeric_verification_not_verified():
    claim = ProseClaim(
        claim_id="synth-0",
        claim_text="Net income was $99.803 billion.",
        cited_chunk_id="xbrl:net_income FY2022",
    )
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "c1", "text": "Net income reported was $99.803 billion."}]},
        answer="Net income was $99.803 billion. [xbrl: net_income FY2022]",
        numeric_verifications=[
            {"concept": "net_income", "fiscal_year": 2022, "status": "CONFLICTING_EVIDENCE", "source_chunk_id": None},
        ],
    )

    result = answer_verifier_node(
        fail_if_called, entailment_checker=FixedLabelChecker(EntailmentLabel.ENTAIL)
    )(state)

    vr = result["verification_report"][0]
    assert vr["passed"] is False
    assert vr["label"] == "numeric_conflicting"
    assert "[unverified: numeric_conflicting]" in result["answer"]


def test_xbrl_claim_flagged_unknown_when_no_matching_verification_entry():
    claim = ProseClaim(
        claim_id="synth-0",
        claim_text="Revenue was $391 billion.",
        cited_chunk_id="xbrl:revenue FY2021",
    )
    state = base_state(
        prose_claims=[claim],
        evidence_pack={"chunks": [{"chunk_id": "c1", "text": "Total revenue was $391 billion."}]},
        answer="Revenue was $391 billion. [xbrl: revenue FY2021]",
        numeric_verifications=[],
    )

    result = answer_verifier_node(
        fail_if_called, entailment_checker=FixedLabelChecker(EntailmentLabel.ENTAIL)
    )(state)

    vr = result["verification_report"][0]
    assert vr["passed"] is False
    assert vr["label"] == "xbrl_no_verification_record"
    assert "[unverified: xbrl_no_verification_record]" in result["answer"]