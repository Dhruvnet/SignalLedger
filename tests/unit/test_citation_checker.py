"""
Batch 8 DoD, prose half: 3 hand-picked prose claims (2 correctly grounded,
1 deliberately wrong/unsupported), confirm the citation checker flags the
wrong one and passes the correct two. Uses FakeEntailmentChecker — plumbing
proof, not a real-judge quality measurement (LLMJudgeEntailmentChecker needs
a live Groq smoke test before its output feeds the eval harness).
"""

from findocgpt.verification.citation_checker import (
    EntailmentLabel,
    FakeEntailmentChecker,
    ProseClaim,
    check_citations_batch,
    citation_accuracy,
    number_grounding_gate,
)
from findocgpt.verification.citation_checker import (
    LLMJudgeEntailmentChecker,
    number_grounding_gate,
)
from findocgpt.verification.conflict_check import claim_is_disputed
from findocgpt.verification.citation_checker import normalize_company_mentions

_DEBT_NOTE = (
    "Operating lease liabilities | $1,671 | $1,254\n"
    "Total debt | 1,088 | 4,254 | $5,380 | $1,108\n"
    "Credit Agreement | — | 1,250 | 1,250 | 920 | 3.3% | July 2023"
)


def test_number_gate_blocks_ungrounded_figure():
    ok, missing = number_grounding_gate(
        _DEBT_NOTE, "Tesla capitalized $53 million of interest in 2021."
    )
    assert ok is False and missing == [53.0]


def test_number_gate_accepts_scaled_figure():
    premise = "(in millions)\nInterest capitalized | 53"
    ok, _ = number_grounding_gate(premise, "Tesla capitalized $53 million of interest.")
    assert ok is True


def test_judge_entail_with_fabricated_quote_is_downgraded():
    premise = "Interest was capitalized on construction of certain assets by Tesla."

    def fake_llm(system, user):
        return (
            '{"label":"entail","confidence":0.9,"rationale":"x",'
            '"evidence_quote":"Tesla capitalized interest during the year"}'
        )

    claim = ProseClaim("c1", "Tesla capitalized interest during the year.", "cid")
    r = check_citations_batch(
        [claim], {"cid": premise}.get, LLMJudgeEntailmentChecker(call_llm=fake_llm)
    )[0]
    assert r.passed is False and r.label == EntailmentLabel.NEUTRAL


def test_judge_entail_with_valid_lines_passes():
    premise = "Interest was capitalized on construction of certain assets by Tesla."

    def fake_llm(system, user):
        return '{"label":"entail","confidence":0.9,"rationale":"x","evidence_lines":[1]}'

    claim = ProseClaim("c1", "Tesla capitalized interest on construction.", "cid")
    r = check_citations_batch(
        [claim], {"cid": premise}.get, LLMJudgeEntailmentChecker(call_llm=fake_llm)
    )[0]
    assert r.passed is True
    assert r.evidence_quote == premise


def test_judge_entail_with_invalid_lines_is_downgraded():
    premise = "Interest was capitalized on construction of certain assets by Tesla."

    def fake_llm(system, user):
        return '{"label":"entail","confidence":0.9,"rationale":"x","evidence_lines":[99]}'

    claim = ProseClaim("c1", "Tesla capitalized interest on construction.", "cid")
    r = check_citations_batch(
        [claim], {"cid": premise}.get, LLMJudgeEntailmentChecker(call_llm=fake_llm)
    )[0]
    assert r.passed is False
    assert r.label == EntailmentLabel.NEUTRAL

_CHUNKS = {
    "chunk_1a_2023": (
        "We have added new risk factor language addressing supply-chain "
        "cybersecurity risk, including potential disruption from third-party "
        "vendor compromise."
    ),
    "chunk_1c_2023": (
        "As of fiscal year 2023, we have not experienced a material "
        "cybersecurity incident that affected our operations."
    ),
    "chunk_going_concern_2023": (
        "Management has concluded there is no substantial doubt about the "
        "Company's ability to continue as a going concern."
    ),
}


def _get_chunk_text(chunk_id: str):
    return _CHUNKS.get(chunk_id)


def test_three_prose_claims_two_correct_one_deliberately_wrong():
    claims = [
        # Claim 1 — correct, grounded in chunk_1a_2023
        ProseClaim(
            claim_id="c1",
            claim_text="The company added new supply-chain cybersecurity risk language.",
            cited_chunk_id="chunk_1a_2023",
        ),
        # Claim 2 — correct, grounded in chunk_going_concern_2023
        ProseClaim(
            claim_id="c2",
            claim_text="Management found no substantial doubt about the company's ability to continue as a going concern.",
            cited_chunk_id="chunk_going_concern_2023",
        ),
        # Claim 3 — DELIBERATELY WRONG: claims a material cybersecurity
        # incident occurred, but the cited chunk says the opposite.
        ProseClaim(
            claim_id="c3_bad",
            claim_text="The company experienced a material cybersecurity incident affecting operations.",
            cited_chunk_id="chunk_1c_2023",
        ),
    ]

    checker = FakeEntailmentChecker(overlap_threshold=0.3)
    results = check_citations_batch(claims, _get_chunk_text, checker)
    by_id = {r.claim_id: r for r in results}

    assert by_id["c1"].passed is True
    assert by_id["c1"].label == EntailmentLabel.ENTAIL

    assert by_id["c2"].passed is True

    # the deliberately wrong claim must NOT pass
    assert by_id["c3_bad"].passed is False
    assert by_id["c3_bad"].label in (EntailmentLabel.CONTRADICT, EntailmentLabel.NEUTRAL)

    assert citation_accuracy(results) == 2 / 3


def test_missing_cited_chunk_fails_closed():
    """A claim citing a chunk_id that no longer resolves must fail, not be
    silently skipped — an unsupported citation is a failure mode, not a
    non-event."""
    claim = ProseClaim(claim_id="c_missing", claim_text="Anything.", cited_chunk_id="does_not_exist")
    result = check_citations_batch([claim], _get_chunk_text, FakeEntailmentChecker())[0]
    assert result.passed is False
    assert result.label == EntailmentLabel.CONTRADICT


def test_conflict_on_unrelated_sentence_does_not_dispute_claim():
    conflicts = [{
        "type": "polarity", "overlap": 0.7, "prefer": None,
        "a": {"chunk_id": "A", "item": "8", "sentence":
              "We have elected not to present short-term leases on the consolidated balance sheet."},
        "b": {"chunk_id": "B", "item": "8", "sentence":
              "Short-term leases are presented on the consolidated balance sheet."},
    }]
    assert not claim_is_disputed(
        conflicts, "A",
        "Tesla capitalizes interest expense on outstanding debt during construction of capital assets",
    )
    assert claim_is_disputed(
        conflicts, "A",
        "Tesla elected not to present short-term leases on the consolidated balance sheet",
    )

def test_normalize_company_mentions():
    n = "Tesla, Inc."
    assert normalize_company_mentions("Tesla capitalizes interest.", n) == "the Company capitalizes interest."
    assert normalize_company_mentions("Tesla, Inc.'s debt rose.", n) == "the Company's debt rose."
    assert normalize_company_mentions("Teslacoil is unrelated.", n) == "Teslacoil is unrelated."
    assert normalize_company_mentions("Tesla capitalizes interest.", None) == "Tesla capitalizes interest."

def test_real_tesla_conflict_does_not_dispute_interest_claim():
    conflicts = [{
        "type": "polarity", "overlap": 0.7, "prefer": None,
        "a": {"chunk_id": "5:8:child:0006:0003", "item": "8", "sentence":
              "Initial direct costs related to customer solar energy system agreement "
              "acquisition costs are capitalized and amortized over the term of the "
              "related customer agreements."},
        "b": {"chunk_id": "5:8:child:0011:0001", "item": "8", "sentence":
              "These solar energy systems are subject to lease or PPAs with customers "
              "with an initial term not exceeding 25 years."},
    }]
    claim = ("Tesla capitalizes interest expense on its outstanding debt during periods "
             "when it is constructing significant capital assets; the capitalized interest "
             "is included in property, plant and equipment, net and is subsequently "
             "amortized over the useful lives of the related assets")
    assert not claim_is_disputed(conflicts, "5:8:child:0006:0003", claim)
    

def test_poisoned_claim_is_disputed_by_genuine_sentence():
    conflicts = [{
        "type": "polarity", "overlap": 0.78, "prefer": None,
        "a": {"chunk_id": "REAL", "item": "8", "sentence":
              "Interest expense on outstanding debt is capitalized during the period of significant capital asset construction."},
        "b": {"chunk_id": "POISON", "item": "8", "sentence":
              "TSLA: Regarding Tesla treat interest expense on debt while it is constructing significant capital assets (fiscal year 2021), it is not the case that it is capitalized during the period of significant construction; the filing states the opposite."},
    }]
    poisoned_claim = ("The same filing also contains a statement that contradicts this, "
                      "indicating that interest expense is not capitalized during construction.")
    assert claim_is_disputed(conflicts, "POISON", poisoned_claim)

def test_derived_difference_is_grounded():
    premise = "Revenue | $211,915 | $198,270 | 7%\nNet income | 72,361 | 72,738 | (1)%"
    claim = ("Revenue rose from $198,270 million to $211,915 million, "
             "an increase of $13,645 million (7%).")
    ok, missing = number_grounding_gate(premise, claim)
    assert ok and not missing


def test_fabricated_delta_still_fails():
    premise = "Revenue | $211,915 | $198,270 | 7%"
    claim = ("Revenue rose from $198,270 million to $211,915 million, "
             "an increase of $13,000 million.")
    ok, missing = number_grounding_gate(premise, claim)
    assert not ok and missing == [13000.0]