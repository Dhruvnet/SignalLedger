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
)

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
