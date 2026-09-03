"""Unit tests for agents/synthesis.py. Fake call_llm, no network/LLM.

ASSUMPTION (state.py not pasted): FinDocState is a plain dict at runtime,
log_trace(state, src, dst, query, msg) appends to state["agent_trace"].
If log_trace has a different signature or requires other state keys,
these will crash on that call, not on the assertions -- paste state.py
if that happens.
"""
import pytest
from findocgpt.agents.synthesis import synthesis_node


def base_state(**overrides):
    state = {
        "query": "What changed in Apple risk factors?",
        "report": None,
        "evidence_pack": None,
        "agent_trace": [],
    }
    state.update(overrides)
    return state


# ---------- drift path ----------

def test_drift_path_builds_answer_from_report_no_llm_call():
    def fail_if_called(*a, **k):
        raise AssertionError("drift path must not call call_llm")

    report = {
        "years_compared": [2022, 2023],
        "findings_passed": [
            {"category": "new", "section": "Item 1A", "claim": "New AI risk added.",
             "cited_chunk_id": "aapl:2023:1A:chunk:12"},
        ],
        "findings_flagged": [
            {"category": "removed", "section": "Item 1C", "claim": "Old clause removed.",
             "cited_chunk_id": "aapl:2022:1C:chunk:03", "citation_label": "neutral"},
        ],
    }
    state = base_state(report=report)

    result = synthesis_node(fail_if_called)(state)

    assert "New AI risk added." in result["answer"]
    assert "[chunk_id: aapl:2023:1A:chunk:12]" in result["answer"]
    assert "[unverified: neutral]" in result["answer"]
    assert result["citations"] == ["aapl:2023:1A:chunk:12", "aapl:2022:1C:chunk:03"]
    assert result["prose_claims"] == []


def test_drift_path_empty_findings_says_no_drift():
    report = {"years_compared": [2022, 2023], "findings_passed": [], "findings_flagged": []}
    state = base_state(report=report)

    result = synthesis_node(lambda *a, **k: (_ for _ in ()).throw(AssertionError()))(state)

    assert "No drift findings were produced" in result["answer"]
    assert result["citations"] == []


# ---------- non-drift path ----------

def test_non_drift_path_no_evidence_sets_partial_result():
    state = base_state(evidence_pack={"chunks": []})

    result = synthesis_node(lambda *a, **k: "unused")(state)

    assert result["answer"] is None
    assert result["citations"] == []
    assert result["partial_result"] is True
    assert result["partial_result_reason"] == "no evidence retrieved"


def test_non_drift_path_calls_llm_and_extracts_valid_claims():
    chunks = [{"chunk_id": "msft:2023:7:chunk:01", "text": "Revenue grew 12%."}]
    state = base_state(evidence_pack={"chunks": chunks})

    canned = "Revenue grew 12% year over year. [chunk_id: msft:2023:7:chunk:01]"
    result = synthesis_node(lambda sys, user: canned)(state)

    assert result["answer"] == canned
    assert result["citations"] == ["msft:2023:7:chunk:01"]
    assert len(result["prose_claims"]) == 1
    assert result["prose_claims"][0].cited_chunk_id == "msft:2023:7:chunk:01"


def test_non_drift_path_drops_claims_citing_unknown_chunk_id():
    chunks = [{"chunk_id": "msft:2023:7:chunk:01", "text": "Revenue grew 12%."}]
    state = base_state(evidence_pack={"chunks": chunks})

    # model hallucinates a chunk_id not in evidence_pack
    canned = "Revenue grew 12%. [chunk_id: msft:2023:7:chunk:01] Margins improved. [chunk_id: FAKE-999]"
    result = synthesis_node(lambda sys, user: canned)(state)

    assert result["citations"] == ["msft:2023:7:chunk:01"]
    assert len(result["prose_claims"]) == 1
