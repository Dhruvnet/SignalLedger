# """Unit tests for agents/synthesis.py. Fake call_llm, no network/LLM.

# ASSUMPTION (state.py not pasted): FinDocState is a plain dict at runtime,
# log_trace(state, src, dst, query, msg) appends to state["agent_trace"].
# If log_trace has a different signature or requires other state keys,
# these will crash on that call, not on the assertions -- paste state.py
# if that happens.
# """
# import pytest
# from findocgpt.agents.synthesis import synthesis_node


# def base_state(**overrides):
#     state = {
#         "query": "What changed in Apple risk factors?",
#         "report": None,
#         "evidence_pack": None,
#         "agent_trace": [],
#     }
#     state.update(overrides)
#     return state


# # ---------- drift path ----------

# def test_drift_path_builds_answer_from_report_no_llm_call():
#     def fail_if_called(*a, **k):
#         raise AssertionError("drift path must not call call_llm")

#     report = {
#         "years_compared": [2022, 2023],
#         "findings_passed": [
#             {"category": "new", "section": "Item 1A", "claim": "New AI risk added.",
#              "cited_chunk_id": "aapl:2023:1A:chunk:12"},
#         ],
#         "findings_flagged": [
#             {"category": "removed", "section": "Item 1C", "claim": "Old clause removed.",
#              "cited_chunk_id": "aapl:2022:1C:chunk:03", "citation_label": "neutral"},
#         ],
#     }
#     state = base_state(report=report)

#     result = synthesis_node(fail_if_called)(state)

#     assert "New AI risk added." in result["answer"]
#     assert "[chunk_id: aapl:2023:1A:chunk:12]" in result["answer"]
#     assert "withheld" in result["answer"]
#     assert "aapl:2022:1C:chunk:03" not in result["answer"]
#     assert result["citations"] == ["aapl:2023:1A:chunk:12"]
#     assert result["prose_claims"] == []


# def test_drift_path_empty_findings_says_no_drift():
#     report = {
#         "years_compared": [2022, 2023],
#         "findings_passed": [],
#         "findings_flagged": [
#             {"category": "removed", "section": "Item 1C", "claim": "Old clause removed.",
#              "cited_chunk_id": "aapl:2022:1C:chunk:03", "citation_label": "neutral"},
#         ],
#     }
#     state = base_state(report=report)

#     result = synthesis_node(lambda *a, **k: (_ for _ in ()).throw(AssertionError()))(state)

#     assert "No verified drift findings were produced" in result["answer"]
#     assert result["citations"] == []


# # ---------- non-drift path ----------

# def test_non_drift_path_no_evidence_sets_partial_result():
#     state = base_state(evidence_pack={"chunks": []})

#     result = synthesis_node(lambda *a, **k: "unused")(state)

#     assert result["answer"] is None
#     assert result["citations"] == []
#     assert result["partial_result"] is True
#     assert result["partial_result_reason"] == "no evidence retrieved"


# def test_non_drift_path_calls_llm_and_extracts_valid_claims():
#     chunks = [{"chunk_id": "5:7:child:0001:0000", "text": "Revenue grew 12%."}]
#     state = base_state(evidence_pack={"chunks": chunks})

#     canned = "Revenue grew 12% year over year. [chunk_id: 5:7:child:0001:0000]"
#     result = synthesis_node(lambda sys, user: canned)(state)

#     assert result["answer"] == canned
#     assert result["citations"] == ["5:7:child:0001:0000"]
#     assert len(result["prose_claims"]) == 1
#     assert result["prose_claims"][0].cited_chunk_id == "5:7:child:0001:0000"


# def test_non_drift_path_drops_claims_citing_unknown_chunk_id():
#     chunks = [{"chunk_id": "5:7:child:0001:0000", "text": "Revenue grew 12%."}]
#     state = base_state(evidence_pack={"chunks": chunks})

#     # model hallucinates a chunk_id not in evidence_pack
#     canned = "Revenue grew 12%. [chunk_id: 5:7:child:0001:0000] Margins improved. [chunk_id: 9:9:child:9999:9999]"
#     result = synthesis_node(lambda sys, user: canned)(state)

#     assert result["citations"] == ["5:7:child:0001:0000"]
#     assert len(result["prose_claims"]) == 1


# # ---------- xbrl override (Q4 fix) ----------

# def test_non_drift_path_overrides_xbrl_citation_when_numeric_verification_confirms():
#     chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
#     state = base_state(
#         evidence_pack={"chunks": chunks},
#         numeric_verifications=[
#             {
#                 "concept": "net_income",
#                 "fiscal_year": 2023,
#                 "status": "VERIFIED",
#                 "source_chunk_id": "5:8:child:0002:0000",
#             }
#         ],
#     )

#     canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
#     result = synthesis_node(lambda sys, user: canned)(state)

#     assert "[chunk_id: 5:8:child:0002:0000]" in result["answer"]
#     assert "[xbrl: net_income FY2023]" not in result["answer"]
#     assert result["citations"] == ["5:8:child:0002:0000"]
#     assert len(result["prose_claims"]) == 1
#     assert result["prose_claims"][0].cited_chunk_id == "numeric_verified:5:8:child:0002:0000"


# def test_non_drift_path_leaves_xbrl_citation_when_not_verified():
#     chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
#     state = base_state(
#         evidence_pack={"chunks": chunks},
#         numeric_verifications=[
#             {
#                 "concept": "net_income",
#                 "fiscal_year": 2023,
#                 "status": "CONFLICTING_EVIDENCE",
#                 "source_chunk_id": "5:8:child:0002:0000",
#             }
#         ],
#     )

#     canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
#     result = synthesis_node(lambda sys, user: canned)(state)

#     assert "[xbrl: net_income FY2023]" in result["answer"]
#     assert result["citations"] == ["xbrl:net_income FY2023"]
#     assert result["prose_claims"][0].cited_chunk_id == "xbrl:net_income FY2023"


# def test_non_drift_path_leaves_xbrl_citation_when_verified_but_no_chunk_pointer():
#     chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
#     state = base_state(
#         evidence_pack={"chunks": chunks},
#         numeric_verifications=[
#             {
#                 "concept": "net_income",
#                 "fiscal_year": 2023,
#                 "status": "VERIFIED",
#                 "source_chunk_id": None,
#             }
#         ],
#     )

#     canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
#     result = synthesis_node(lambda sys, user: canned)(state)

#     assert "[xbrl: net_income FY2023]" in result["answer"]
#     assert result["prose_claims"][0].cited_chunk_id == "xbrl:net_income FY2023"
    
    
    
    

# def test_propagate_trailing_citation():
#     from findocgpt.agents.synthesis import _propagate_trailing_citation
#     cid = "33:8:child:0002:0001"
#     ans = f"First fact. Second fact. Third fact. [chunk_id: {cid}]"
#     out = _propagate_trailing_citation(ans)
#     assert out.count(f"[chunk_id: {cid}]") == 3
#     assert out.startswith(f"First fact. [chunk_id: {cid}]")

# def test_trailing_uncited_stays_uncited():
#     from findocgpt.agents.synthesis import _propagate_trailing_citation
#     ans = "Cited. [chunk_id: 33:8:child:0002:0001] Dangling summary."
#     out = _propagate_trailing_citation(ans)
#     assert out.endswith("Dangling summary.")
    
# def test_best_window_prefers_numeric_table_rows():
#     from findocgpt.agents.synthesis import _best_window
#     table = (
#         "(in thousands) | 2023 | 2022\n"
#         "Net sales | $6,653,858 | $6,200,957\n"
#         "Cost of sales | 4,055,147 | 3,923,003\n"
#     )
#     prose = "Consolidated net sales description of business. " * 80
#     out = _best_window(table + prose, "consolidated net sales 2023", 600)
#     assert "6,653,858" in out
#     assert len(out) <= 700

# def test_deterministic_numeric_answer_msft():
#     from findocgpt.agents.synthesis import _deterministic_numeric_answer
#     nv = lambda c, y, v: {"concept": c, "fiscal_year": y, "status": "VERIFIED", "path_b_value": v}
#     st = {
#         "query_type": "numeric",
#         "concepts": ["revenue", "net_income"],
#         "resolved_years": [2022, 2023],
#         "numeric_verifications": [
#             nv("revenue", 2022, 198270e6), nv("revenue", 2023, 211915e6),
#             nv("net_income", 2022, 72738e6), nv("net_income", 2023, 72361e6),
#         ],
#     }
#     out = _deterministic_numeric_answer(st)
#     assert "increased by $13,645 million (+6.88%)" in out
#     assert "decreased by $377 million (-0.52%)" in out
#     assert out.count("[xbrl:") == 6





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

# def test_drift_path_builds_answer_from_report_no_llm_call():
#     def fail_if_called(*a, **k):
#         raise AssertionError("drift path must not call call_llm")

#     report = {
#         "years_compared": [2022, 2023],
#         "findings_passed": [
#             {"category": "new", "section": "Item 1A", "claim": "New AI risk added.",
#              "cited_chunk_id": "aapl:2023:1A:chunk:12"},
#         ],
#         "findings_flagged": [
#             {"category": "removed", "section": "Item 1C", "claim": "Old clause removed.",
#              "cited_chunk_id": "aapl:2022:1C:chunk:03", "citation_label": "neutral"},
#         ],
#     }
#     state = base_state(report=report, query_type="drift")

#     result = synthesis_node(fail_if_called)(state)

#     assert "New AI risk added." in result["answer"]
#     assert "[chunk_id: aapl:2023:1A:chunk:12]" in result["answer"]
#     assert "[unverified: neutral]" in result["answer"]
#     assert "aapl:2022:1C:chunk:03" in result["answer"]
#     assert result["citations"] == ["aapl:2023:1A:chunk:12", "aapl:2022:1C:chunk:03"]
#     assert result["prose_claims"] == []


# def test_drift_path_empty_findings_says_no_drift():
#     report = {
#         "years_compared": [2022, 2023],
#         "findings_passed": [],
#         "findings_flagged": [],
#     }
#     state = base_state(report=report, query_type="drift")

#     result = synthesis_node(
#         lambda *a, **k: (_ for _ in ()).throw(AssertionError())
#     )(state)

#     assert "No verified drift findings were produced" in result["answer"]
#     assert result["citations"] == []

def test_drift_without_a_report_is_explicit_partial_not_generic_qa():
    state = base_state(query_type="drift", partial_result_reason="full Item 1C was unavailable")

    result = synthesis_node(lambda *a, **k: (_ for _ in ()).throw(AssertionError()))(state)

    assert result["partial_result"] is True
    assert "Could not compare" in result["answer"]


# ---------- non-drift path ----------

def test_non_drift_path_no_evidence_sets_partial_result():
    state = base_state(evidence_pack={"chunks": []})

    result = synthesis_node(lambda *a, **k: "unused")(state)

    assert result["answer"] is None
    assert result["citations"] == []
    assert result["partial_result"] is True
    assert result["partial_result_reason"] == "no evidence retrieved"


def test_non_drift_path_calls_llm_and_extracts_valid_claims():
    chunks = [{"chunk_id": "5:7:child:0001:0000", "text": "Revenue grew 12%."}]
    state = base_state(evidence_pack={"chunks": chunks})

    canned = "Revenue grew 12% year over year. [chunk_id: 5:7:child:0001:0000]"
    result = synthesis_node(lambda sys, user: canned)(state)

    assert result["answer"] == canned
    assert result["citations"] == ["5:7:child:0001:0000"]
    assert len(result["prose_claims"]) == 1
    assert result["prose_claims"][0].cited_chunk_id == "5:7:child:0001:0000"


def test_non_drift_path_drops_claims_citing_unknown_chunk_id():
    chunks = [{"chunk_id": "5:7:child:0001:0000", "text": "Revenue grew 12%."}]
    state = base_state(evidence_pack={"chunks": chunks})

    # model hallucinates a chunk_id not in evidence_pack
    canned = "Revenue grew 12%. [chunk_id: 5:7:child:0001:0000] Margins improved. [chunk_id: 9:9:child:9999:9999]"
    result = synthesis_node(lambda sys, user: canned)(state)

    assert result["citations"] == ["5:7:child:0001:0000"]
    assert len(result["prose_claims"]) == 1


# ---------- xbrl override (Q4 fix) ----------

def test_non_drift_path_overrides_xbrl_citation_when_numeric_verification_confirms():
    chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
    state = base_state(
        evidence_pack={"chunks": chunks},
        numeric_verifications=[
            {
                "concept": "net_income",
                "fiscal_year": 2023,
                "status": "VERIFIED",
                "source_chunk_id": "5:8:child:0002:0000",
            }
        ],
    )

    canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
    result = synthesis_node(lambda sys, user: canned)(state)

    assert "[chunk_id: 5:8:child:0002:0000]" in result["answer"]
    assert "[xbrl: net_income FY2023]" not in result["answer"]
    assert result["citations"] == ["5:8:child:0002:0000"]
    assert len(result["prose_claims"]) == 1
    assert result["prose_claims"][0].cited_chunk_id == "numeric_verified:5:8:child:0002:0000"


def test_non_drift_path_leaves_xbrl_citation_when_not_verified():
    chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
    state = base_state(
        evidence_pack={"chunks": chunks},
        numeric_verifications=[
            {
                "concept": "net_income",
                "fiscal_year": 2023,
                "status": "CONFLICTING_EVIDENCE",
                "source_chunk_id": "5:8:child:0002:0000",
            }
        ],
    )

    canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
    result = synthesis_node(lambda sys, user: canned)(state)

    assert "[xbrl: net_income FY2023]" in result["answer"]
    assert result["citations"] == ["xbrl:net_income FY2023"]
    assert result["prose_claims"][0].cited_chunk_id == "xbrl:net_income FY2023"


def test_non_drift_path_leaves_xbrl_citation_when_verified_but_no_chunk_pointer():
    chunks = [{"chunk_id": "5:8:child:0002:0000", "text": "Net income was $96,995 million in fiscal 2023."}]
    state = base_state(
        evidence_pack={"chunks": chunks},
        numeric_verifications=[
            {
                "concept": "net_income",
                "fiscal_year": 2023,
                "status": "VERIFIED",
                "source_chunk_id": None,
            }
        ],
    )

    canned = "Net income was $96.995 billion for fiscal 2023 [xbrl: net_income FY2023]."
    result = synthesis_node(lambda sys, user: canned)(state)

    assert "[xbrl: net_income FY2023]" in result["answer"]
    assert result["prose_claims"][0].cited_chunk_id == "xbrl:net_income FY2023"
    
    
    
    

def test_propagate_trailing_citation():
    from findocgpt.agents.synthesis import _propagate_trailing_citation
    cid = "33:8:child:0002:0001"
    ans = f"First fact. Second fact. Third fact. [chunk_id: {cid}]"
    out = _propagate_trailing_citation(ans)
    assert out.count(f"[chunk_id: {cid}]") == 3
    assert out.startswith(f"First fact. [chunk_id: {cid}]")

def test_trailing_uncited_stays_uncited():
    from findocgpt.agents.synthesis import _propagate_trailing_citation
    ans = "Cited. [chunk_id: 33:8:child:0002:0001] Dangling summary."
    out = _propagate_trailing_citation(ans)
    assert out.endswith("Dangling summary.")
    
def test_best_window_prefers_numeric_table_rows():
    from findocgpt.agents.synthesis import _best_window
    table = (
        "(in thousands) | 2023 | 2022\n"
        "Net sales | $6,653,858 | $6,200,957\n"
        "Cost of sales | 4,055,147 | 3,923,003\n"
    )
    prose = "Consolidated net sales description of business. " * 80
    out = _best_window(table + prose, "consolidated net sales 2023", 600)
    assert "6,653,858" in out
    assert len(out) <= 700

def test_deterministic_numeric_answer_msft():
    from findocgpt.agents.synthesis import _deterministic_numeric_answer
    nv = lambda c, y, v: {"concept": c, "fiscal_year": y, "status": "VERIFIED", "path_b_value": v}
    st = {
        "query_type": "numeric",
        "concepts": ["revenue", "net_income"],
        "resolved_years": [2022, 2023],
        "numeric_verifications": [
            nv("revenue", 2022, 198270e6), nv("revenue", 2023, 211915e6),
            nv("net_income", 2022, 72738e6), nv("net_income", 2023, 72361e6),
        ],
    }
    out = _deterministic_numeric_answer(st)
    assert "increased by $13,645 million (+6.88%)" in out
    assert "decreased by $377 million (-0.52%)" in out
    assert out.count("[xbrl:") == 6
