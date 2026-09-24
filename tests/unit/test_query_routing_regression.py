"""tests/unit/test_query_routing_regression.py

Regression cases from e2e_results.jsonl: single-filing lookups that the old
keyword list sent to drift_agent, which answered with an unrelated
"Risk-disclosure changes..." template.
"""
import pytest
from findocgpt.agents.query_decomposer import _classify
from findocgpt.agents.synthesis import _extract_claims


@pytest.mark.parametrize("q", [
    "How does Tesla's risk factors section describe risks related to protecting customer personal information?",
    "What does Microsoft's Risk Factors section say about its ongoing IRS audit for prior tax years?",
    "What did Microsoft's Risk Factors section discuss about the Solorigate/Nobelium cyberattacks and customer notification commitments?",
    "How does Tesla describe risks related to nation-state and supply chain cyberattacks in its systems?",
    "What foreign exchange risk does Apple disclose?",   # "exchange" contains "chang"
])
def test_single_filing_risk_lookups_are_not_drift(q):
    assert _classify(q) != "drift"


@pytest.mark.parametrize("q", [
    "What new risk factors did Apple add in FY2023 compared to FY2022?",
    "How did Tesla's cybersecurity disclosures change between 2022 and 2023?",
    "Which risk factors were removed from Microsoft's 10-K in FY2023?",
    "Apple risk factors 2022 vs 2023",
    "Any YoY drift in Tesla going concern language?",
    "Tesla risk factors in 2022 and 2023",              # two years + risk topic
])
def test_real_drift_queries_still_drift(q):
    assert _classify(q) == "drift"


@pytest.mark.parametrize("text,expected", [
    ("Transfer pricing. [4:1A:child:0004:0000]", ["4:1A:child:0004:0000"]),          # bare (gqa_001)
    ("Sells online [chunk_id: 6:1:child:0001:0000].", ["6:1:child:0001:0000"]),
    ("Net income $99,803M【1:8:child:0000:0004】", ["1:8:child:0000:0004"]),
    ("X【chunk_id: 2:7:child:0000:0000】.", ["2:7:child:0000:0000"]),                 # old CJK-prefix bug
    ("Net income $96.995B [xbrl: net_income FY2023].", ["xbrl:net_income FY2023"]),
    ("Invented [chunk_id: banana].", []),
])
def test_citation_extraction_all_bracket_styles(text, expected):
    assert [c.cited_chunk_id for c in _extract_claims(text)] == expected
