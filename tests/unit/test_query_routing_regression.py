"""Decomposer guards (fake LLM) + citation extraction. Routing QUALITY is
checked live against the endpoint, not here."""
import json

import pytest

from findocgpt.agents.query_decomposer import make_query_decomposer_node
from findocgpt.agents.state import new_state
from findocgpt.agents.synthesis import _extract_claims


def run(query, payload):
    node = make_query_decomposer_node(lambda s, u: json.dumps(payload))
    return node(new_state(query))


def test_drift_without_two_comparison_entries_becomes_general_1a():
    st = run("q", {"query_type": "drift", "comparison": [], "years": [2023], "sub_queries": ["q"]})
    assert st["query_type"] == "general"
    assert st["section_hint"] == "1A"


def test_drift_with_two_comparison_entries_stays_drift():
    st = run(
        "Tesla risk factors 2022 vs 2023",
        {"query_type": "drift", "comparison": ["FY2022", "FY2023"], "years": [2022, 2023]},
    )
    assert st["query_type"] == "drift"
    assert st["year_kind"] == "fiscal"
    assert len(st["sub_queries"]) == 3


def test_unparseable_llm_output_falls_back_to_general():
    node = make_query_decomposer_node(lambda s, u: "not json")
    st = node(new_state("What foreign exchange risk does Apple disclose?"))
    assert st["query_type"] == "general"


@pytest.mark.parametrize("text,expected", [
    ("Transfer pricing. [4:1A:child:0004:0000]", ["4:1A:child:0004:0000"]),
    ("Sells online [chunk_id: 6:1:child:0001:0000].", ["6:1:child:0001:0000"]),
    ("Net income $99,803M【1:8:child:0000:0004】", ["1:8:child:0000:0004"]),
    ("X【chunk_id: 2:7:child:0000:0000】.", ["2:7:child:0000:0000"]),
    ("Net income $96.995B [xbrl: net_income FY2023].", ["xbrl:net_income FY2023"]),
    ("Invented [chunk_id: banana].", []),
])
def test_citation_extraction_all_bracket_styles(text, expected):
    assert [c.cited_chunk_id for c in _extract_claims(text)] == expected