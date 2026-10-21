"""Query decomposer tests. LLM injected as a fake, no network, no mocks lib.

The decomposer calls call_llm(system_prompt, query) -> JSON string.
year_kind is computed by regex (_classify_year_kind), never by the LLM.
"""

from __future__ import annotations

import json

import pytest

from findocgpt.agents.query_decomposer import (
    _classify_year_kind,
    make_query_decomposer_node,
)
from findocgpt.agents.state import new_state


def _fake_llm(payload):
    """payload: dict (serialized to JSON) or raw str (returned as-is)."""
    def call(system_prompt: str, query: str) -> str:
        return payload if isinstance(payload, str) else json.dumps(payload)
    return call


def _run(query: str, payload):
    node = make_query_decomposer_node(_fake_llm(payload))
    return node(new_state(query))


def _raising_llm(system_prompt: str, query: str) -> str:
    raise RuntimeError("llm down")


# ---------- classification via LLM output ----------

def test_drift_classifies_as_drift():
    q = "how did Apple's cybersecurity risk language change between 2022 and 2023"
    r = _run(q, {"query_type": "drift", "years": [2022, 2023],
             "comparison": ["FY2022", "FY2023"]})

    assert r["query_type"] == "drift"
    assert r["resolved_years"] == [2022, 2023]
    assert len(r["sub_queries"]) == 3


def test_numeric_classifies_as_numeric():
    q = "what was Tesla's revenue in 2023"
    r = _run(q, {"query_type": "numeric", "concept": "revenue",
                 "years": [2023], "sub_queries": [q]})

    assert r["query_type"] == "numeric"
    assert r["concept"] == "revenue"
    assert r["sub_queries"] == [q]


def test_general_classifies_as_general():
    q = "tell me about the company's headquarters"
    r = _run(q, {"query_type": "general", "years": [], "sub_queries": [q]})

    assert r["query_type"] == "general"
    assert r["sub_queries"] == [q]


def test_invalid_query_type_from_llm_falls_back_to_general():
    r = _run("q", {"query_type": "banana", "years": []})
    assert r["query_type"] == "general"


# ---------- drift sub-query behavior ----------

def test_drift_no_years_still_produces_subqueries():
    r = _run("how did risk factors change year over year",
         {"query_type": "drift", "years": [],
          "comparison": ["latest", "prior"]})

    assert r["query_type"] == "drift"
    assert "resolved_years" not in r or r["resolved_years"] == []
    assert len(r["sub_queries"]) == 3
    assert "most recent two" in r["sub_queries"][0]


def test_drift_one_year_gives_honest_insufficient_message():
    r = _run("how did risk language change since 2023",
         {"query_type": "drift", "years": [2023],
          "comparison": ["FY2023", "latest"]})

    assert r["query_type"] == "drift"
    assert len(r["sub_queries"]) == 2
    assert "insufficient" in r["sub_queries"][1].lower()


# ---------- years ----------

def test_years_taken_from_llm_sorted_deduped():
    r = _run("compare fiscal 2021 10-K against fiscal 2023 10-K, revenue too",
             {"query_type": "general", "years": [2023, 2021, 2021]})

    assert r["resolved_years"] == [2021, 2023]


# ---------- fallback paths (LLM broken) ----------

def test_llm_exception_falls_back_to_regex_years_and_general():
    node = make_query_decomposer_node(_raising_llm)
    r = node(new_state("compare 2021 and 2023 revenue"))

    assert r["query_type"] == "general"
    assert r["resolved_years"] == [2021, 2023]
    assert r["sub_queries"] == ["compare 2021 and 2023 revenue"]


def test_unparseable_json_falls_back():
    r = _run("NVDA 2022 revenue", "this is not json")

    assert r["query_type"] == "general"
    assert r["resolved_years"] == [2022]


def test_json_in_code_fence_is_parsed():
    fenced = '```json\n{"query_type": "numeric", "years": [2023]}\n```'
    r = _run("Tesla revenue 2023", fenced)

    assert r["query_type"] == "numeric"


# ---------- year_kind written to state ----------

def test_year_kind_calendar_set_in_state_for_nvda_green500():
    q = "How many of NVIDIA's systems were among the top 30 on the November 2022 Green500 list?"
    r = _run(q, {"query_type": "general", "years": [2022], "sub_queries": [q]})

    assert r["year_kind"] == "calendar"
    assert r["resolved_years"] == [2022]


def test_year_kind_set_even_when_llm_fails():
    """year_kind must be outside the try block."""
    node = make_query_decomposer_node(_raising_llm)
    r = node(new_state("What happened in November 2022?"))

    assert r["year_kind"] == "calendar"


def test_year_kind_ignores_llm_opinion():
    """LLM cannot override the regex classification."""
    r = _run("NVDA 2022 revenue",
             {"query_type": "numeric", "years": [2022], "year_kind": "calendar"})

    assert r["year_kind"] == "fiscal"


# ---------- trace ----------

def test_trace_logged():
    r = _run("what was Tesla revenue in 2023",
             {"query_type": "numeric", "years": [2023]})

    assert len(r["agent_trace"]) == 1
    assert r["agent_trace"][0]["step"] == "query_decomposer"
    assert "year_kind=" in r["agent_trace"][0]["output_summary"]


# ---------- pure classifier ----------

@pytest.mark.parametrize(
    "query, qtype, expected",
    [
        ("How many NVIDIA systems were in the top 30 on the November 2022 Green500 list?", "general", "calendar"),
        ("NVDA 2022 revenue", "numeric", "fiscal"),
        ("NVDA fiscal 2023 revenue", "numeric", "fiscal"),
        ("NVDA FY2023 revenue", "numeric", "fiscal"),
        ("fiscal year ended January 2023 net income", "numeric", "fiscal"),   # fiscal beats month
        ("FY2022 vs November 2022 supercomputer ranking", "general", "fiscal"),
        ("cash as of December 31, 2022", "numeric", "calendar"),              # known: widens, harmless
        ("calendar year 2022 shipments", "general", "calendar"),
        ("risk changes between 2021 and 2022", "drift", "fiscal"),
        ("what is the company's strategy", "general", "fiscal"),
        ("the company may 2022 expand", "general", "calendar"),               # KNOWN false positive, see note
    ],
)
def test_classify_year_kind(query, qtype, expected):
    assert _classify_year_kind(query, qtype) == expected

def test_general_multi_fact_sub_queries_kept_and_shared_hint_dropped():
    r = _run("fact A and fact B",
             {"query_type": "general", "years": [2022, 2023],
              "search_hint": "kw1, kw2",
              "sub_queries": ["fact A?", "fact B?"]})
    assert r["sub_queries"] == ["fact A?", "fact B?"]
    assert r["search_hint"] is None


def test_general_single_sub_query_keeps_hint():
    r = _run("q", {"query_type": "general", "years": [],
                   "search_hint": "kw1, kw2", "sub_queries": ["q"]})
    assert r["search_hint"] == "kw1, kw2"


def test_sub_queries_capped_at_three():
    r = _run("q", {"query_type": "general",
                   "sub_queries": ["a", "b", "c", "d", "e"]})
    assert len(r["sub_queries"]) == 3

def test_drift_without_comparison_is_downgraded_to_general():
    r = _run("risk language", {"query_type": "drift", "years": [2022, 2023]})
    assert r["query_type"] == "general"
    assert r["section_hint"] == "1A"

def test_multi_fact_each_sub_query_gets_its_own_hint():
    r = _run("fact A and fact B",
             {"query_type": "general", "years": [],
              "sub_queries": ["fact A?", "fact B?"],
              "sub_query_hints": ["kw a1, kw a2", "kw b1"]})
    assert r["sub_queries"] == ["fact A?. kw a1, kw a2", "fact B?. kw b1"]
    assert r["search_hint"] is None


def test_multi_fact_missing_hints_leave_sub_queries_unchanged():
    r = _run("fact A and fact B",
             {"query_type": "general", "years": [],
              "sub_queries": ["fact A?", "fact B?"]})
    assert r["sub_queries"] == ["fact A?", "fact B?"]
    
def test_multi_fact_sub_query_years_parsed_per_sub_query():
    r = _run("a in 2022 and b in 2023",
             {"query_type": "general", "years": [2022, 2023],
              "sub_queries": ["a?", "b?"],
              "sub_query_years": [[2022], [2023]]})
    assert r["sub_query_years"] == [[2022], [2023]]


def test_sub_query_years_malformed_defaults_to_empty():
    r = _run("q", {"query_type": "general", "sub_queries": ["a?", "b?"],
                   "sub_query_years": [2022, "x"]})
    assert r["sub_query_years"] == [[], []]