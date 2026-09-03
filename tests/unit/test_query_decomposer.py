"""Pure function, no mocks needed."""

from __future__ import annotations

from findocgpt.agents.query_decomposer import query_decomposer_node
from findocgpt.agents.state import new_state


def test_drift_keyword_classifies_as_drift():
    state = new_state(
        "how did Apple's cybersecurity risk language change between 2022 and 2023"
    )
    result = query_decomposer_node(state)

    assert result["query_type"] == "drift"
    assert result["resolved_years"] == [2022, 2023]
    assert len(result["sub_queries"]) == 3


def test_numeric_keyword_classifies_as_numeric():
    state = new_state("what was Tesla's revenue in 2023")
    result = query_decomposer_node(state)

    assert result["query_type"] == "numeric"
    assert result["sub_queries"] == [state["query"]]


def test_unmatched_query_classifies_as_general():
    state = new_state("tell me about the company's headquarters")
    result = query_decomposer_node(state)

    assert result["query_type"] == "general"
    assert result["sub_queries"] == [state["query"]]


def test_drift_query_with_no_years_still_produces_subqueries():
    state = new_state("how did risk factors change year over year")
    result = query_decomposer_node(state)

    assert result["query_type"] == "drift"
    assert result["resolved_years"] == []
    assert len(result["sub_queries"]) == 3
    assert "most recent two" in result["sub_queries"][0]


def test_drift_query_with_one_year_only_still_defaults():
    # CHANGED: no longer claims "most recent two" for the 1-year case —
    # that wording was a lie about actual behavior (see year_resolution.py
    # fix). Now asserts the honest message instead.
    state = new_state("how did risk language change since 2023")
    result = query_decomposer_node(state)

    assert result["query_type"] == "drift"
    assert len(result["sub_queries"]) == 2
    assert "insufficient" in result["sub_queries"][1].lower()


def test_years_extracted_correctly_from_mixed_text():
    state = new_state("compare fiscal 2021 10-K against fiscal 2023 10-K, revenue too")
    result = query_decomposer_node(state)

    assert result["resolved_years"] == [2021, 2023]


def test_trace_logged():
    state = new_state("what was Tesla revenue in 2023")
    result = query_decomposer_node(state)

    assert len(result["agent_trace"]) == 1
    assert result["agent_trace"][0]["step"] == "query_decomposer"
