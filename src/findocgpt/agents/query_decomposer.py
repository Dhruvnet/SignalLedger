# v2
"""Query Decomposer node. Classifies query_type, breaks multi-hop queries
into sub-queries, extracts candidate fiscal years from free text.
DESIGN.md section 4 -- runs parallel to entity/year resolution, no data tools.
"""

from __future__ import annotations

import re
import sys
from findocgpt.verification.numeric_verifier import NUMERIC_CONCEPT_KEYWORDS
from findocgpt.agents.state import FinDocState, log_trace

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

# Explicit "the user wants a year-over-year diff" phrases ONLY. Topic words
# ("risk factor", "cybersecurity disclosure", "going concern") were removed
# from this tuple: they name a SECTION, not an intent. A question like
# "What does the Risk Factors section say about the IRS audit?" is a single-
# filing lookup, but the old list routed it to drift_agent, which then
# returned a generic "Risk-disclosure changes..." report that never answered
# the question (gqa_019 / gqa_036 / gqa_037).
_DRIFT_KEYWORDS = (
    "drift",
    "new risk",
    "new language",
    "compare risk",
    "year over year",
    "year-over-year",
    "yoy",
)
_NUMERIC_KEYWORDS = (
    "revenue",
    "net income",
    "eps",
    "how much",
    "figure",
    "dollar amount",
    "expense",
    "cash flow",
    "cash and cash equivalents",
    "cash equivalents",
)
_RISK_TOPIC_TERMS = (
    "risk",
    "cybersecurity",
    "disclosure",
    "legal language",
    "going concern",
)
# Word-boundary regex, not substring: the old ("chang", ...) substring list
# matched "exchange" ("foreign exchange risk" -> drift). Bare "new" and
# "since" were dropped for the same reason -- too common in single-filing
# questions; the explicit phrases ("new risk", "new language") live in
# _DRIFT_KEYWORDS.
_CHANGE_RE = re.compile(
    r"\b(?:chang(?:e|es|ed|ing)|differ(?:s|ed|ent|ence|ences)?|"
    r"compar(?:e|es|ed|ing|ison)|remov(?:e|ed|es|al)|added|adds?|"
    r"introduc(?:e|ed|es)|dropped|evolv(?:e|ed|es|ing)|versus|vs\.?)\b",
    re.IGNORECASE,
)

_MULTI_WORD_CONCEPTS: dict[str, list[str]] = {
    "interest_capitalized": [
        "interest",
        "capitali",
    ],  # stem catches capitalize/capitalized/capitalizing
}


def _classify(query: str) -> str:
    q = query.lower()
    if any(k in q for k in _DRIFT_KEYWORDS):
        return "drift"
    has_risk_topic = any(rt in q for rt in _RISK_TOPIC_TERMS)
    if has_risk_topic and _CHANGE_RE.search(q):
        return "drift"
    # risk-topic question that names two distinct years is a cross-year
    # comparison even without an explicit change word.
    if has_risk_topic and len(_extract_years(q)) >= 2:
        return "drift"
    if any(k in q for k in _NUMERIC_KEYWORDS):
        return "numeric"
    return "general"


def _extract_years(query: str) -> list[int]:
    return sorted({int(m) for m in _YEAR_RE.findall(query)})


def _classify_concept(query: str) -> str | None:
    """First matching concept wins — dict insertion order (revenue,
    net_income, interest_income). UNTESTED against a query that
    legitimately mentions two concepts at once (e.g. "revenue and net
    income") — will silently pick revenue. Flag if that case matters;
    not disambiguated here."""
    q = query.lower()

    # Check multi-word concepts FIRST (interest + capitalize -> interest_capitalized)
    for concept, required_words in _MULTI_WORD_CONCEPTS.items():
        if all(w in q for w in required_words):
            return concept

    # Then check single-phrase concepts from NUMERIC_CONCEPT_KEYWORDS
    for concept, keywords in NUMERIC_CONCEPT_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return concept

    return None


def _decompose_drift(query: str, years: list[int]) -> list[str]:
    if len(years) >= 2:
        y1, y2 = years[0], years[1]
        return [
            f"retrieve risk-factor evidence for fiscal year {y1}",
            f"retrieve risk-factor evidence for fiscal year {y2}",
            f"diff risk-factor language between {y1} and {y2}",
        ]
    if len(years) == 1:
        # FIX: previously said "resolve most recent two" here, implying an
        # auto-fallback that year_resolution.py does NOT perform when a
        # year IS stated but insufficient — that branch reports
        # partial_result instead of guessing. Wording now matches actual
        # behavior instead of promising a fallback that doesn't happen.
        return [
            f"retrieve risk-factor evidence for fiscal year {years[0]}",
            "insufficient years stated for drift (need 2) — will not guess the second year",
        ]
    return [
        "resolve most recent two fiscal years with filed 10-K",
        "retrieve risk-factor evidence for each",
        "diff risk-factor language between the two years",
    ]


def query_decomposer_node(state: FinDocState) -> FinDocState:
    query = state["query"]
    query_type = _classify(query)
    years = _extract_years(query)
    concept = _classify_concept(query) if query_type == "numeric" else None

    if query_type == "drift":
        sub_queries = _decompose_drift(query, years)
    else:
        sub_queries = [query]
        
        # DEBUG: Why is concept None?
    # print(f"\n{'='*80}", file=sys.stderr)
    # print(f"DEBUG query_decomposer_node:", file=sys.stderr)
    # print(f"  query = {query!r}", file=sys.stderr)
    # print(f"  query.lower() = {query.lower()!r}", file=sys.stderr)
    # print(f"  query_type = {query_type!r}", file=sys.stderr)
    # print(f"  concept = {concept!r}", file=sys.stderr)
    
    # Test the multi-word check manually
    # q_lower = query.lower()
    # for concept_name, required_words in _MULTI_WORD_CONCEPTS.items():
    #     matches = [w in q_lower for w in required_words]
    #     print(f"  Checking {concept_name}: required={required_words}, matches={matches}", file=sys.stderr)
    
    print(f"{'='*80}\n", file=sys.stderr)

    state["query_type"] = query_type  # type: ignore[typeddict-item]
    state["sub_queries"] = sub_queries
    state["concept"] = concept  # type: ignore[typeddict-item]
    if years:
        state["resolved_years"] = years

    log_trace(
        state,
        "query_decomposer",
        "query_decomposer",
        query,
        f"type={query_type} sub_queries={len(sub_queries)} years={years} concept={concept}",
    )
    return state
