# # v1 this is regex based version 
# """Query Decomposer node. Classifies query_type, breaks multi-hop queries
# into sub-queries, extracts candidate fiscal years from free text.
# DESIGN.md section 4 -- runs parallel to entity/year resolution, no data tools.
# """

# from __future__ import annotations

# import re
# import sys
# from findocgpt.verification.numeric_verifier import NUMERIC_CONCEPT_KEYWORDS
# from findocgpt.agents.state import FinDocState, log_trace

# _YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

# # Explicit "the user wants a year-over-year diff" phrases ONLY. Topic words
# # ("risk factor", "cybersecurity disclosure", "going concern") were removed
# # from this tuple: they name a SECTION, not an intent. A question like
# # "What does the Risk Factors section say about the IRS audit?" is a single-
# # filing lookup, but the old list routed it to drift_agent, which then
# # returned a generic "Risk-disclosure changes..." report that never answered
# # the question (gqa_019 / gqa_036 / gqa_037).
# _DRIFT_KEYWORDS = (
#     "drift",
#     "new risk",
#     "new language",
#     "compare risk",
#     "year over year",
#     "year-over-year",
#     "yoy",
# )
# _NUMERIC_KEYWORDS = (
#     "revenue",
#     "net income",
#     "eps",
#     "how much",
#     "figure",
#     "dollar amount",
#     "expense",
#     "cash flow",
#     "cash and cash equivalents",
#     "cash equivalents",
# )
# _RISK_TOPIC_TERMS = (
#     "risk",
#     "cybersecurity",
#     "disclosure",
#     "legal language",
#     "going concern",
# )
# # Word-boundary regex, not substring: the old ("chang", ...) substring list
# # matched "exchange" ("foreign exchange risk" -> drift). Bare "new" and
# # "since" were dropped for the same reason -- too common in single-filing
# # questions; the explicit phrases ("new risk", "new language") live in
# # _DRIFT_KEYWORDS.
# _CHANGE_RE = re.compile(
#     r"\b(?:chang(?:e|es|ed|ing)|differ(?:s|ed|ent|ence|ences)?|"
#     r"compar(?:e|es|ed|ing|ison)|remov(?:e|ed|es|al)|added|adds?|"
#     r"introduc(?:e|ed|es)|dropped|evolv(?:e|ed|es|ing)|versus|vs\.?)\b",
#     re.IGNORECASE,
# )

# _MULTI_WORD_CONCEPTS: dict[str, list[str]] = {
#     "interest_capitalized": [
#         "interest",
#         "capitali",
#     ],  # stem catches capitalize/capitalized/capitalizing
# }


# def _classify(query: str) -> str:
#     q = query.lower()
#     if any(k in q for k in _DRIFT_KEYWORDS):
#         return "drift"
#     has_risk_topic = any(rt in q for rt in _RISK_TOPIC_TERMS)
#     if has_risk_topic and _CHANGE_RE.search(q):
#         return "drift"
#     # risk-topic question that names two distinct years is a cross-year
#     # comparison even without an explicit change word.
#     if has_risk_topic and len(_extract_years(q)) >= 2:
#         return "drift"
#     if any(k in q for k in _NUMERIC_KEYWORDS):
#         return "numeric"
#     return "general"


# def _extract_years(query: str) -> list[int]:
#     return sorted({int(m) for m in _YEAR_RE.findall(query)})


# def _classify_concept(query: str) -> str | None:
#     """First matching concept wins — dict insertion order (revenue,
#     net_income, interest_income). UNTESTED against a query that
#     legitimately mentions two concepts at once (e.g. "revenue and net
#     income") — will silently pick revenue. Flag if that case matters;
#     not disambiguated here."""
#     q = query.lower()

#     # Check multi-word concepts FIRST (interest + capitalize -> interest_capitalized)
#     for concept, required_words in _MULTI_WORD_CONCEPTS.items():
#         if all(w in q for w in required_words):
#             return concept

#     # Then check single-phrase concepts from NUMERIC_CONCEPT_KEYWORDS
#     for concept, keywords in NUMERIC_CONCEPT_KEYWORDS.items():
#         if any(kw in q for kw in keywords):
#             return concept

#     return None


# def _decompose_drift(query: str, years: list[int]) -> list[str]:
#     if len(years) >= 2:
#         y1, y2 = years[0], years[1]
#         return [
#             f"retrieve risk-factor evidence for fiscal year {y1}",
#             f"retrieve risk-factor evidence for fiscal year {y2}",
#             f"diff risk-factor language between {y1} and {y2}",
#         ]
#     if len(years) == 1:
#         # FIX: previously said "resolve most recent two" here, implying an
#         # auto-fallback that year_resolution.py does NOT perform when a
#         # year IS stated but insufficient — that branch reports
#         # partial_result instead of guessing. Wording now matches actual
#         # behavior instead of promising a fallback that doesn't happen.
#         return [
#             f"retrieve risk-factor evidence for fiscal year {years[0]}",
#             "insufficient years stated for drift (need 2) — will not guess the second year",
#         ]
#     return [
#         "resolve most recent two fiscal years with filed 10-K",
#         "retrieve risk-factor evidence for each",
#         "diff risk-factor language between the two years",
#     ]


# def query_decomposer_node(state: FinDocState) -> FinDocState:
#     query = state["query"]
#     query_type = _classify(query)
#     years = _extract_years(query)
#     concept = _classify_concept(query) if query_type == "numeric" else None

#     if query_type == "drift":
#         sub_queries = _decompose_drift(query, years)
#     else:
#         sub_queries = [query]
        
#         # DEBUG: Why is concept None?
#     # print(f"\n{'='*80}", file=sys.stderr)
#     # print(f"DEBUG query_decomposer_node:", file=sys.stderr)
#     # print(f"  query = {query!r}", file=sys.stderr)
#     # print(f"  query.lower() = {query.lower()!r}", file=sys.stderr)
#     # print(f"  query_type = {query_type!r}", file=sys.stderr)
#     # print(f"  concept = {concept!r}", file=sys.stderr)
    
#     # Test the multi-word check manually
#     # q_lower = query.lower()
#     # for concept_name, required_words in _MULTI_WORD_CONCEPTS.items():
#     #     matches = [w in q_lower for w in required_words]
#     #     print(f"  Checking {concept_name}: required={required_words}, matches={matches}", file=sys.stderr)
    
#     print(f"{'='*80}\n", file=sys.stderr)

#     state["query_type"] = query_type  # type: ignore[typeddict-item]
#     state["sub_queries"] = sub_queries
#     state["concept"] = concept  # type: ignore[typeddict-item]
#     if years:
#         state["resolved_years"] = years

#     log_trace(
#         state,
#         "query_decomposer",
#         "query_decomposer",
#         query,
#         f"type={query_type} sub_queries={len(sub_queries)} years={years} concept={concept}",
#     )
#     return state
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
"""Query Decomposer node — LLM-based intent extraction.

Replaces the regex keyword classifier with a single LLM call that extracts:
- query_type: drift | numeric | general
- concept: the financial metric being asked about (if numeric)
- section_hint: which 10-K section most likely contains the answer
- years: fiscal years mentioned or implied
- sub_queries: decomposed retrieval queries

One LLM call here eliminates the keyword-list maintenance trap and correctly
handles ambiguous queries ("how much did X capitalize" → interest_capitalized,
not capex), year-free queries, and section-specific questions.
"""

from __future__ import annotations

import json
import re
from typing import Callable

from findocgpt.agents.state import FinDocState, log_trace

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

_DECOMPOSER_SYSTEM_PROMPT = """You are a financial query analyzer for SEC 10-K filings.

Given a user query about a company's SEC 10-K filing, extract structured intent.

Respond with ONLY a JSON object, no other text:
{
  "query_type": "general" | "numeric" | "drift",
  "concept": null | "<concept_key>",
  "section_hint": null | "<item_key>",
  "years": [],
  "search_all_years": true | false,
  "sub_queries": ["<query1>", ...]
}

Rules for query_type:
- "drift": user wants year-over-year comparison of risk disclosures, new/removed language, or changes between two fiscal years. Keywords: "compare", "changed", "new risk", "year over year", "drift", "difference between years".
- "numeric": user wants a specific financial figure, amount, or metric. Keywords: "how much", "revenue", "net income", "cash", "expense", "capitalize", "earnings", "total", "amount", "figure", any dollar amount question.
- "general": everything else — qualitative questions, descriptions, explanations, who/what/why questions about business operations, strategy, legal matters.

Rules for concept (only when query_type is "numeric", else null):
- "revenue": total revenue, net sales, total revenues
- "net_income": net income, net loss, net earnings, profit
- "interest_capitalized": capitalize, capitalized interest, interest costs capitalized — NOTE: "how much did X capitalize" in a financial context almost always means interest capitalized, not capital expenditures
- "interest_income": interest income, interest earned
- "cash_equivalents": cash and cash equivalents, cash balance, cash on hand
- "operating_cash_flow": operating cash flow, cash from operations, cash provided by operating activities
- "capital_expenditures": capex, capital expenditures, property plant and equipment spending — only use this when the query explicitly says "capital expenditures" or "capex", NOT for "capitalize"
- null: if none of the above clearly match

Rules for section_hint (the 10-K Item most likely to contain the answer):
- "1": business description, products, operations, facilities, employees, corporate governance
- "1A": risk factors
- "1C": cybersecurity
- "2": properties, facilities, real estate, construction, leases for physical locations
- "7": management discussion and analysis, results of operations, liquidity, cash flows narrative
- "8": financial statements, balance sheet, income statement, specific dollar figures, notes to financial statements
- null: if unclear or the answer could span multiple sections

Rules for years:
- Extract any 4-digit years mentioned (e.g. 2021, 2023)
- If no year is mentioned, return []

Rules for search_all_years:
- true: query has NO year stated AND asks about something that could be in any filing
  (historical agreements, facility descriptions, legal arrangements, who/what/why questions
  about company actions that happened at an unspecified point in time)
- false: query names a specific year, or asks for the most recent/current figures
  (revenue this year, latest net income, current cash balance)

Rules for sub_queries:

Rules for sub_queries:
- For "drift": return 3 sub-queries: retrieve prior year evidence, retrieve current year evidence, compare the two
- For "numeric" and "general": return [<original query>] (single element, verbatim)

Examples:
- "How much Tesla capitalize in 2021?" → query_type: numeric, concept: interest_capitalized, section_hint: "8", years: [2021]
- "Who paid for construction of Gigafactory New York?" → query_type: general, concept: null, section_hint: null, years: [], search_all_years: true
- "How much cash did Tesla have at end of 2023?" → query_type: numeric, concept: cash_equivalents, section_hint: null, years: [2023], search_all_years: false
- "What was Apple's revenue in 2023?" → query_type: numeric, concept: revenue, section_hint: "8", years: [2023], search_all_years: false
- "How much Tesla capitalize in 2021?" → query_type: numeric, concept: interest_capitalized, section_hint: null, years: [2021], search_all_years: false
- "What were Tesla's risk factors in 2022 vs 2023?" → query_type: drift, concept: null, section_hint: "1A", years: [2022, 2023]
- "What was Apple's revenue in 2023?" → query_type: numeric, concept: revenue, section_hint: "8", years: [2023]
- "How much cash did Tesla have at end of 2023?" → query_type: numeric, concept: cash_equivalents, section_hint: "8", years: [2023]
"""


def _extract_years(query: str) -> list[int]:
    return sorted({int(m) for m in _YEAR_RE.findall(query)})


def _decompose_drift(query: str, years: list[int]) -> list[str]:
    if len(years) >= 2:
        y1, y2 = years[0], years[1]
        return [
            f"retrieve risk-factor evidence for fiscal year {y1}",
            f"retrieve risk-factor evidence for fiscal year {y2}",
            f"diff risk-factor language between {y1} and {y2}",
        ]
    if len(years) == 1:
        return [
            f"retrieve risk-factor evidence for fiscal year {years[0]}",
            "insufficient years stated for drift (need 2) — will not guess the second year",
        ]
    return [
        "resolve most recent two fiscal years with filed 10-K",
        "retrieve risk-factor evidence for each",
        "diff risk-factor language between the two years",
    ]


def make_query_decomposer_node(call_llm: Callable[[str, str], str]):
    def query_decomposer_node(state: FinDocState) -> FinDocState:
        query = state["query"]

        # Fallback values used if LLM call fails or returns unparseable output
        years_fallback = _extract_years(query)
        query_type = "general"
        concept = None
        section_hint = None
        years = years_fallback
        sub_queries = [query]

        try:
            raw = call_llm(_DECOMPOSER_SYSTEM_PROMPT, query)
            cleaned = re.sub(
                r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE
            ).strip()
            data = json.loads(cleaned)

            query_type = data.get("query_type", "general")
            if query_type not in ("drift", "numeric", "general"):
                query_type = "general"

            concept = data.get("concept") or None
            section_hint = data.get("section_hint") or None

            llm_years = data.get("years") or []
            years = sorted({int(y) for y in llm_years if str(y).isdigit()}) or years_fallback

            search_all_years = bool(data.get("search_all_years", False))

            if query_type == "drift":
                sub_queries = _decompose_drift(query, years)
            else:
                llm_sub = data.get("sub_queries") or []
                sub_queries = llm_sub if llm_sub else [query]

        except Exception:
            search_all_years = False
            # Any failure — JSON parse error, LLM error, key error — falls
            # back to regex year extraction and general classification.
            # Never crash the pipeline over query decomposition.
            pass

        state["query_type"] = query_type
        state["sub_queries"] = sub_queries
        state["concept"] = concept
        state["section_hint"] = section_hint
        state["search_all_years"] = search_all_years  # type: ignore[typeddict-item]
        if years:
            state["resolved_years"] = years

        log_trace(
            state,
            "query_decomposer",
            "query_decomposer",
            query,
            f"type={query_type} concept={concept} section_hint={section_hint} years={years}",
        )
        return state

    return query_decomposer_node







