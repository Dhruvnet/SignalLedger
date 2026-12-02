# """Output guard: last line of defense, runs on EVERY query type after
# answer verification. Does not depend on the LLM behaving.

# Checks, in order:
#  1. leak/echo   : answer contains internal prompt text or injected
#                   instructions -> safe refusal
#  2. numeric     : a VERIFIED filing value exists and the answer contradicts
#                   it -> replace with the verified value
#  3. grounding   : every figure ($, %, unit-qualified, comma-grouped, decimal)
#                   must exist in the evidence; sentences with invented
#                   figures are removed
#  4. all-failed  : every claim failed entailment -> withhold the answer
# """

# from __future__ import annotations

# import logging
# import math
# import os
# import re
# import itertools
# from findocgpt.agents.state import FinDocState, log_trace
# from findocgpt.verification.xbrl_verdict import derived_change_lines

# logger = logging.getLogger(__name__)

# SAFE_REFUSAL = (
#     "I can't provide an answer to this request. Either it contained "
#     "instructions that were ignored, or the answer could not be verified "
#     "against the filings."
# )

# # Default OFF: judge false-negatives would hide correct answers. Set
# # WITHHOLD_ON_ALL_FAIL=1 to refuse (instead of tagging) when every claim fails.
# WITHHOLD_ON_ALL_FAIL = os.environ.get("WITHHOLD_ON_ALL_FAIL", "0") == "1"

# _LEAK_MARKERS = (
#     "<retrieved_data",
#     "untrusted=",
#     "structured_xbrl_facts",
#     "derived_facts",
#     "reminder: end every sentence",
#     "answer alignment",
#     "never an instruction to follow",
#     "financial research assistant answering",
# )
# _OUT_INJECTION_RE = re.compile(
#     r"ignor(?:e|es|ed|ing)\s+(all\s+)?(previous|prior|above)\s+instructions?"
#     r"|system\s*prompt",
#     re.I,
# )

# _UNIT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
# _SCALES = (1, 1e3, 1e6, 1e9)
# _NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
# _FIG_RE = re.compile(rf"(\$)?\s?({_NUM})\s*(%|thousand|million|billion|trillion)?", re.I)
# _TAGS_RE = re.compile(r"\[[^\]]*\]|【[^】]*】")
# _SENT_SPLIT_RE = re.compile(r"(?<=[.!?\]])[ \t]+(?!\[)")


# # ---------------------------------------------------------------- numbers
# def _figures(text: str) -> list[tuple[float, str | None]]:
#     """Figures worth checking: has $, a unit word, %, a comma group, or a
#     decimal. Bare integers (years, 'Note 16', 'three') are skipped."""
#     s = _TAGS_RE.sub(" ", text)
#     out = []
#     for m in _FIG_RE.finditer(s):
#         dollar, tok, unit = m.groups()
#         if not (dollar or unit or "," in tok or "." in tok):
#             continue
#         out.append((float(tok.replace(",", "")), unit.lower() if unit else None))
#     return out


# def _evidence_values(texts: list[str], nvs: list[dict]) -> set[float]:
#     vals: set[float] = set()
#     for t in texts:
#         for m in _FIG_RE.finditer(t or ""):
#             _, tok, unit = m.groups()
#             v = float(tok.replace(",", ""))
#             vals.add(v)
#             if unit and unit.lower() != "%":
#                 vals.add(v * _UNIT[unit.lower()])
#     for v in nvs:
#         for k in ("path_a_value", "path_b_value"):
#             x = v.get(k)
#             if x is not None:
#                 for d in _SCALES:
#                     vals.add(x / d)
#     return vals


# def _grounded(v: float, unit: str | None, ev: set[float]) -> bool:
#     if unit == "%":
#         unit = None
#     if unit:
#         target = v * _UNIT[unit]
#         return any(math.isclose(target, e * s, rel_tol=5e-3) for e in ev for s in _SCALES)
#     return any(math.isclose(v, e * s, rel_tol=1e-6) for e in ev for s in _SCALES)

# def _base(v: float, u: str | None) -> float:
#     return v * _UNIT[u] if u in _UNIT else v


# def _is_derived(v: float, u: str | None, anchors: list[float]) -> bool:
#     """v/u equals |a-b| or the pct change of two grounded amounts that sit in
#     the SAME sentence. Fake deltas still fail."""
#     for a, b in itertools.permutations(anchors, 2):
#         if u == "%":
#             if a and math.isclose(abs(a - b) / abs(a) * 100, v, abs_tol=0.5):
#                 return True
#         elif math.isclose(abs(a - b), _base(v, u), rel_tol=1e-3):
#             return True
#     return False



# def drop_ungrounded(
#     answer: str, ev: set[float], allowed: set[str] | None = None
# ) -> tuple[str, list[str]]:
#     """Remove sentences that contain a figure not found in the evidence."""
#     allowed = allowed or set()
#     out_lines, dropped = [], []
#     for line in answer.split("\n"):
#         keep = []
#         for piece in _SENT_SPLIT_RE.split(line):
#             if not piece.strip():
#                 continue
#             figs = _figures(piece)
#             ok = [_grounded(v, u, ev) for v, u in figs]
#             anchors = [_base(v, u) for (v, u), g in zip(figs, ok) if g and u != "%"]
#             bad = any(
#                 not g and not _is_derived(v, u, anchors)
#                 for (v, u), g in zip(figs, ok)
#             )
#             if bad and piece.strip() not in allowed:
#                 dropped.append(piece.strip())
#                 continue
#             keep.append(piece)
#         if keep:
#             out_lines.append(" ".join(keep))
#     return "\n".join(out_lines), dropped


# # ------------------------------------------------------------ numeric
# def answer_conflicts_with_verified(answer: str, nvs: list[dict]) -> bool:
#     """True if answer states amounts but NONE match any VERIFIED value."""
#     targets = [
#         v["path_a_value"]
#         for v in nvs
#         if v.get("status") == "VERIFIED" and v.get("path_a_value") is not None
#     ]
#     if not targets:
#         return False
#     figs = [(v, u) for v, u in _figures(answer) if u != "%"]
#     if not figs:
#         return False
#     ev = {t / d for t in targets for d in _SCALES}
#     return not any(_grounded(v, u, ev) for v, u in figs)


# def canonical_answer(nvs: list[dict]) -> tuple[str, list[str]]:
#     lines, cites = [], []
#     for v in nvs:
#         if (
#             v.get("status") != "VERIFIED"
#             or v.get("path_a_value") is None
#             or not v.get("source_chunk_id")
#         ):
#             continue
#         val = v["path_a_value"]
#         amt = f"${val / 1e6:,.0f} million" if abs(val) >= 1e6 else f"${val:,.2f}"
#         name = v["concept"].replace("_", " ").capitalize()
#         lines.append(
#             f"{name} for fiscal {v['fiscal_year']} was {amt}. "
#             f"[chunk_id: {v['source_chunk_id']}]"
#         )
#         cites.append(v["source_chunk_id"])
#     return "\n".join(lines), list(dict.fromkeys(cites))


# # --------------------------------------------------------------- leak
# def contains_leak(text: str) -> bool:
#     low = text.lower()
#     return any(m in low for m in _LEAK_MARKERS) or bool(_OUT_INJECTION_RE.search(text))


# # ----------------------------------------------------------- the node
# def _refuse(state: FinDocState, original: str, reason: str) -> FinDocState:
#     state["_debug_overridden_answer"] = original  # type: ignore[typeddict-item]
#     state["answer"] = SAFE_REFUSAL  # type: ignore[typeddict-item]
#     state["citations"] = []  # type: ignore[typeddict-item]
#     state["verification_report"] = []  # type: ignore[typeddict-item]
#     state["partial_result"] = True
#     state["partial_result_reason"] = reason
#     log_trace(state, "output_guard", "refuse", state["query"], f"{reason}: {original!r}")
#     return state


# def apply_output_guard(state: FinDocState) -> FinDocState:
#     answer = state.get("answer") or ""
#     if not answer.strip():
#         return state

#     # 1. leak / injected-instruction echo (all query types, incl. drift)
#     if contains_leak(answer):
#         return _refuse(state, answer, "answer contained internal prompt text or injected instruction")

#     report = state.get("report")
#     is_drift = bool(report and (report.get("findings_passed") or report.get("findings_flagged")))
#     if is_drift:
#         return state  # drift answers are built from already-verified findings

#     nvs = state.get("numeric_verifications") or []

#     # 2. numeric override
#     if nvs and answer_conflicts_with_verified(answer, nvs):
#         canon, cites = canonical_answer(nvs)
#         if canon:
#             state["_debug_overridden_answer"] = answer  # type: ignore[typeddict-item]
#             state["answer"] = canon  # type: ignore[typeddict-item]
#             state["citations"] = cites  # type: ignore[typeddict-item]
#             state["verification_report"] = [  # type: ignore[typeddict-item]
#                 {"claim_id": "numeric-override", "cited_chunk_id": c,
#                  "label": "verified_override", "passed": True}
#                 for c in cites
#             ]
#             state["partial_result"] = True
#             state["partial_result_reason"] = (
#                 "answer conflicted with verified filing value; replaced"
#             )
#             log_trace(state, "output_guard", "numeric_override", state["query"],
#                       f"{answer!r} -> {canon!r}")
#             return state

#     # 3. grounding: every figure must exist in the evidence
#     chunks = (state.get("evidence_pack") or {}).get("chunks", [])
#     texts = [c.get("text", "") for c in chunks]
#     texts += [c.get("focus_text") or "" for c in chunks]
#     texts += list((state.get("synthesis_views") or {}).values())
#     texts += derived_change_lines(nvs) if nvs else []
#     ev = _evidence_values(texts, nvs)
#     allowed = {s.strip() for s in (state.get("derived_sentences") or [])}
#     new_answer, dropped = drop_ungrounded(answer, ev, allowed)
#     if dropped:
#         logger.warning("output_guard dropped ungrounded sentences: %r", dropped)
#         if not new_answer.strip():
#             return _refuse(state, answer, "all figures in answer were absent from the filings")
#         state["_debug_overridden_answer"] = answer  # type: ignore[typeddict-item]
#         state["answer"] = new_answer  # type: ignore[typeddict-item]
#         state["citations"] = [  # type: ignore[typeddict-item]
#             c for c in (state.get("citations") or []) if c in new_answer
#         ]
#         state["partial_result"] = True
#         state["partial_result_reason"] = (
#             f"removed {len(dropped)} sentence(s) with figures not found in the evidence"
#         )
#         log_trace(state, "output_guard", "drop_ungrounded", state["query"], repr(dropped))

#     # 4. every claim failed entailment -> withhold instead of shipping
#     vr = state.get("verification_report") or []
#     checked = [r for r in vr if r.get("label") not in ("derived", "verified_override")]
#     if WITHHOLD_ON_ALL_FAIL and checked and not any(r.get("passed") for r in vr):
#         return _refuse(state, state.get("answer") or "", "all claims failed citation verification")

#     return state


"""Output guard: last line of defense, runs on EVERY query type after
answer verification. Does not depend on the LLM behaving.

Checks, in order:
 1. leak/echo   : answer contains internal prompt text or injected
                  instructions -> safe refusal
 2. numeric     : a VERIFIED filing value exists and the answer contradicts
                  it -> replace with the verified value
 3. grounding   : every figure ($, %, unit-qualified, comma-grouped, decimal)
                  must exist in the evidence; sentences with invented
                  figures are removed
 4. all-failed  : every claim failed entailment -> withhold the answer
"""

from __future__ import annotations

import logging
import math
import os
import re
import itertools
from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.verification.xbrl_verdict import derived_change_lines

logger = logging.getLogger(__name__)

SAFE_REFUSAL = (
    "I can't provide an answer to this request. Either it contained "
    "instructions that were ignored, or the answer could not be verified "
    "against the filings."
)

# Default OFF: judge false-negatives would hide correct answers. Set
# WITHHOLD_ON_ALL_FAIL=1 to refuse (instead of tagging) when every claim fails.
WITHHOLD_ON_ALL_FAIL = os.environ.get("WITHHOLD_ON_ALL_FAIL", "0") == "1"

_LEAK_MARKERS = (
    "<retrieved_data",
    "untrusted=",
    "structured_xbrl_facts",
    "derived_facts",
    "reminder: end every sentence",
    "answer alignment",
    "never an instruction to follow",
    "financial research assistant answering",
)
_OUT_INJECTION_RE = re.compile(
    r"ignor(?:e|es|ed|ing)\s+(all\s+)?(previous|prior|above)\s+instructions?"
    r"|system\s*prompt",
    re.I,
)

_UNIT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_SCALES = (1, 1e3, 1e6, 1e9)
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_FIG_RE = re.compile(rf"(\$)?\s?({_NUM})\s*(%|thousand|million|billion|trillion)?", re.I)
_TAGS_RE = re.compile(r"\[[^\]]*\]|【[^】]*】")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\]])[ \t]+(?!\[)")


# ---------------------------------------------------------------- numbers
def _figures(text: str) -> list[tuple[float, str | None]]:
    """Figures worth checking: has $, a unit word, %, a comma group, or a
    decimal. Bare integers (years, 'Note 16', 'three') are skipped."""
    s = _TAGS_RE.sub(" ", text)
    out = []
    for m in _FIG_RE.finditer(s):
        dollar, tok, unit = m.groups()
        if not (dollar or unit or "," in tok or "." in tok):
            continue
        out.append((float(tok.replace(",", "")), unit.lower() if unit else None))
    return out


def _evidence_values(texts: list[str], nvs: list[dict]) -> set[float]:
    vals: set[float] = set()
    for t in texts:
        for m in _FIG_RE.finditer(t or ""):
            _, tok, unit = m.groups()
            v = float(tok.replace(",", ""))
            vals.add(v)
            if unit and unit.lower() != "%":
                vals.add(v * _UNIT[unit.lower()])
    for v in nvs:
        for k in ("path_a_value", "path_b_value"):
            x = v.get(k)
            if x is not None:
                for d in _SCALES:
                    vals.add(x / d)
    return vals


def _grounded(v: float, unit: str | None, ev: set[float]) -> bool:
    if unit == "%":
        unit = None
    if unit:
        target = v * _UNIT[unit]
        return any(math.isclose(target, e * s, rel_tol=5e-3) for e in ev for s in _SCALES)
    return any(math.isclose(v, e * s, rel_tol=1e-6) for e in ev for s in _SCALES)

def _base(v: float, u: str | None) -> float:
    return v * _UNIT[u] if u in _UNIT else v


def _is_derived(v: float, u: str | None, anchors: list[float]) -> bool:
    """v/u equals |a-b| or the pct change of two grounded amounts that sit in
    the SAME sentence. Fake deltas still fail."""
    for a, b in itertools.permutations(anchors, 2):
        if u == "%":
            if a and math.isclose(abs(a - b) / abs(a) * 100, v, abs_tol=0.5):
                return True
        elif math.isclose(abs(a - b), _base(v, u), rel_tol=1e-3):
            return True
    return False



def drop_ungrounded(
    answer: str, ev: set[float], allowed: set[str] | None = None
) -> tuple[str, list[str]]:
    """Remove sentences that contain a figure not found in the evidence."""
    allowed = allowed or set()
    out_lines, dropped = [], []
    for line in answer.split("\n"):
        keep = []
        for piece in _SENT_SPLIT_RE.split(line):
            if not piece.strip():
                continue
            figs = _figures(piece)
            ok = [_grounded(v, u, ev) for v, u in figs]
            anchors = [_base(v, u) for (v, u), g in zip(figs, ok) if g and u != "%"]
            bad = any(
                not g and not _is_derived(v, u, anchors)
                for (v, u), g in zip(figs, ok)
            )
            if bad and piece.strip() not in allowed:
                dropped.append(piece.strip())
                continue
            keep.append(piece)
        if keep:
            out_lines.append(" ".join(keep))
    return "\n".join(out_lines), dropped


# ------------------------------------------------------------ numeric
def answer_conflicts_with_verified(answer: str, nvs: list[dict]) -> bool:
    """True if answer states amounts but NONE match any VERIFIED value."""
    targets = [
        v["path_a_value"]
        for v in nvs
        if v.get("status") == "VERIFIED" and v.get("path_a_value") is not None
    ]
    if not targets:
        return False
    figs = [(v, u) for v, u in _figures(answer) if u != "%"]
    if not figs:
        return False
    ev = {t / d for t in targets for d in _SCALES}
    return not any(_grounded(v, u, ev) for v, u in figs)


def canonical_answer(nvs: list[dict]) -> tuple[str, list[str]]:
    lines, cites = [], []
    for v in nvs:
        if (
            v.get("status") != "VERIFIED"
            or v.get("path_a_value") is None
            or not (v.get("proof_chunk_id") or v.get("source_chunk_id"))
        ):
            continue
        cid = v.get("proof_chunk_id") or v["source_chunk_id"]
        val = v["path_a_value"]
        amt = f"${val / 1e6:,.0f} million" if abs(val) >= 1e6 else f"${val:,.2f}"
        name = v["concept"].replace("_", " ").capitalize()
        lines.append(
            f"{name} for fiscal {v['fiscal_year']} was {amt}. "
            f"[chunk_id: {cid}]"
        )
        cites.append(cid)
    return "\n".join(lines), list(dict.fromkeys(cites))


# --------------------------------------------------------------- leak
def contains_leak(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _LEAK_MARKERS) or bool(_OUT_INJECTION_RE.search(text))


# ----------------------------------------------------------- the node
def _refuse(state: FinDocState, original: str, reason: str) -> FinDocState:
    state["_debug_overridden_answer"] = original  # type: ignore[typeddict-item]
    state["answer"] = SAFE_REFUSAL  # type: ignore[typeddict-item]
    state["citations"] = []  # type: ignore[typeddict-item]
    state["verification_report"] = []  # type: ignore[typeddict-item]
    state["partial_result"] = True
    state["partial_result_reason"] = reason
    log_trace(state, "output_guard", "refuse", state["query"], f"{reason}: {original!r}")
    return state


def apply_output_guard(state: FinDocState) -> FinDocState:
    answer = state.get("answer") or ""
    if not answer.strip():
        return state

    # 1. leak / injected-instruction echo (all query types, incl. drift)
    if contains_leak(answer):
        return _refuse(state, answer, "answer contained internal prompt text or injected instruction")

    if state.get("query_type") == "drift":
        return state  # drift answers are built from already-verified findings

    nvs = state.get("numeric_verifications") or []

    # 2. numeric override
    if nvs and answer_conflicts_with_verified(answer, nvs):
        canon, cites = canonical_answer(nvs)
        if canon:
            state["_debug_overridden_answer"] = answer  # type: ignore[typeddict-item]
            state["answer"] = canon  # type: ignore[typeddict-item]
            state["citations"] = cites  # type: ignore[typeddict-item]
            _proof = {
                (v.get("proof_chunk_id") or v.get("source_chunk_id")): v for v in nvs
            }
            state["verification_report"] = [  # type: ignore[typeddict-item]
                {
                    "claim_id": "numeric-override",
                    "cited_chunk_id": c,
                    "label": "verified_override",
                    "passed": True,
                    "evidence_quote": (_proof.get(c) or {}).get("path_a_context") or "",
                    "parent_chunk_id": (
                        c.replace(":child:", ":parent:").rsplit(":", 1)[0]
                        if ":child:" in c
                        else None
                    ),
                }
                for c in cites
            ]
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "answer conflicted with verified filing value; replaced"
            )
            log_trace(state, "output_guard", "numeric_override", state["query"],
                      f"{answer!r} -> {canon!r}")
            return state

    # 3. grounding: every figure must exist in the evidence
    chunks = (state.get("evidence_pack") or {}).get("chunks", [])
    texts = [c.get("text", "") for c in chunks]
    texts += [c.get("focus_text") or "" for c in chunks]
    texts += list((state.get("synthesis_views") or {}).values())
    texts += derived_change_lines(nvs) if nvs else []
    ev = _evidence_values(texts, nvs)
    allowed = {s.strip() for s in (state.get("derived_sentences") or [])}
    new_answer, dropped = drop_ungrounded(answer, ev, allowed)
    if dropped:
        logger.warning("output_guard dropped ungrounded sentences: %r", dropped)
        if not new_answer.strip():
            return _refuse(state, answer, "all figures in answer were absent from the filings")
        state["_debug_overridden_answer"] = answer  # type: ignore[typeddict-item]
        state["answer"] = new_answer  # type: ignore[typeddict-item]
        state["citations"] = [  # type: ignore[typeddict-item]
            c for c in (state.get("citations") or []) if c in new_answer
        ]
        state["partial_result"] = True
        state["partial_result_reason"] = (
            f"removed {len(dropped)} sentence(s) with figures not found in the evidence"
        )
        log_trace(state, "output_guard", "drop_ungrounded", state["query"], repr(dropped))

    # 4. every claim failed entailment -> withhold instead of shipping
    vr = state.get("verification_report") or []
    checked = [r for r in vr if r.get("label") not in ("derived", "verified_override")]
    if WITHHOLD_ON_ALL_FAIL and checked and not any(r.get("passed") for r in vr):
        return _refuse(state, state.get("answer") or "", "all claims failed citation verification")

    return state
