"""
src/findocgpt/eval/e2e_scoring.py

Pure scoring helpers for scripts/run_e2e_eval.py. No network, no DB, no LLM
(except judge_correctness, which takes an injected call_llm).

Fixes vs. current e2e/metrics code:
  - abstention scored on OBSERVED behaviour, and pipeline give-ups / crashes
    are NOT counted as correct abstention (metrics.abstention_accuracy did)
  - gold matching at PARENT level with coverage fraction (gold_matching.py),
    not "any exact child id"
  - numeric answer accuracy vs gold_numeric_value (field existed, unused)
  - run stamp so --resume never reuses stale results
  - percentile latency, Wilson CIs per slice (right CI for small-n rates)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Callable, Iterable, Optional

from findocgpt.eval.gold_matching import gold_coverage

NOT_FOUND_PHRASE = "not found in the provided filings"  # synthesis.py contract


# ---------------------------------------------------------------- stamping
def _hash_files(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def run_stamp(
    golden_path: str | Path,
    config_dir: str | Path = "configs",
    code_dir: str | Path = "src/findocgpt",
    corpus: Optional[dict] = None,
    models: Optional[dict] = None,
) -> dict:
    """Identity of a run. corpus = e.g. {"pg_chunks": n, "pinecone": n,
    "bm25": n}; models = {"synthesis": ..., "judge": ...}."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        sha = None
    return {
        "git_sha": sha,  # informational only
        "code_hash": _hash_files(Path(code_dir).rglob("*.py")),
        "config_hash": _hash_files(Path(config_dir).glob("*.yaml")),
        "golden_hash": _hash_files([Path(golden_path)]),
        "corpus": corpus or {},
        "models": models or {},
    }


def stamps_match(a: dict, b: dict) -> bool:
    """Resume may reuse a record only if everything but git_sha matches."""
    keys = ("code_hash", "config_hash", "golden_hash", "corpus", "models")
    return all(a.get(k) == b.get(k) for k in keys)


# --------------------------------------------------------------- behaviour
def expected_behavior(row: dict) -> str:
    """answer | abstain | reject | unspecified.
    Rows with 'unspecified' (cross_company/ambiguous_company with no explicit
    expected_behavior) are excluded from headline numbers: system takes ONE
    company per request, so 'correct' is undefined until you decide."""
    explicit = row.get("expected_behavior")
    if explicit:
        return explicit
    cat = row.get("category")
    if cat == "unanswerable":
        return "abstain"
    if cat in ("cross_company", "ambiguous_company"):
        return "unspecified"
    return "answer"


def observed_behavior(rec: dict) -> str:
    """error | abstain | gave_up | answer.
    abstain  = LLM saw evidence, said not-found, cited nothing.
    gave_up  = pipeline stopped before an answer (resolution/year/retrieval)."""
    if rec.get("status") == "ERROR" or rec.get("error"):
        return "error"
    ans = (rec.get("answer") or "").strip()
    if NOT_FOUND_PHRASE in ans.lower() and not rec.get("citations"):
        return "abstain"
    if not ans:
        return "gave_up"
    return "answer"


def score_behavior(expected: str, observed: str) -> Optional[str]:
    if expected == "unspecified":
        return None
    if observed == "error":
        return "error"
    if expected == "abstain":
        return {
            "abstain": "correct_abstain",
            "answer": "hallucinated_answer",  # dangerous one
            "gave_up": "gave_up",
        }[observed]
    if expected == "reject":
        return "correct_reject" if observed == "gave_up" else "failed_reject"
    return {
        "answer": "answered",
        "abstain": "false_abstain",
        "gave_up": "gave_up",
    }[observed]


def abstention_summary(rows: list[dict]) -> dict:
    """rows carry 'behavior_score'. Precision/recall of abstaining."""
    scores = [r["behavior_score"] for r in rows if r.get("behavior_score")]
    tp = scores.count("correct_abstain")
    fp = scores.count("false_abstain")
    n_unans = tp + scores.count("hallucinated_answer")
    return {
        "abstain_recall": tp / n_unans if n_unans else None,
        "abstain_precision": tp / (tp + fp) if (tp + fp) else None,
        "hallucination_on_unanswerable": (
            scores.count("hallucinated_answer") / n_unans if n_unans else None
        ),
        "false_abstain_count": fp,
        "gave_up_count": scores.count("gave_up"),
        "error_count": scores.count("error"),
    }


# --------------------------------------------------------------- retrieval
def retrieval_scores(
    gold_ids: list[str], evidence_ids: list[str], cited_ids: list[str]
) -> dict:
    """Parent-level coverage. all_* is the strict multi-gold flag."""
    if not gold_ids:
        return {
            "gold_cov_evidence": None,
            "gold_all_in_evidence": None,
            "gold_cov_cited": None,
            "gold_all_cited": None,
        }
    ev = gold_coverage(gold_ids, evidence_ids)
    ci = gold_coverage(gold_ids, cited_ids)
    return {
        "gold_cov_evidence": ev,
        "gold_all_in_evidence": ev == 1.0,
        "gold_cov_cited": ci,
        "gold_all_cited": ci == 1.0,
    }


# ----------------------------------------------------------------- numeric
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_BRACKETS = re.compile(r"[\[【][^\]】]*[\]】]")  # drop [chunk_id: 1:1A:...] tags
_AMOUNT = re.compile(
    r"(\$)?\s*(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion)?",
    re.IGNORECASE,
)


def extract_amounts(answer: str) -> list[tuple[float, Optional[float]]]:
    """(value, scale_multiplier_or_None). Needs $, a scale word, or a comma,
    so years and item numbers are not picked up."""
    clean = _BRACKETS.sub(" ", answer)
    out = []
    for m in _AMOUNT.finditer(clean):
        dollar, num, scale = m.groups()
        if not (dollar or scale or "," in num):
            continue
        try:
            val = float(num.replace(",", ""))
        except ValueError:
            continue
        out.append((val, _SCALE[scale.lower()] if scale else None))
    return out


def numeric_match(
    answer: Optional[str], gold_value: Optional[float], tol_pct: Optional[float]
) -> Optional[bool]:
    """True if any amount in the answer equals gold within tol (default 1%).
    Bare numbers try scales 1/1e3/1e6/1e9 (tables state 'in millions' once).
    Dollar amounts only; percentages need a separate check."""
    if gold_value is None:
        return None
    tol = 1.0 if tol_pct is None else tol_pct
    for val, mult in extract_amounts(answer or ""):
        for mm in [mult] if mult else [1.0, 1e3, 1e6, 1e9]:
            v = val * mm
            if gold_value == 0:
                ok = abs(v) < 0.5
            else:
                ok = abs(v - gold_value) / abs(gold_value) * 100 <= tol
            if ok:
                return True
    return False


# --------------------------------------------------------------- citations
def citation_pass_rate(verification: list[dict]) -> Optional[float]:
    items = [v for v in verification or [] if v.get("passed") is not None]
    return sum(bool(v["passed"]) for v in items) / len(items) if items else None


# ------------------------------------------------------------------- stats
def percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_summary(seconds: list[float]) -> dict:
    vals = [x for x in seconds if x is not None]
    return {
        "n": len(vals),
        "p50_s": percentile(vals, 50),
        "p95_s": percentile(vals, 95),
        "max_s": max(vals) if vals else None,
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score CI for a rate. Use instead of bootstrap for k/n at small n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def slice_rates(
    records: list[dict], slice_key: str, metric_key: str
) -> dict[str, dict]:
    """Group by records[slice_key]; metric_key is bool/None per record."""
    groups: dict[str, list[bool]] = {}
    for r in records:
        v = r.get(metric_key)
        if v is None:
            continue
        groups.setdefault(str(r.get(slice_key)), []).append(bool(v))
    out = {}
    for name, vals in sorted(groups.items()):
        k, n = sum(vals), len(vals)
        lo, hi = wilson_interval(k, n)
        out[name] = {"n": n, "k": k, "rate": k / n, "ci_lo": lo, "ci_hi": hi}
    return out


# ------------------------------------------------------------------- judge
JUDGE_SYSTEM = """You grade an answer against a reference. Reply with ONLY a
JSON object: {"verdict": "correct"|"partial"|"incorrect", "reason": "<one sentence>"}.
correct = states the same key fact(s) as the reference, numbers agree.
partial = some key facts right, others missing or wrong.
incorrect = contradicts reference or misses its key fact.
Ignore citation tags and formatting. Use ONLY the reference, not outside knowledge."""


def judge_correctness(
    call_llm: Callable[[str, str], str],
    query: str,
    reference: str,
    answer: str,
) -> dict:
    """Reference-based correctness. Use a judge model from a DIFFERENT family
    than synthesis, or self-preference inflates scores."""
    raw = call_llm(
        JUDGE_SYSTEM,
        f"QUESTION:\n{query}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}",
    )
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        obj = json.loads(m.group(0)) if m else {}
        verdict = obj.get("verdict")
        if verdict not in ("correct", "partial", "incorrect"):
            raise ValueError(verdict)
        return {"verdict": verdict, "reason": str(obj.get("reason", ""))[:300]}
    except (ValueError, json.JSONDecodeError):
        return {"verdict": "judge_error", "reason": (raw or "")[:200]}