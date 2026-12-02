"""
scripts/run_e2e_eval.py

End-to-end eval through the FULL graph (supervisor.run_query), same wiring as
api/main.py: build_graph(...).compile() once, then run_query(query,
compiled_graph, company_query, trigger_ingest). Small by design: max 15
questions (Groq free-tier limits).

Two independent score sets per question:
  1. Deterministic (this file): answered, verified, gold_in_evid, cite_hit,
     cite_coverage, answer_ok (number/keyword), strict_pass, failure_stage
  2. LLM judge (scripts/judge.py, Gemini, NOT Groq): correctness, faithfulness,
     completeness, citation_correctness (1-5). Reported separately from strict_pass.

Pipeline result is written to JSONL BEFORE judging, so a judge failure never
loses an answer. Re-judge later with --judge-only (zero Groq calls).

Usage:
  python scripts/run_e2e_eval.py --dry-run
  python scripts/run_e2e_eval.py --ids g2_004,g2_009 --sleep 5               # smoke test
  python scripts/run_e2e_eval.py --ids <15 ids> --sleep 10 --out docs/e2e_judged.jsonl
  python scripts/run_e2e_eval.py --ids <same ids> --judge-only --out docs/e2e_judged.jsonl
  python scripts/run_e2e_eval.py --ids <ids> --no-judge                      # deterministic only
  python scripts/run_e2e_eval.py --no-ticker                                 # tests entity resolution
  
python scripts/run_e2e_eval.py --golden data/eval_sets/golden_qa.v6.jsonl --n 30 --max-questions 30 --sleep 10 --max-new 15 --resume --out docs/e2e_result_FINAL.jsonl

Simplified from your actual evaluator
1. Did the pipeline throw an exception?
   → error
2. Was the query routed incorrectly?
   → misroute
3. Was gold evidence missing?
   → retrieval
4. Did the relevance gate reject the evidence?
   → relevance_gate
5. Did verification output fail to parse?
   → verifier_error
6. Was there no answer with citations?
   → synthesis_refusal
7. Was required evidence dropped from synthesis context?
   → view_drop
8. Were there zero citations?
   → citation_format
9. Did the answer fail correctness matching?
   → wrong_answer
10. Was the answer correct but the citation non-gold?
    → citation_alt_ok
11. Did the citation miss the gold source?
    → citation
12. Did verification fail?
    → unverified
13. Was gold evidence coverage incomplete?
    → retrieval_partial
14. Otherwise
    → pass_unchecked or pass
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import random
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import platform
import subprocess
from findocgpt.eval.e2e_scoring import slice_rates, run_stamp, stamps_match

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from findocgpt.eval.gold_matching import parent_key
from findocgpt.eval.e2e_scoring import slice_rates
from judge import judge_one, print_judge_summary, METRICS
from findocgpt.agents.groq_client import reset_usage, get_usage, enable_usage

MAX_QUESTIONS = 30
DEFAULT_N = 12
DEFAULT_GOLDEN = "data/eval_sets/golden_qa.v6.jsonl"
DEFAULT_OUT = "docs/e2e_results_FINAL_v2.jsonl"
JUDGE_SLEEP = 7  # seconds between judge calls in --judge-only (Gemini free tier)

NUM = re.compile(r"\d[\d,]*\.?\d*")
WORD = re.compile(r"[a-z]{5,}")
REFUSAL = (
    "not found",
    "could not find",
    "cannot find",
    "unable to find",
    "no information",
    "not available in",
)

def _redact(s) -> str:
    s = re.sub(r"(key=)[^&\s'\"]+", r"\1REDACTED", str(s))
    s = re.sub(r"\bAQ\.[A-Za-z0-9_\-]{10,}", "REDACTED", s)
    s = re.sub(r"\bsk-[A-Za-z0-9_\-]{10,}", "REDACTED", s)
    s = re.sub(r"\bgsk_[A-Za-z0-9_\-]{10,}", "REDACTED", s)
    return s


def run_meta(args) -> dict:
    h = hashlib.sha256(Path(args.golden).read_bytes()).hexdigest()[:16]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:  # noqa: BLE001
        commit, dirty = "unknown", None
    import os
    return {
        "_meta": True,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "golden": args.golden,
        "golden_sha256_16": h,
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "rerank_model": os.getenv("RERANK_MODEL", "default"),
        "args": vars(args),
        "stamp": run_stamp(args.golden),
    }
    
# ---------- dependencies / data ----------

def build_dependencies():
    """Same construction as api/main.py lifespan. Returns the compiled graph."""
    from findocgpt.agents.groq_client import build_groq_call_llm
    from findocgpt.agents.supervisor import build_graph
    from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
    from findocgpt.retrieval.rerank import CrossEncoderReranker
    from findocgpt.storage.bm25_store import BM25Store
    from findocgpt.storage.pinecone_store import PineconeStore
    from findocgpt.storage.postgres_store import PostgresStore
    from findocgpt.verification.citation_checker import LLMJudgeEntailmentChecker

    call_llm = build_groq_call_llm(fallback_models=())  # eval: no silent model downgrade
    return build_graph(
        call_llm=call_llm,
        embedder=SentenceTransformerEmbedder(),
        pg=PostgresStore(),
        pc=PineconeStore(),
        bm25=BM25Store(),
        reranker=CrossEncoderReranker(),
        entailment_checker=LLMJudgeEntailmentChecker(call_llm=call_llm),
    ).compile()


def load_golden(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stratified_pick(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Seeded random inside each category, round-robin across categories.
    Deterministic for a given seed, but not biased to the first ids (one company)."""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.get("question_id", "")):
        by_cat[r.get("category", "?")].append(r)
    rng = random.Random(seed)
    for lst in by_cat.values():
        rng.shuffle(lst)
    cats = sorted(by_cat)
    picked: list[dict] = []
    i = 0
    while len(picked) < n and any(by_cat[c] for c in cats):
        c = cats[i % len(cats)]
        if by_cat[c]:
            picked.append(by_cat[c].pop(0))
        i += 1
    return picked


def _iter_json_objs(path: Path):
    """Yield every JSON object in a JSONL file, even if several share one line."""
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            i = 0
            while i < len(s):
                try:
                    obj, end = dec.raw_decode(s, i)
                except json.JSONDecodeError:
                    print(f"WARN: corrupt JSONL fragment at line {ln}, skipped")
                    break
                yield obj
                i = end
                while i < len(s) and s[i].isspace():
                    i += 1
                    

def latest_records(out_path: Path) -> dict[str, dict]:
    """Last record per question_id wins."""
    latest: dict[str, dict] = {}
    if not out_path.exists():
        return latest
    for rec in _iter_json_objs(out_path):
        if rec.get("_meta"):
            continue
        latest[rec["question_id"]] = rec
    return latest

def last_meta(out_path: Path) -> dict | None:
    meta = None
    if not out_path.exists():
        return None
    for rec in _iter_json_objs(out_path):
        if rec.get("_meta"):
            meta = rec
    return meta

def already_done(out_path: Path) -> set[str]:
    return {
        q for q, rec in latest_records(out_path).items()
        if rec.get("failure_stage") != "error"  # errored ones get retried
    }

def append_record(out_path: Path, rec: dict) -> None:
    prefix = ""
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, "rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                prefix = "\n"
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(prefix + json.dumps(rec, ensure_ascii=False) + "\n")


# ---------- scoring ----------
CITE_TAG = re.compile(r"\[(?:chunk_id|xbrl|unverified)[^\]]*\]")

def numeric_ok(answer: str, value: float, tol_pct: float | None) -> bool:
    tol = (tol_pct / 100.0) if tol_pct else 0.01
    target = abs(value)  # sign not checked; see note below
    clean = CITE_TAG.sub(" ", answer)
    for m in NUM.findall(clean):
        try:
            n = float(m.replace(",", "").rstrip("."))
        except ValueError:
            continue
        for scale in (1, 1e3, 1e6, 1e9):
            if abs(n * scale - target) <= tol * max(target, 1):
                return True
    return False


def text_ok(answer: str, summary: str) -> bool | None:
    """Keyword overlap, 60% of 5+ letter words. None = uncheckable."""
    words = set(WORD.findall(summary.lower()))
    if not words:
        s = re.sub(r"\s+", " ", summary.lower()).strip(" .")
        if s and len(s) <= 40:  # short exact answers like "May 1", "2015 to 2018"
            a = re.sub(r"\s+", " ", CITE_TAG.sub(" ", answer.lower()))
            if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", a):
                return True
            nums = re.findall(r"\d[\d,]*\.?\d*", s)
            if len(nums) >= 2:  # all numbers must appear, wording may differ
                return all(
                    re.search(r"(?<![\d,.])" + re.escape(n.rstrip(".")) + r"(?![\d,]|\.\d)", a)
                    for n in nums
                )
            return False
        return None
    a = answer.lower()
    return sum(w in a for w in words) / len(words) >= 0.6


def score_answer(answer: str, row: dict) -> bool | None:
    values = row.get("gold_numeric_values")
    if values:  # list: ALL must appear (cross_year)
        tol = row.get("gold_numeric_tolerance_pct")
        return all(numeric_ok(answer, float(v), tol) for v in values)
    value = row.get("gold_numeric_value")
    facts = row.get("gold_key_facts")
    if facts:  # each fact = str or list of alternatives; ALL facts must appear
        a = re.sub(r"\s+", " ", CITE_TAG.sub(" ", answer.lower()))
        return all(
            any(alt.lower() in a for alt in ([f] if isinstance(f, str) else f))
            for f in facts
        )
    if value is not None:
        return numeric_ok(answer, float(value), row.get("gold_numeric_tolerance_pct"))
    return text_ok(answer, row.get("gold_answer_summary") or "")

def has_gold_ref(row: dict) -> bool:
    return bool(
        (row.get("gold_answer_summary") or "").strip()
        or row.get("gold_numeric_value") is not None
        or row.get("gold_numeric_values")
        or row.get("gold_key_facts")
    )

def parents_of(chunk_ids) -> set:
    return {p for p in (parent_key(c) for c in chunk_ids) if p is not None}

def evid_coverage(gold_pk, alt_pk, ev_pk):
    hit = len(gold_pk & ev_pk)
    if alt_pk & ev_pk and hit < len(gold_pk):
        hit += 1  # alt parent stands in for one missing gold parent
    return round(hit / len(gold_pk), 2)

def chunk_text(c: dict) -> str:
    """Chunk text for the judge. CHECK your evidence_pack chunk keys; add yours here."""
    for k in ("text", "content", "parent_text", "chunk_text", "child_text"):
        v = c.get(k)
        if v:
            return str(v) # NO truncation before it was [:1500]
    return ""


def failure_stage(r: dict) -> str:
    if r["error"]:
        return "error"
    exp = r.get("expect_query_type")
    if exp and r.get("query_type") != exp:
        return "misroute"
    why = (r.get("partial_result_reason") or "").lower()
    if r["gold_in_evid"] is False or "no evidence" in why:
        return "retrieval"
    if "relevance check failed" in why:
        return "relevance_gate"
    if "failed to parse" in why:
        return "verifier_error"
    if not r["answered"]:
        return "synthesis_refusal"      # gold was in evidence, still no cited answer
    gold_pk = parents_of(r.get("gold_chunk_ids") or [])
    ev_pk = parents_of(r.get("evidence_chunk_ids") or [])
    views_pk = parents_of(list((r.get("synthesis_views") or {}).keys()))
    if views_pk and r["answer_ok"] is not True and (gold_pk & ev_pk) - views_pk:
        return "view_drop"
    if "zero citations" in why:
        return "citation_format"
    if r["answer_ok"] is False:
        return "wrong_answer"
    if r["cite_hit"] is False and r["answer_ok"] is True:
        return "citation_alt_ok"   # answer right, cited non-gold chunk: verify by hand
    if r["cite_hit"] is False:
        return "citation"
    if not r["verified"]:
        return "unverified"
    cov = r.get("gold_evid_coverage")
    if cov is not None and cov < 1.0:
        return "retrieval_partial"   # some gold parent never reached the evidence pack
    return "pass_unchecked" if r["answer_ok"] is None else "pass"


def rescore(rec: dict, row: dict) -> None:
    """Recompute scoring from saved answer. Zero LLM calls."""
    gold_ids = list(row.get("gold_chunk_ids") or [])
    gold_pk = parents_of(gold_ids)
    alt_pk = parents_of(row.get("gold_alt_chunk_ids") or [])
    rec["gold_chunk_ids"] = gold_ids
    rec["expect_query_type"] = row.get("expect_query_type")
    if gold_pk:
        ev_ids = rec.get("evidence_chunk_ids") or []
        ev_pk = parents_of(ev_ids)
        cited_pk = parents_of(rec.get("citations") or [])
        rec["gold_in_evid"] = bool((gold_pk | alt_pk) & ev_pk) if ev_ids else None
        rec["gold_evid_coverage"] = evid_coverage(gold_pk, alt_pk, ev_pk) if ev_ids else None
        rec["cite_hit"] = bool((gold_pk | alt_pk) & cited_pk)
        rec["cite_coverage"] = round(len(gold_pk & cited_pk) / len(gold_pk), 2)
    rec["gold_answer_summary"] = row.get("gold_answer_summary")
    rec["gold_numeric_value"] = row.get("gold_numeric_value")
    rec["answer_ok"] = score_answer(rec.get("answer") or "", row) if rec.get("answered") else False
    rec["gradable"] = has_gold_ref(row)
    rec["split"] = row.get("split") or "dev"
    rec["failure_stage"] = failure_stage(rec)
    rec["strict_pass"] = bool(
        rec["answered"] and rec["verified"]
        and not rec.get("unverified_markers")
        and rec["answer_ok"] is True
        and rec["failure_stage"] in ("pass", "citation_alt_ok")
    )
    rec["lenient_pass"] = bool(
        rec["answered"] and rec["verified"]
        and rec["answer_ok"] is True
        and rec["failure_stage"] in ("pass", "citation_alt_ok")
    )
    
# ---------- one question ----------

def check_one(row: dict, run_query, graph, use_company: bool) -> dict:
    qid = row.get("question_id", "<no-id>")
    gold_ids = list(row.get("gold_chunk_ids") or [])
    gold_pk = parents_of(gold_ids)
    alt_pk = parents_of(row.get("gold_alt_chunk_ids") or [])

    r = {
        "question_id": qid,
        "category": row.get("category"),
        "company": row.get("company"),
        "split": row.get("split") or "dev",  # missing split = implicit dev (g2)
        "gradable": has_gold_ref(row),
        "query": row["query"],
        "answered": False,
        "verified": False,
        "gold_in_evid": None,
        "gold_evid_coverage": None,
        "cite_hit": None,
        "cite_coverage": None,
        "answer_ok": None,
        "strict_pass": False,
        "lenient_pass": False,
        "failure_stage": None,
        "gold_chunk_ids": gold_ids,
        "evidence_chunk_ids": [],
        "evidence_texts": [],
        "citations": [],
        "state_keys": [],
        "partial_result": None,
        "partial_result_reason": None,
        "unverified_markers": 0,
        "xbrl_cited": None,
        "query_type": None,
        "secs": None,
        "error": None,
        "error_type": None,
        "gold_answer_summary": row.get("gold_answer_summary"),
        "gold_numeric_value": row.get("gold_numeric_value"),
        "answer": None,
        "judge": None,
    }

    company = (row.get("ticker") or row.get("company")) if use_company else None
    reset_usage()
    t0 = time.monotonic()
    try:
        state = run_query(
            query=row["query"],
            compiled_graph=graph,
            company_query=company,
            trigger_ingest=None,  # eval never auto-ingests
        )
    except Exception as exc:  # noqa: BLE001 -- one crash must not kill the batch
        r["error"] = _redact(f"{type(exc).__name__}: {exc}")
        r["error_type"] = type(exc).__name__
        r["traceback"] = _redact(traceback.format_exc())
        r["secs"] = round(time.monotonic() - t0, 1)
        r["failure_stage"] = "error"
        r["usage"] = get_usage()
        return r
    
    r["usage"] = get_usage()
    answer = state.get("answer") or ""
    citations = state.get("citations") or []
    report = state.get("verification_report")

    pack = state.get("evidence_pack")
    has_pack = isinstance(pack, dict) and "chunks" in pack
    evidence_ids = [c["chunk_id"] for c in pack["chunks"]] if has_pack else []

    r["answer"] = answer
    r["citations"] = citations
    r["evidence_chunk_ids"] = evidence_ids
    r["evidence_texts"] = [chunk_text(c) for c in pack["chunks"]] if has_pack else []
    r["state_keys"] = sorted(state.keys())
    r["synthesis_views"] = state.get("synthesis_views") or {}   # real chunk_id -> text LLM saw
    r["alias_map"] = state.get("_debug_alias_map") or {}
    r["verification_report"] = state.get("verification_report") or []
    r["numeric_verifications"] = state.get("numeric_verifications") or []
    r["conflicts"] = state.get("conflicts") or []
    r["trace_steps"] = [(e["step"], e["output_summary"][:200]) for e in state.get("agent_trace", [])]
    r["answered"] = bool(answer) and bool(citations)
    r["partial_result"] = bool(state.get("partial_result"))
    r["query_type"] = state.get("query_type")
    r["partial_result_reason"] = state.get("partial_result_reason")
    r["unverified_markers"] = answer.count("[unverified:")
    r["xbrl_cited"] = "[xbrl:" in answer
    r["secs"] = round(time.monotonic() - t0, 1)
    r["verified"] = report is not None and not r["partial_result"]
    if gold_pk:
        cited_pk = parents_of(citations)
        # None (not False) when the pack is missing: avoids fake retrieval failures
        r["gold_in_evid"] = bool((gold_pk | alt_pk) & parents_of(evidence_ids)) if has_pack else None
        r["gold_evid_coverage"] = (
            evid_coverage(gold_pk, alt_pk, parents_of(evidence_ids))
            if has_pack else None
        )
        r["cite_hit"] = bool((gold_pk | alt_pk) & cited_pk)
        r["cite_coverage"] = round(len(gold_pk & cited_pk) / len(gold_pk), 2)
    r["answer_ok"] = score_answer(answer, row) if r["answered"] else False
    r["expect_query_type"] = row.get("expect_query_type")
    r["failure_stage"] = failure_stage(r)
    r["strict_pass"] = bool(
        r["answered"] and r["verified"]
        and not r["unverified_markers"]
        and r["answer_ok"] is True
        and r["failure_stage"] in ("pass", "citation_alt_ok")
    )
    r["lenient_pass"] = bool(
        r["answered"] and r["verified"]
        and r["answer_ok"] is True
        and r["failure_stage"] in ("pass", "citation_alt_ok")
    )
    return r


# ---------- summary ----------

def print_summary(results: list[dict]) -> None:
    n = len(results)
    if not n:
        return
    print(f"\n=== E2E summary (n={n}) ===")
    for k in ("answered", "verified", "cite_hit", "strict_pass", "lenient_pass"):
        c = sum(bool(r.get(k)) for r in results)
        print(f"  {k:12s} {c:2d}/{n}")
    checkable = [r for r in results if r["answer_ok"] is not None]
    ok = sum(r["answer_ok"] is True for r in checkable)
    print(f"  answer_ok    {ok:2d}/{len(checkable)} checkable ({n - len(checkable)} uncheckable)")
    gold_rows = [r for r in results if r["gold_in_evid"] is not None]
    if gold_rows:
        print(
            f"  gold_in_evid {sum(bool(r['gold_in_evid']) for r in gold_rows):2d}/{len(gold_rows)}"
        )
    no_pack = [r["question_id"] for r in results
               if r["gold_in_evid"] is None and r["gold_chunk_ids"] and not r["error"]]
    if no_pack:
        print(f"  WARNING: no evidence_pack in state for {no_pack} (see 'state_keys' in JSONL)")

    print("\n=== Where questions died (failure_stage) ===")
    for s, k in Counter(r["failure_stage"] for r in results).most_common():
        ids = [r["question_id"] for r in results if r["failure_stage"] == s]
        print(f"  {s:15s} {k:2d}  {ids}")

    print("\n=== By category (strict_pass / n) ===")
    by_cat: dict[str, list] = defaultdict(list)
    for r in results:
        by_cat[str(r["category"])].append(r)
    for cat, rs in sorted(by_cat.items()):
        print(f"  {cat:<20s} {sum(x['strict_pass'] for x in rs)}/{len(rs)}")

    print("\n=== By company (strict_pass / n) ===")
    by_co: dict[str, list] = defaultdict(list)
    for r in results:
        by_co[str(r.get("company"))].append(r)
    for co, rs in sorted(by_co.items()):
        print(f"  {co:<8s} {sum(x['strict_pass'] for x in rs)}/{len(rs)}")

    secs = [r["secs"] for r in results if r["secs"]]
    if secs:
        print(f"\nlatency: mean {sum(secs) / len(secs):.1f}s, max {max(secs):.1f}s")
    graded = [r for r in results if r.get("gradable")]
    for key in ("category", "split"):
        for metric in ("answer_ok", "strict_pass"):
            print(f"\n=== {metric} by {key}, gradable rows only (Wilson 95% CI) ===")
            for name, s in slice_rates(graded, key, metric).items():
                print(f"  {name:<22s} {s['k']}/{s['n']} = {s['rate']:.2f} [{s['ci_lo']:.2f}-{s['ci_hi']:.2f}]")
    print(
        "NOTE: answer_ok is keyword/number matching, not judgement. "
        "Hand-grade 'answer' for the final call."
    )


def summarize_selection(out_path: Path, selected_ids: list[str]) -> list[dict]:
    """Summary over THIS selection only, last record per qid wins."""
    latest = latest_records(out_path)
    results = [latest[q] for q in selected_ids if q in latest]
    print_summary(results)
    return results

def attach_gold_text(row: dict, rec: dict, pg) -> None:
    """Rows with no hand-written reference: save gold chunk text so the judge
    has something to compare against. No-op if reference exists or already attached."""
    if rec.get("gold_chunk_texts"):
        return
    has_ref = (row.get("gold_answer_summary") or "").strip() or row.get("gold_numeric_value") is not None
    gold_ids = row.get("gold_chunk_ids") or []
    if has_ref or not gold_ids:
        return
    from findocgpt.agents.synthesis import _best_window
    recs = pg.get_chunks_by_ids(gold_ids)
    rec["gold_chunk_texts"] = {
        k: _best_window(v.content, row["query"], 2000) for k, v in recs.items()
    }
    

def judge_and_save(row: dict, rec: dict, out_path: Path) -> None:
    for attempt in range(3):
        rec["judge"] = judge_one(row, rec)
        if not rec["judge"].get("error"):
            break
        rec["judge"]["error"] = _redact(rec["judge"]["error"])
        time.sleep(5 * (attempt + 1))
    j = rec["judge"]
    if j.get("error"):
        j["error"] = _redact(j["error"])
        j["judge_failed"] = True
    print(
        "    judge -> "
        + (str(j["error"]) if j.get("error") else str({m: j.get(m) for m in METRICS})),
        flush=True,
    )
    append_record(out_path, rec)  # last record per qid wins


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="E2E eval + LLM judge, small and Groq-friendly")
    ap.add_argument("--golden", default=DEFAULT_GOLDEN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=DEFAULT_N, help=f"stratified pick, max {MAX_QUESTIONS}")
    ap.add_argument("--seed", type=int, default=42, help="seed for the random pick inside each category")
    ap.add_argument("--split", choices=["test", "dev"], default=None, help="missing split counts as dev")
    ap.add_argument("--gradable-only", action="store_true", help="only rows with numeric/summary gold")
    ap.add_argument("--max-questions", type=int, default=MAX_QUESTIONS)
    ap.add_argument("--rescore", action="store_true", help="re-score saved answers vs golden, no pipeline/judge calls")
    ap.add_argument("--ids", type=str, default=None, help="comma separated question_ids (max 15)")
    ap.add_argument("--sleep", type=float, default=10.0, help="seconds between questions (TPM)")
    ap.add_argument("--resume", action="store_true", help="skip ids already done in --out")
    ap.add_argument("--max-new", type=int, default=0, help="stop after N new pipeline runs (daily token budget)")
    ap.add_argument("--dry-run", action="store_true", help="print chosen ids and exit")
    ap.add_argument(
        "--no-ticker",
        action="store_true",
        help="do NOT pass company (tests entity resolution, +1 LLM call/question)",
    )
    ap.add_argument("--no-judge", action="store_true", help="skip the Gemini judge")
    ap.add_argument(
        "--judge-only",
        action="store_true",
        help="judge saved results in --out, no pipeline run (no Groq calls)",
    )
    args = ap.parse_args()

    rows = load_golden(Path(args.golden))
    if args.split:
        rows = [r for r in rows if (r.get("split") or "dev") == args.split]
    if args.gradable_only:
        rows = [r for r in rows if has_gold_ref(r)]
    if args.ids:
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
        by_id = {r["question_id"]: r for r in rows}
        missing = [q for q in want if q not in by_id]
        if missing:
            print(f"unknown ids: {missing}")
            sys.exit(1)
        rows = [by_id[q] for q in want]
    else:
        rows = stratified_pick(rows, args.n, args.seed)

    if len(rows) > args.max_questions:
        print(f"Refusing {len(rows)} questions: cap is {args.max_questions}.")
        sys.exit(1)
    if not rows:
        print(f"No matching rows in {args.golden}")
        sys.exit(1)

    print("Selected:", ",".join(r["question_id"] for r in rows))
    print("Categories:", dict(Counter(r.get("category", "?") for r in rows)))
    print("Companies:", dict(Counter(r.get("company", "?") for r in rows)))
    no_gold = [r["question_id"] for r in rows if not has_gold_ref(r)]
    if no_gold:
        print(f"WARNING: no gold summary/number for {no_gold} -> correctness/completeness unreliable")
    if args.dry_run:
        return

    from findocgpt.storage.postgres_store import PostgresStore
    pg = PostgresStore()

    out_path = Path(args.out)
    selected_ids = [r["question_id"] for r in rows]
    if args.rescore:
        latest = latest_records(out_path)
        for row in rows:
            rec = latest.get(row["question_id"])
            if rec and not rec.get("error"):
                rescore(rec, row)
                append_record(out_path, rec)
        summarize_selection(out_path, selected_ids)
        return

    # ---- judge-only: re-score saved answers, zero Groq calls ----
    if args.judge_only:
        latest = latest_records(out_path)
        for row in rows:
            rec = latest.get(row["question_id"])
            if not rec:
                print(f"{row['question_id']}: no saved result, skip")
                continue
            if rec.get("error"):
                print(f"{row['question_id']}: pipeline errored, skip")
                continue
            j = rec.get("judge")
            if j and not j.get("error") and ("n_claims" in j or j.get("skipped")):
                continue  # already judged with v2 judge; old v1 judgments get re-judged
            print(f"[judge] {row['question_id']}", flush=True)
            attach_gold_text(row, rec, pg)
            judge_and_save(row, rec, out_path)
            time.sleep(JUDGE_SLEEP)
        results = summarize_selection(out_path, selected_ids)
        print_judge_summary(results)
        return

    if args.resume:
        prev = last_meta(out_path)
        if prev is None or not stamps_match(prev.get("stamp", {}), run_stamp(args.golden)):
            print("STOP: --resume but code/config/golden changed since last run (or no stamp). Use a fresh --out.")
            sys.exit(2)
        done = already_done(out_path)
        rows = [r for r in rows if r["question_id"] not in done]
        print(f"Resuming: {len(done)} done, {len(rows)} left")

    if rows:
        from findocgpt.agents.supervisor import run_query
        enable_usage()

        try:
            graph = build_dependencies()
        except Exception as exc:  # noqa: BLE001
            print(f"FATAL: build_dependencies() failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            sys.exit(1)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            append_record(out_path, run_meta(args))
        groq_fail_streak = 0
        for i, row in enumerate(rows, 1):
            if args.max_new and i > args.max_new:
                print(f"Daily cap reached ({args.max_new}). Re-run with --resume tomorrow.")
                break
            qid = row["question_id"]
            print(f"[{i}/{len(rows)}] {qid}: {row['query'][:70]}...", flush=True)
            r = check_one(row, run_query, graph, use_company=not args.no_ticker)
            print(
                f"    -> {r['failure_stage']:<14s} {r['secs']}s "
                f"answered={r['answered']} verified={r['verified']} "
                f"gold_in_evid={r['gold_in_evid']} cite_hit={r['cite_hit']} "
                f"answer_ok={r['answer_ok']}"
                + (f"  ERROR {r['error']}" if r["error"] else ""),
                flush=True,
            )
            if not r["error"]:
                attach_gold_text(row, r, pg)
            append_record(out_path, r)  # save pipeline result FIRST

            if not args.no_judge and not r["error"]:
                judge_and_save(row, r, out_path)  # then judge, re-save

            groq_fail_streak = groq_fail_streak + 1 if r["error_type"] == "GroqClientError" else 0
            if groq_fail_streak >= 2:
                print("STOP: 2 consecutive GroqClientError (quota?). Re-run with --resume later.")
                results = summarize_selection(out_path, selected_ids)
                print_judge_summary(results)
                sys.exit(3)
            if args.sleep and i < len(rows):
                time.sleep(args.sleep)

    results = summarize_selection(out_path, selected_ids)
    if not args.no_judge:
        print_judge_summary(results)
    sys.exit(1 if any(r["failure_stage"] == "error" for r in results) else 0)


if __name__ == "__main__":
    main()