"""
scripts/run_e2e_eval.py

End-to-end eval: golden_qa questions through the FULL graph (supervisor.run_query),
same dependency wiring as api/main.py. Real retrieval, synthesis, verifier, LLM.

Free-tier friendly:
  --stratified N   deterministic category round-robin pick (no hand-picking)
  --sleep S        pause between questions (TPM)
  --out FILE       append one JSON line per question (answers kept for hand-grading)
  --resume         skip question_ids already in --out (continue after TPD reset)
  Stops early after 2 consecutive Groq failures (quota) -> exit code 3.

Usage:
  python scripts/run_e2e_eval.py --stratified 15 --dry-run
  python scripts/run_e2e_eval.py --stratified 15 --out data/eval_sets/e2e_results.jsonl --sleep 5 --resume
  python scripts/run_e2e_eval.py --ids gqa_001,gqa_005 --out data/eval_sets/e2e_results.jsonl
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

GOLDEN_QA_PATH = Path("data/eval_sets/golden_qa.new.jsonl")


def build_dependencies():
    """Same construction as api/main.py lifespan. Returns
    (call_llm, embedder, pg, pc, bm25, reranker, entailment_checker)."""
    from findocgpt.agents.groq_client import build_groq_call_llm
    from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
    from findocgpt.retrieval.rerank import CrossEncoderReranker
    from findocgpt.storage.bm25_store import BM25Store
    from findocgpt.storage.pinecone_store import PineconeStore
    from findocgpt.storage.postgres_store import PostgresStore
    from findocgpt.verification.citation_checker import LLMJudgeEntailmentChecker

    call_llm = build_groq_call_llm()
    return (
        call_llm,
        SentenceTransformerEmbedder(),
        PostgresStore(),
        PineconeStore(),
        BM25Store(),
        CrossEncoderReranker(),
        LLMJudgeEntailmentChecker(call_llm=call_llm),
    )


def load_golden_qa(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_pick(rows: list[dict], n: int) -> list[dict]:
    """Round-robin across categories, question_id order inside each category.
    Deterministic: same file -> same subset. Removes cherry-picking."""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.get("question_id", "")):
        by_cat[r.get("category", "?")].append(r)
    cats = sorted(by_cat)
    picked: list[dict] = []
    i = 0
    while len(picked) < n and any(by_cat[c] for c in cats):
        c = cats[i % len(cats)]
        if by_cat[c]:
            picked.append(by_cat[c].pop(0))
        i += 1
    return picked


def already_done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done = set()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if rec.get("status") != "ERROR":  # errored ones get retried
                    done.add(rec["id"])
    return done


def check_one(row: dict, run_query, deps: tuple, use_ticker: bool) -> dict:
    call_llm, embedder, pg, pc, bm25, reranker, checker = deps
    qid = row.get("question_id", "<no-id>")
    gold = set(row.get("gold_chunk_ids") or [])

    result = {
        "id": qid,
        "category": row.get("category"),
        "query": row["query"],
        "status": "ERROR",
        "answer": None,
        "citations": [],
        "evidence_chunk_ids": [],
        "gold_chunk_ids": sorted(gold),
        "gold_in_evidence": None,  # retrieval reached the gold chunk?
        "gold_cited": None,  # answer actually cited it?
        "unverified_markers": 0,
        "partial_result": None,
        "partial_result_reason": None,
        "verification": [],
        "error": None,
        "error_type": None,
        "seconds": None,
    }

    t0 = time.monotonic()
    try:
        state = run_query(
            row["query"],
            call_llm=call_llm,
            embedder=embedder,
            pg=pg,
            pc=pc,
            bm25=bm25,
            reranker=reranker,
            company_query=row.get("ticker") if use_ticker else None,
            entailment_checker=checker,
        )
    except Exception as exc:  # noqa: BLE001 -- one crash must not kill the batch
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["error_type"] = type(exc).__name__
        result["traceback"] = traceback.format_exc()
        result["seconds"] = round(time.monotonic() - t0, 1)
        return result

    answer = state.get("answer")
    citations = state.get("citations") or []
    report = state.get("verification_report")
    evidence_ids = [
        c["chunk_id"] for c in (state.get("evidence_pack") or {}).get("chunks", [])
    ]

    result["answer"] = answer
    result["citations"] = citations
    result["evidence_chunk_ids"] = evidence_ids
    result["verification"] = report or []
    result["partial_result"] = bool(state.get("partial_result"))
    result["partial_result_reason"] = state.get("partial_result_reason")
    result["unverified_markers"] = (answer or "").count("[unverified:")
    if gold:
        result["gold_in_evidence"] = bool(gold & set(evidence_ids))
        result["gold_cited"] = bool(gold & set(citations))
    result["seconds"] = round(time.monotonic() - t0, 1)

    structural_ok = report is not None and (
        result["partial_result"] or (bool(answer) and bool(citations))
    )
    result["status"] = "OK" if structural_ok else "STRUCTURAL_FAIL"
    return result


def main():
    ap = argparse.ArgumentParser(description="E2E eval through the full graph")
    ap.add_argument("--ids", type=str, default=None)
    ap.add_argument(
        "--stratified", type=int, default=None, help="pick N across categories"
    )
    ap.add_argument(
        "--limit", type=int, default=None, help="first N rows (no stratify)"
    )
    ap.add_argument(
        "--sleep", type=float, default=0.0, help="seconds between questions"
    )
    ap.add_argument("--out", type=str, default=None, help="append results JSONL here")
    ap.add_argument(
        "--resume", action="store_true", help="skip ids already OK in --out"
    )
    ap.add_argument("--dry-run", action="store_true", help="print chosen ids and exit")
    ap.add_argument(
        "--no-ticker",
        action="store_true",
        help="do NOT pass row['ticker'] as company_query (tests entity resolution, costs 1 extra LLM call/question)",
    )
    ap.add_argument("--golden", type=str, default="data/eval_sets/golden_qa.new.jsonl", help="path to golden QA file")
    args = ap.parse_args()

    rows = load_golden_qa(Path(args.golden))
    if args.ids:
        want = set(args.ids.split(","))
        rows = [r for r in rows if r.get("question_id") in want]
    elif args.stratified:
        rows = stratified_pick(rows, args.stratified)
    elif args.limit:
        rows = rows[: args.limit]

    if not rows:
        print(f"No matching rows in {GOLDEN_QA_PATH}")
        sys.exit(1)

    print("Selected:", ",".join(r["question_id"] for r in rows))
    print("Categories:", dict(sorted(_count(r.get("category") for r in rows).items())))
    if args.dry_run:
        return

    out_path = Path(args.out) if args.out else None
    if out_path and args.resume:
        done = already_done(out_path)
        rows = [r for r in rows if r["question_id"] not in done]
        print(f"Resume: {len(done)} already done, {len(rows)} left")
        if not rows:
            return

    from findocgpt.agents.supervisor import run_query

    try:
        deps = build_dependencies()
    except Exception as exc:  # noqa: BLE001
        print(f"FATAL: build_dependencies() failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)

    results = []
    groq_fail_streak = 0
    for i, row in enumerate(rows, 1):
        qid = row["question_id"]
        print(f"[{i}/{len(rows)}] {qid}: {row['query'][:70]}...", flush=True)
        r = check_one(row, run_query, deps, use_ticker=not args.no_ticker)
        print(
            f"    -> {r['status']} {r['seconds']}s"
            + (
                f" gold_in_evidence={r['gold_in_evidence']} gold_cited={r['gold_cited']}"
                if r["gold_chunk_ids"]
                else ""
            )
            + (f" ERROR {r['error']}" if r["error"] else ""),
            flush=True,
        )
        results.append(r)
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        groq_fail_streak = (
            groq_fail_streak + 1 if r["error_type"] == "GroqClientError" else 0
        )
        if groq_fail_streak >= 2:
            print(
                "STOP: 2 consecutive GroqClientError (quota?). Re-run with --resume later."
            )
            sys.exit(3)
        if args.sleep and i < len(rows):
            time.sleep(args.sleep)

    n = len(results)
    ok = sum(r["status"] == "OK" for r in results)
    fail = sum(r["status"] == "STRUCTURAL_FAIL" for r in results)
    err = sum(r["status"] == "ERROR" for r in results)
    gold_rows = [r for r in results if r["gold_chunk_ids"]]
    print(f"\n{ok} OK / {fail} STRUCTURAL_FAIL / {err} ERROR (n={n})")
    if gold_rows:
        ev = sum(bool(r["gold_in_evidence"]) for r in gold_rows)
        ci = sum(bool(r["gold_cited"]) for r in gold_rows)
        print(
            f"gold in evidence: {ev}/{len(gold_rows)} | gold cited: {ci}/{len(gold_rows)}"
        )
    print(
        "NOTE: OK = structure only. Answer correctness needs hand-grading of the 'answer' field."
    )
    sys.exit(1 if fail or err else 0)


def _count(items):
    d: dict = {}
    for x in items:
        d[x] = d.get(x, 0) + 1
    return d


if __name__ == "__main__":
    main()
