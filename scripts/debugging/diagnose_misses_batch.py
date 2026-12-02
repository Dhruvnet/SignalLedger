"""
scripts/debugging/diagnose_misses_batch.py

Diagnose ALL retrieval misses of one ablation row in a single run. Models and
stores load once. Each miss is classified by the FIRST stage that lost the
gold parent:

  bad_label          gold chunk id not found in Postgres
  candidate_gen      gold parent absent from dense top-N AND sparse top-N
  fusion_cutoff      gold in fused list but outside the pool sent to reranker
  reranker_drop      gold in pool but reranked outside final top-k
  unexpected_hit     gold IS in final top-k here (disagrees with ablation run:
                     metric / parent_key / config mismatch -> investigate)

Also records the 1-based CHUNK position of the first gold parent in the fused
list ("fused_pos"), so the summary shows how many misses a bigger pool would
have recovered.

Usage:
    python scripts/debugging/diagnose_misses_batch.py
    python scripts/debugging/diagnose_misses_batch.py --row full_pipeline --limit 10
    python scripts/debugging/diagnose_misses_batch.py --qids g2_114 g2_002

UNTESTED against your real stores. If a hit/record attribute differs from
ablation_runner.py (chunk_id, filing_id, content), adjust here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from findocgpt.eval.gold_matching import parent_key
from findocgpt.eval.golden_qa import GoldenQAError, load_golden_qa
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.retriever import load_retrieval_config
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

PER_Q_JSON = "data/eval_sets/ablation_per_question_v2.json"
OUT_CSV = "data/eval_sets/miss_diagnosis_v2.csv"
POOL_SIZES = (20, 30, 40, 60)


def has_gold(chunk_ids: list[str], gold_parents: set) -> bool:
    return any(parent_key(c) in gold_parents for c in chunk_ids)


def first_gold_pos(chunk_ids: list[str], gold_parents: set) -> int | None:
    """1-based CHUNK position (not parent rank) of first gold-parent chunk."""
    for i, c in enumerate(chunk_ids, 1):
        if parent_key(c) in gold_parents:
            return i
    return None


def miss_qids_from_json(path: str, row: str) -> list[str]:
    data = json.loads(Path(path).read_text())
    if row not in data:
        raise KeyError(f"row {row!r} not in {path}; have {list(data)}")
    return [e["qid"] for e in data[row] if e["recall"] == 0.0]


def classify(q, gold_ids, gold_parents, pg, embedder, pc, bm25, reranker, config) -> dict:
    gold_records = pg.get_chunks_by_ids(gold_ids)
    if any(g not in gold_records for g in gold_ids):
        return {"cause": "bad_label", "fused_pos": None}

    dense_hits = dense_search(q.query, embedder, pc, top_k=config.dense_top_k)
    sparse_hits = sparse_search(q.query, bm25, top_k=config.sparse_top_k)
    dense_ids = [h.chunk_id for h in dense_hits]
    sparse_ids = [h.chunk_id for h in sparse_hits]
    fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)
    fused_ids = [h.chunk_id for h in fused]
    fused_pos = first_gold_pos(fused_ids, gold_parents)

    in_dense = has_gold(dense_ids, gold_parents)
    in_sparse = has_gold(sparse_ids, gold_parents)
    if not in_dense and not in_sparse:
        return {"cause": "candidate_gen", "fused_pos": fused_pos}

    pool = fused[: config.fusion_candidate_n]
    pool_ids = [h.chunk_id for h in pool]
    if not has_gold(pool_ids, gold_parents):
        return {"cause": "fusion_cutoff", "fused_pos": fused_pos}

    child_records = pg.get_chunks_by_ids(pool_ids)
    candidates = [
        RerankCandidate(
            chunk_id=h.chunk_id,
            filing_id=h.filing_id,
            parent_text=child_records[h.chunk_id].content,
        )
        for h in pool
        if h.chunk_id in child_records
    ]
    reranked = reranker.rerank(q.query, candidates, top_k=config.final_top_k)
    final_ids = [h.chunk_id for h in reranked]
    if has_gold(final_ids, gold_parents):
        return {"cause": "unexpected_hit", "fused_pos": fused_pos}
    return {"cause": "reranker_drop", "fused_pos": fused_pos}


def main(golden_qa: str, row: str, qids: list[str] | None, limit: int | None) -> int:
    try:
        questions = {q.question_id: q for q in load_golden_qa(golden_qa)}
        target = qids or miss_qids_from_json(PER_Q_JSON, row)
    except (FileNotFoundError, KeyError, GoldenQAError) as exc:
        print(f"cannot start: {exc}", file=sys.stderr)
        return 2

    if limit:
        target = target[:limit]
    print(f"Diagnosing {len(target)} misses from row {row!r}...\n")

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    config = load_retrieval_config()

    rows: list[dict] = []
    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        for i, qid in enumerate(target, 1):
            q = questions.get(qid)
            if q is None:
                print(f"  [{i}/{len(target)}] {qid}: not in golden QA, skipped")
                continue
            gold_ids = list(q.gold_chunk_ids)
            gold_parents = {p for p in (parent_key(g) for g in gold_ids) if p}
            try:
                res = classify(q, gold_ids, gold_parents, pg, embedder, pc, bm25, reranker, config)
            except Exception as exc:  # keep batch alive
                res = {"cause": f"error:{type(exc).__name__}", "fused_pos": None}
            rec = {
                "qid": qid,
                "category": getattr(q, "category", ""),
                "cause": res["cause"],
                "fused_pos": res["fused_pos"] or "",
                "query": q.query,
            }
            rows.append(rec)
            print(f"  [{i}/{len(target)}] {qid:10s} {rec['category']:<18s} {rec['cause']:<15s} fused_pos={rec['fused_pos']}")

    out = Path(OUT_CSV)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "category", "cause", "fused_pos", "query"])
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"\n=== Cause summary ({n} misses) ===")
    for cause, c in Counter(r["cause"] for r in rows).most_common():
        print(f"  {cause:<18s} {c:3d}  {c / n:5.1%}")

    print("\n=== Would a bigger pool recover them? (misses with gold in fused list) ===")
    for size in POOL_SIZES:
        rec_n = sum(1 for r in rows if r["fused_pos"] != "" and r["fused_pos"] <= size)
        print(f"  pool {size:>3d}: {rec_n:3d} of {n} ({rec_n / n:5.1%}) have gold inside")

    print("\n=== Causes by category ===")
    by_cat: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_cat[r["category"]][r["cause"]] += 1
    for cat, ctr in sorted(by_cat.items()):
        print(f"  {cat:<20s} " + ", ".join(f"{k}={v}" for k, v in ctr.most_common()))

    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden-qa", default="data/eval_sets/golden_qa.v6.jsonl")
    ap.add_argument("--row", default="full_pipeline")
    ap.add_argument("--qids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    sys.exit(main(args.golden_qa, args.row, args.qids, args.limit))