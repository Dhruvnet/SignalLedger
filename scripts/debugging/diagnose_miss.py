"""
scripts/diagnose_miss.py

Explain WHY one golden question missed. Reruns the retrieval stages for that
question and reports where the gold parent(s) land at each stage:

  dense top-N -> sparse top-N -> RRF fused -> fusion pool -> reranked -> final top-k

Reading the output:
  * gold missing from dense AND sparse  -> candidate generation failure
  * gold in fused but rank > pool size  -> fusion cutoff dropped it
  * gold in pool but reranked below k   -> reranker dropped it
  * gold ids not found in Postgres      -> label points at nothing (bad label)
  * gold text does not answer the query -> label is wrong; fix golden QA

Usage:
    python scripts/diagnose_miss.py --qid g2_114
    python scripts/diagnose_miss.py --qid g2_114 --golden-qa data/eval_sets/golden_qa.v4.jsonl

UNTESTED against the real stores: adjust attribute names if your hit/record
objects differ from what ablation_runner.py uses (chunk_id, filing_id, content).
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from findocgpt.eval.golden_qa import GoldenQAError, load_golden_qa
from findocgpt.eval.gold_matching import parent_key
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.retriever import load_retrieval_config
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

SNIPPET = 500


def parent_rank(chunk_ids: list[str], gold_parents: set[str]) -> int | None:
    """1-based rank over deduped parents of first gold parent. None = absent."""
    seen: set[str] = set()
    rank = 0
    for c in chunk_ids:
        p = parent_key(c)
        if p and p not in seen:
            seen.add(p)
            rank += 1
            if p in gold_parents:
                return rank
    return None


def n_parents(chunk_ids: list[str]) -> int:
    return len({p for p in (parent_key(c) for c in chunk_ids) if p})


def show(stage: str, ids: list[str], gold_parents: set[str]) -> None:
    r = parent_rank(ids, gold_parents)
    where = f"rank {r} of {n_parents(ids)} parents" if r else f"ABSENT ({n_parents(ids)} parents)"
    print(f"  {stage:<22s} {where}")


def snippet(text: str | None) -> str:
    t = (text or "").replace("\n", " ").strip()
    return t[:SNIPPET] + ("..." if len(t) > SNIPPET else "")


def main(golden_qa: str, qid: str) -> int:
    try:
        questions = load_golden_qa(golden_qa)
    except (FileNotFoundError, GoldenQAError) as exc:
        print(f"cannot load golden QA: {exc}", file=sys.stderr)
        return 2

    q = next((x for x in questions if x.question_id == qid), None)
    if q is None:
        print(f"question_id {qid!r} not in {golden_qa}", file=sys.stderr)
        return 2

    gold_ids = list(q.gold_chunk_ids)
    gold_parents = {p for p in (parent_key(g) for g in gold_ids) if p}

    print(f"qid        : {q.question_id}")
    print(f"category   : {getattr(q, 'category', None)}")
    print(f"cik / years: {getattr(q, 'cik', None)} / {getattr(q, 'fiscal_years', None)}")
    print(f"query      : {q.query}")
    print(f"gold ids   : {gold_ids}")
    print(f"gold parent: {sorted(gold_parents)}\n")

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    config = load_retrieval_config()

    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        gold_records = pg.get_chunks_by_ids(gold_ids)
        missing = [g for g in gold_ids if g not in gold_records]
        if missing:
            print(f"!! gold ids NOT FOUND in Postgres: {missing}  -> label is bad\n")

        dense_hits = dense_search(q.query, embedder, pc, top_k=config.dense_top_k)
        sparse_hits = sparse_search(q.query, bm25, top_k=config.sparse_top_k)
        fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)
        pool = fused[: config.fusion_candidate_n]

        dense_ids = [h.chunk_id for h in dense_hits]
        sparse_ids = [h.chunk_id for h in sparse_hits]
        fused_ids = [h.chunk_id for h in fused]
        pool_ids = [h.chunk_id for h in pool]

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
        reranked = reranker.rerank(q.query, candidates, top_k=max(len(candidates), 1))
        reranked_ids = [h.chunk_id for h in reranked]
        final_ids = reranked_ids[: config.final_top_k]

        print("Where gold parent lands:")
        show(f"dense (top {config.dense_top_k})", dense_ids, gold_parents)
        show(f"sparse (top {config.sparse_top_k})", sparse_ids, gold_parents)
        show("rrf fused (all)", fused_ids, gold_parents)
        show(f"pool (top {config.fusion_candidate_n})", pool_ids, gold_parents)
        show("reranked (full pool)", reranked_ids, gold_parents)
        show(f"final (top {config.final_top_k})", final_ids, gold_parents)

        print("\nFinal top-k retrieved:")
        final_records = pg.get_chunks_by_ids(final_ids)
        for i, cid in enumerate(final_ids, 1):
            rec = final_records.get(cid)
            tag = "GOLD" if parent_key(cid) in gold_parents else "    "
            print(f"  {i}. [{tag}] {cid}")
            print(f"       {snippet(getattr(rec, 'content', None))}")

        print("\nGold chunk text (does it actually answer the query?):")
        for gid in gold_ids:
            rec = gold_records.get(gid)
            print(f"  {gid}")
            print(f"       {snippet(getattr(rec, 'content', None))}")

    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden-qa", default="data/eval_sets/golden_qa.v4.jsonl")
    ap.add_argument("--qid", required=True)
    args = ap.parse_args()
    sys.exit(main(args.golden_qa, args.qid))