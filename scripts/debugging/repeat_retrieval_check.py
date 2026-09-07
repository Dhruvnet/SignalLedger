"""
scripts/repeat_retrieval_check.py

Isolates retrieval-only variance. Same query, same embedder/pg/pc/bm25/reranker
instances, called N times in a row. If chunk_ids differ across calls, retrieval
itself is non-deterministic (Pinecone ANN, embedding float variance, or the
set() ordering bug in retriever.py's parent_ids expansion).

Run:
    python scripts/repeat_retrieval_check.py --id gqa_035 --repeat 5
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.retriever import retrieve
from findocgpt.retrieval.rerank import CrossEncoderReranker
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

GOLDEN_QA_PATH = Path("data/eval_sets/golden_qa.jsonl")


def load_row(qid: str) -> dict:
    with open(GOLDEN_QA_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("question_id") == qid:
                return row
    raise SystemExit(f"{qid} not found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    row = load_row(args.id)
    query = row["query"]
    print(f"Query: {query}\n")

    embedder = SentenceTransformerEmbedder()
    pg = PostgresStore()
    pc = PineconeStore()
    bm25 = BM25Store()
    reranker = CrossEncoderReranker()

    seen: list[list[str]] = []
    for i in range(1, args.repeat + 1):
        hits = retrieve(query, embedder, pg, pc, bm25, reranker)
        ids = [h.chunk_id for h in hits]
        seen.append(ids)
        print(f"repeat {i}: {ids}")

    all_same = all(s == seen[0] for s in seen)
    print(f"\n{'IDENTICAL across all repeats' if all_same else 'DIFFERED across repeats'}")

    if not all_same:
        for i, ids in enumerate(seen, 1):
            print(f"  repeat {i}: {sorted(ids)}")


if __name__ == "__main__":
    main()