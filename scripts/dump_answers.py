"""Print full answer text + citations for a batch of golden_qa questions --
run_e2e_eval.py only checks booleans and discards this, this doesn't.

Run:
    python scripts/dump_answers.py --limit 15
    python scripts/dump_answers.py --ids gqa_035,gqa_040,gqa_044
"""

from __future__ import annotations
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import argparse
import json
from pathlib import Path

from findocgpt.agents.supervisor import run_query
from findocgpt.agents.groq_client import build_groq_call_llm
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.retrieval.rerank import CrossEncoderReranker

GOLDEN_QA_PATH = Path("data/eval_sets/golden_qa.jsonl")


def load_golden_qa(
    path: Path, limit: int | None, only_ids: set[str] | None
) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if only_ids and row.get("question_id") not in only_ids:
                continue
            rows.append(row)
    if not only_ids and limit:
        rows = rows[:limit]
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Dump full answer text + citations for golden_qa questions"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="max questions to run (default 15, ignored if --ids given)",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="comma-separated question_ids to run instead of --limit",
    )
    args = parser.parse_args()

    only_ids = set(args.ids.split(",")) if args.ids else None
    rows = load_golden_qa(GOLDEN_QA_PATH, limit=args.limit, only_ids=only_ids)

    if not rows:
        print(f"No matching rows in {GOLDEN_QA_PATH}")
        sys.exit(1)

    call_llm = build_groq_call_llm()
    pg = PostgresStore()
    embedder = SentenceTransformerEmbedder()
    pc = PineconeStore()
    bm25 = BM25Store()
    reranker = CrossEncoderReranker()

    for row in rows:
        qid = row.get("question_id", "<no-id>")
        state = run_query(
            row["query"],
            call_llm=call_llm,
            embedder=embedder,
            pg=pg,
            pc=pc,
            bm25=bm25,
            reranker=reranker,
            company_query=row.get("company"),
        )
        print(f"\n{'='*70}\n{qid}: {row['query']}")
        print(f"--- ANSWER ---\n{state.get('answer')}")
        print(f"--- CITATIONS --- {state.get('citations')}")
        print(f"--- PARTIAL REASON --- {state.get('partial_result_reason')}")


if __name__ == "__main__":
    main()
