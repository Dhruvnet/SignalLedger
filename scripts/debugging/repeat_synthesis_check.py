"""
scripts/repeat_synthesis_check.py

Isolates synthesis-only variance from retrieval variance -- same pattern as
run_eval.py's --repeat diagnostic (STATUS.md §4.7), applied to synthesis_node
instead of the entailment judge.

Retrieval runs ONCE, evidence_pack is captured and reused across N synthesis
calls. If retrieval is the variable, this removes it -- any variance seen
here can only come from call_llm itself (same model, temp=0, seed=42).

Run:
    python scripts/repeat_synthesis_check.py --id gqa_035 --repeat 5
"""

from __future__ import annotations
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import argparse
import json
from pathlib import Path

from findocgpt.agents.groq_client import build_groq_call_llm
from findocgpt.agents.synthesis import (
    SYNTHESIS_SYSTEM_PROMPT,
    _extract_claims,
    _format_synthesis_prompt,
)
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
    raise SystemExit(f"{qid} not found in {GOLDEN_QA_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="single question_id, e.g. gqa_035")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    row = load_row(args.id)
    query = row["query"]

    print(f"Query: {query}")
    print("Running retrieval ONCE, reusing evidence_pack across all repeats...\n")

    embedder = SentenceTransformerEmbedder()
    pg = PostgresStore()
    pc = PineconeStore()
    bm25 = BM25Store()
    reranker = CrossEncoderReranker()

    hits = retrieve(query, embedder, pg, pc, bm25, reranker)
    if not hits:
        print("Retrieval returned zero hits -- can't isolate synthesis, evidence_pack is empty.")
        sys.exit(1)

    chunks = [
        {"chunk_id": h.chunk_id, "filing_id": h.filing_id, "text": h.parent_text}
        for h in hits
    ]
    print(f"Retrieved {len(chunks)} chunks (frozen for all repeats): "
          f"{[c['chunk_id'] for c in chunks]}\n")

    call_llm = build_groq_call_llm()
    user_prompt = _format_synthesis_prompt(query, chunks)
    valid_chunk_ids = {c["chunk_id"] for c in chunks}

    for i in range(1, args.repeat + 1):
        raw_answer = call_llm(SYNTHESIS_SYSTEM_PROMPT, user_prompt)
        claims = _extract_claims(raw_answer)
        claims = [c for c in claims if c.cited_chunk_id in valid_chunk_ids]

        not_found = "Not found in the provided filings" in raw_answer

        print(f"--- repeat {i}/{args.repeat} ---")
        print(f"not_found={not_found}  citations={[c.cited_chunk_id for c in claims]}")
        print(f"answer: {raw_answer[:200]}{'...' if len(raw_answer) > 200 else ''}\n")


if __name__ == "__main__":
    main()