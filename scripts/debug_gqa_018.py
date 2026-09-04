"""One-off debug: print raw synthesis output + full agent_trace for gqa_018."""
from __future__ import annotations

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

# --- load the one row ---
row = None
with open(GOLDEN_QA_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("question_id") == "gqa_018":
            row = r
            break

if row is None:
    raise SystemExit("gqa_018 not found in golden_qa.jsonl")

# --- build deps (same as run_e2e_eval.py's build_dependencies) ---
call_llm = build_groq_call_llm()
pg = PostgresStore()
embedder = SentenceTransformerEmbedder()
pc = PineconeStore()
bm25 = BM25Store()
reranker = CrossEncoderReranker()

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

print("=== ANSWER ===")
print(repr(state.get("answer")))
print("\n=== CITATIONS ===")
print(state.get("citations"))
print("\n=== PARTIAL_RESULT_REASON ===")
print(state.get("partial_result_reason"))
print("\n=== AGENT TRACE ===")
for step in state.get("agent_trace", []):
    print(json.dumps(step, indent=2, default=str))