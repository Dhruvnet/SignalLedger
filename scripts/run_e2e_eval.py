"""End-to-end eval -- closes ADDITION.md sec4 step 5 / STATUS.MD flagged gap.

Runs golden_qa.jsonl questions through the FULL graph via supervisor.run_query
-- real retrieval, real synthesis, real answer_verifier, real LLM calls
(GROQ_API_KEY required). Only this catches a graph-wiring break; unit tests
on synthesis_node/answer_verifier_node in isolation cannot.

CONFIRMED from supervisor.py (not guessed):
  run_query(query, call_llm, embedder, pg, pc, bm25, reranker,
            company_query=None, entailment_checker=None) -> FinDocState (dict)

GUESSED, will likely break here first (embedder/pc/bm25/reranker
constructors are not in run_eval.py -- it only builds pg + call_llm,
since it never touches retrieval):
  - embedder: sentence-transformers wrapper, guessing a local
    Embedder()/SentenceTransformerEmbedder() class exists in
    ingestion/embedder.py per DESIGN.md sec5 (bge-small-en-v1.5).
  - pc: Pinecone client wrapper, guessing PineconeStore() in
    storage/pinecone_store.py, same pattern as PostgresStore().
  - bm25: guessing BM25Store() in storage/bm25_store.py, likely loads
    data/processed/bm25_index.json per the repo tree.
  - reranker: guessing CrossEncoderReranker() in retrieval/rerank.py,
    model pinned in embedding.yaml per DESIGN.md sec6.3.
If any of these import/constructor names are wrong, this crashes on
build_dependencies() with an ImportError/TypeError -- paste the real
constructors (ingestion/embedder.py, storage/pinecone_store.py,
storage/bm25_store.py, retrieval/rerank.py, or wherever run_ingestion.py
builds these for its own pipeline) and I'll fix this one function only.

question_id (not "id") confirmed from golden_qa.jsonl -- fixed.

Run:
    python scripts/run_e2e_eval.py
    python scripts/run_e2e_eval.py --limit 5
    python scripts/run_e2e_eval.py --ids gqa_001,gqa_005
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from dotenv import load_dotenv
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

load_dotenv()

GOLDEN_QA_PATH = Path("data/eval_sets/golden_qa.jsonl")


def build_dependencies():
    """Construct real deps once, matching run_eval.py's pattern for
    call_llm/pg. embedder/pc/bm25/reranker are GUESSED -- see module
    docstring. Returns (call_llm, embedder, pg, pc, bm25, reranker)."""
    from findocgpt.agents.groq_client import build_groq_call_llm
    from findocgpt.storage.postgres_store import PostgresStore

    call_llm = build_groq_call_llm()
    pg = PostgresStore()

    # --- GUESSED below this line ---
    from findocgpt.ingestion.embedder import Embedder
    from findocgpt.storage.pinecone_store import PineconeStore
    from findocgpt.storage.bm25_store import BM25Store
    from findocgpt.retrieval.rerank import CrossEncoderReranker

    embedder = SentenceTransformerEmbedder()
    pc = PineconeStore()
    bm25 = BM25Store()
    reranker = CrossEncoderReranker()

    return call_llm, embedder, pg, pc, bm25, reranker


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
    if limit:
        rows = rows[:limit]
    return rows


def check_one(row: dict, run_query, deps: tuple) -> dict:
    """Run one golden_qa row through the full graph. Never raises -- a
    crash on one question is reported as a result, not a batch-killer."""
    call_llm, embedder, pg, pc, bm25, reranker = deps
    qid = row.get("question_id", "<no-id>")
    query = row["query"]
    company_query = row.get("company")

    result = {
        "id": qid,
        "query": query,
        "status": "ERROR",
        "answer_present": False,
        "citations_present": False,
        "verification_report_present": False,
        "unverified_markers": 0,
        "partial_result": None,
        "error": None,
    }

    try:
        state = run_query(
            query,
            call_llm=call_llm,
            embedder=embedder,
            pg=pg,
            pc=pc,
            bm25=bm25,
            reranker=reranker,
            company_query=company_query,
        )
    except Exception as exc:  # noqa: BLE001 -- intentionally broad, diagnostic harness
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        return result

    answer = state.get("answer")
    citations = state.get("citations") or []
    verification_report = state.get("verification_report")

    result["answer_present"] = answer is not None and answer != ""
    result["citations_present"] = len(citations) > 0
    result["verification_report_present"] = verification_report is not None
    result["partial_result"] = state.get("partial_result", False)
    result["unverified_markers"] = (answer or "").count("[unverified:")

    if result["verification_report_present"] and (
        result["partial_result"]
        or (result["answer_present"] and result["citations_present"])
    ):
        result["status"] = "OK"
    else:
        result["status"] = "STRUCTURAL_FAIL"

    return result


def main():
    parser = argparse.ArgumentParser(
        description="E2E smoke test: golden_qa through the full graph"
    )
    parser.add_argument(
        "--limit", type=int, default=10, help="max questions to run (default 10)"
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="comma-separated question_ids to run instead of --limit",
    )
    args = parser.parse_args()

    only_ids = set(args.ids.split(",")) if args.ids else None
    rows = load_golden_qa(
        GOLDEN_QA_PATH, limit=None if only_ids else args.limit, only_ids=only_ids
    )

    if not rows:
        print(f"No matching rows in {GOLDEN_QA_PATH}")
        sys.exit(1)

    try:
        from findocgpt.agents.supervisor import run_query
    except ImportError as exc:
        print(
            f"FATAL: could not import run_query from findocgpt.agents.supervisor: {exc}"
        )
        sys.exit(1)

    try:
        deps = build_dependencies()
    except Exception as exc:  # noqa: BLE001
        print(f"FATAL: build_dependencies() failed: {type(exc).__name__}: {exc}")
        print(
            "This is the guessed constructor block -- paste the real embedder/pc/bm25/reranker"
        )
        print(
            "construction code (from run_ingestion.py or wherever run_eval.py's siblings build them)"
        )
        print("and I will fix build_dependencies() only.")
        traceback.print_exc()
        sys.exit(1)

    results = []
    for i, row in enumerate(rows, 1):
        qid = row.get("question_id", "<no-id>")
        print(f"[{i}/{len(rows)}] {qid}: {row['query'][:70]}...", flush=True)
        r = check_one(row, run_query, deps)
        print(
            f"[{i}/{len(rows)}] {qid}: {r['status']}"
            + (f" ({r['error']})" if r["error"] else ""),
            flush=True,
        )
        results.append(r)

    ok = sum(1 for r in results if r["status"] == "OK")
    fail = sum(1 for r in results if r["status"] == "STRUCTURAL_FAIL")
    errored = sum(1 for r in results if r["status"] == "ERROR")

    print(
        f"\n{'ID':<10} {'STATUS':<16} {'answer':<8} {'cites':<7} {'verif':<7} {'unverif':<8} {'partial':<8}"
    )
    for r in results:
        print(
            f"{r['id']:<10} {r['status']:<16} {str(r['answer_present']):<8} "
            f"{str(r['citations_present']):<7} {str(r['verification_report_present']):<7} "
            f"{r['unverified_markers']:<8} {str(r['partial_result']):<8}"
        )
        if r["error"]:
            print(f"    ERROR: {r['error']}")

    print(
        f"\n{ok} OK / {fail} STRUCTURAL_FAIL / {errored} ERROR  (of {len(results)} run)"
    )

    if fail or errored:
        sys.exit(1)


if __name__ == "__main__":
    main()
