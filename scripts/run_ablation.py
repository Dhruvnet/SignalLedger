"""
scripts/run_ablation.py

Runs the full Batch 11 retrieval ablation table against
data/eval_sets/golden_qa.jsonl and writes a Markdown report (bootstrap CIs +
paired significance vs the row above, per DESIGN.md §9.4).

Requires data/eval_sets/golden_qa.jsonl to already exist with real,
hand-labeled (query, gold_chunk_ids) pairs -- this script does NOT generate
that file. See scripts/build_golden_qa_candidates.py for a helper that pulls
candidate chunks to label from.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --golden-qa data/eval_sets/golden_qa.jsonl --out docs/eval_report.md
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()

from findocgpt.eval.ablation_runner import (
    AblationResult,
    run_dense_ablation,
    run_full_ablation,
    run_hybrid_rrf_ablation,
    run_naive_baseline_ablation,
    run_parent_expansion_ablation,
    run_sparse_ablation,
)
from findocgpt.eval.golden_qa import (
    GoldenQAError,
    load_golden_qa,
    validate_gold_chunk_ids,
)
from findocgpt.eval.report_generator import generate_ablation_report
from findocgpt.eval.significance import (
    bootstrap_confidence_interval,
    paired_permutation_test,
)
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.rerank import CrossEncoderReranker
from findocgpt.retrieval.retriever import load_retrieval_config
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore


def _known_chunk_ids(pg: PostgresStore) -> set[str]:
    """Only chunks from filings marked 'complete' -- a flat SELECT over the
    whole chunks table would also count rows from 'partial'/'failed'
    filings, which shouldn't count as valid golden-label targets."""
    known_chunk_ids: set[str] = set()
    for filing in pg.list_filings(status="complete"):
        known_chunk_ids.update(pg.get_chunk_ids_for_filing(filing["id"]))
    return known_chunk_ids


def _filters_by_question_id(pg: PostgresStore, questions) -> dict[str, dict]:
    """Scope each question to its own filing, same fix as the Batch 7
    isolation test -- derived from the question's own gold chunk, no
    manual filing_id bookkeeping needed."""
    all_gold_ids = [cid for q in questions for cid in q.gold_chunk_ids]
    records = pg.get_chunks_by_ids(all_gold_ids)

    filters: dict[str, dict] = {}
    for q in questions:
        if not q.gold_chunk_ids:
            continue
        filing_ids = {records[cid].filing_id for cid in q.gold_chunk_ids if cid in records}
        if len(filing_ids) == 1:
            filters[q.question_id] = {"filing_id": {"$eq": filing_ids.pop()}}
        elif len(filing_ids) > 1:
            filters[q.question_id] = {"filing_id": {"$in": list(filing_ids)}}  # needs $in support in dense_search/Pinecone filter builder — check PineconeStore.query() handles this operator
    return filters


def main(golden_qa_path: str, out_path: str) -> int:
    try:
        questions = load_golden_qa(golden_qa_path)
    except (FileNotFoundError, GoldenQAError) as exc:
        print(f"Cannot run ablation: {exc}", file=sys.stderr)
        return 2
    
     # NEW — exclude questions whose gold chunks reference filings not in
    # the current corpus (JPM/KO/other-company FY2020 never re-ingested)
    EXCLUDED_IDS = {"gqa_035", "gqa_036"}
    questions = [q for q in questions if q.question_id not in EXCLUDED_IDS]
    print(f"Excluded {len(EXCLUDED_IDS)} out-of-corpus questions: {EXCLUDED_IDS}")

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    config = load_retrieval_config()

    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        try:
            validate_gold_chunk_ids(questions, _known_chunk_ids(pg))
        except GoldenQAError as exc:
            print(f"golden_qa.jsonl validation failed: {exc}", file=sys.stderr)
            return 2

        filters_by_qid = _filters_by_question_id(pg, questions)

        print(f"Running ablation over {len(questions)} questions...")

        results: list[AblationResult] = [
            run_naive_baseline_ablation(
                questions, embedder, pc, config
            ),  # unfiltered by design — it's the floor
            run_dense_ablation(
                questions, embedder, pc, config, filters_by_qid
            ),  # CHANGED: added filters_by_qid
            run_sparse_ablation(
                questions, bm25, config, filters_by_qid
            ),  # CHANGED: added filters_by_qid
            run_hybrid_rrf_ablation(
                questions, embedder, pc, bm25, config, filters_by_qid
            ),  # CHANGED: was called twice before, now once
            run_parent_expansion_ablation(
                questions, embedder, pc, bm25, pg, config, filters_by_qid
            ),
            run_full_ablation(
                questions, embedder, pc, bm25, pg, reranker, config, filters_by_qid
            ),
        ]

        for r in results:
            print(
                f"  {r.name:24s} P@5={r.mean_precision_at_5:.3f}  "
                f"R@5={r.mean_recall_at_5:.3f}  MRR={r.mean_mrr:.3f}"
            )

    precision_cis = {
        r.name: bootstrap_confidence_interval(r.precision_at_5_values) for r in results
    }

    comparisons = {}
    for prev, curr in zip(results, results[1:]):
        comparisons[(prev.name, curr.name)] = paired_permutation_test(
            prev.precision_at_5_values, curr.precision_at_5_values
        )

    report_path = generate_ablation_report(
        results, precision_cis, comparisons, out_path
    )
    print(f"\nReport written: {report_path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-qa", default="data/eval_sets/golden_qa.remapped.jsonl")
    parser.add_argument("--out", default="docs/v1_eval_methodology_report.md")
    args = parser.parse_args()
    sys.exit(main(args.golden_qa, args.out))
