"""
scripts/run_ablation.py

Runs the Batch 11 retrieval ablation table against a golden QA file and
writes a Markdown report (bootstrap CIs + paired significance vs the row
above, per DESIGN.md §9.4).

Requires golden QA jsonl with real, hand-labeled (query, gold_chunk_ids)
pairs -- this script does NOT generate that file. See
scripts/build_golden_qa_candidates.py for a labeling helper.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --golden-qa data/eval_sets/golden_qa.jsonl --out docs/eval_report.md
    python scripts/run_ablation.py --limit 20            # same 20 each time
    python scripts/run_ablation.py --limit 20 --seed 7   # different 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import random

from dotenv import load_dotenv

load_dotenv()

from findocgpt.eval.ablation_runner import (
    AblationResult,
    run_full_ablation,
    run_hybrid_rrf_ablation,
    run_naive_baseline_ablation,
    run_sparse_ablation,
)
from findocgpt.eval.golden_qa import (
    GoldenQAError,
    load_golden_qa,
    validate_gold_chunk_ids,
)
from findocgpt.eval.report_generator import (
    METRICS,
    generate_ablation_report,
    values,
)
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

# (baseline, candidate). naive_baseline = dense top-5, the standard naive RAG row.
PAIRS = [
    ("naive_baseline", "sparse"),
    ("sparse", "hybrid_rrf"),
    ("hybrid_rrf", "full_pipeline"),
    ("naive_baseline", "full_pipeline"),
]


def _known_chunk_ids(pg: PostgresStore) -> set[str]:
    """Only chunks from filings marked 'complete' -- 'partial'/'failed'
    filings shouldn't count as valid golden-label targets."""
    known_chunk_ids: set[str] = set()
    for filing in pg.list_filings(status="complete"):
        known_chunk_ids.update(pg.get_chunk_ids_for_filing(filing["id"]))
    return known_chunk_ids


def main(golden_qa_path: str, out_path: str, limit: int | None = None, seed: int = 42) -> int:
    try:
        questions = load_golden_qa(golden_qa_path)
    except (FileNotFoundError, GoldenQAError) as exc:
        print(f"Cannot run ablation: {exc}", file=sys.stderr)
        return 2

    if limit is not None and limit < len(questions):
        questions = random.Random(seed).sample(questions, limit)
        print(f"Random sample of {len(questions)} questions (seed={seed}).")

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    config = load_retrieval_config()
    print(config)

    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        try:
            validate_gold_chunk_ids(questions, _known_chunk_ids(pg))
        except GoldenQAError as exc:
            print(f"golden QA validation failed: {exc}", file=sys.stderr)
            return 2

        print(f"Running ablation over {len(questions)} questions...")

        results: list[AblationResult] = [
            run_naive_baseline_ablation(questions, embedder, pc, config),
            run_sparse_ablation(questions, bm25, config),
            run_hybrid_rrf_ablation(questions, embedder, pc, bm25, config),
            run_full_ablation(
                questions, embedder, pc, bm25, pg, reranker, config
            ),
        ]

        for r in results:
            print(
                f"  {r.name:24s} P@5={r.mean_precision_at_5:.3f}  "
                f"R@5={r.mean_recall_at_5:.3f}  MRR={r.mean_mrr:.3f}"
            )

    cis = {
        r.name: {m: bootstrap_confidence_interval(values(r, m)) for m in METRICS}
        for r in results
    }

    by = {r.name: r for r in results}

    comparisons = {
        m: {
            (a, b): paired_permutation_test(values(by[a], m), values(by[b], m))
            for a, b in PAIRS
        }
        for m in METRICS
    }

    print("\nPaired tests (raw p, Holm applied in report):")
    for m in METRICS:
        for (a, b), t in comparisons[m].items():
            print(
                f"  {a} -> {b} | {m:4s} d={t.mean_difference:+.4f} "
                f"p={t.p_value:.4f} CI=[{t.confidence_interval.lower:+.3f}, "
                f"{t.confidence_interval.upper:+.3f}]"
            )

    per_q_path = Path("data/eval_sets/ablation_per_question.json")
    per_q_path.parent.mkdir(parents=True, exist_ok=True)
    with per_q_path.open("w") as f:
        json.dump(
            {
                r.name: [
                    {
                        "qid": e.question_id,
                        "ids": list(e.retrieved_chunk_ids),
                        "mrr": e.metrics.mrr,
                        "recall": e.metrics.recall_at_5,
                    }
                    for e in r.evaluations
                ]
                for r in results
            },
            f,
            indent=1,
        )

    report_path = generate_ablation_report(results, cis, comparisons, out_path)
    print(f"\nReport written: {report_path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-qa", default="data/eval_sets/golden_qa.v4.jsonl")
    parser.add_argument("--out", default="docs/ablation_report.md")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    sys.exit(main(args.golden_qa, args.out, args.limit, args.seed))
    
    
    
# old version 
# """
# scripts/run_ablation.py

# Runs the full Batch 11 retrieval ablation table against
# data/eval_sets/golden_qa.jsonl and writes a Markdown report (bootstrap CIs +
# paired significance vs the row above, per DESIGN.md §9.4).

# Requires data/eval_sets/golden_qa.jsonl to already exist with real,
# hand-labeled (query, gold_chunk_ids) pairs -- this script does NOT generate
# that file. See scripts/build_golden_qa_candidates.py for a helper that pulls
# candidate chunks to label from.

# Usage:
#     python scripts/run_ablation.py
#     python scripts/run_ablation.py --golden-qa data/eval_sets/golden_qa.jsonl --out docs/eval_report.md
# """

# from __future__ import annotations

# import argparse
# import json
# import sys

# from dotenv import load_dotenv

# load_dotenv()

# from findocgpt.eval.ablation_runner import (
#     AblationResult,
#     run_dense_ablation,
#     run_full_ablation,
#     run_hybrid_rrf_ablation,
#     run_naive_baseline_ablation,
#     # run_parent_expansion_ablation,
#     run_sparse_ablation,
# )
# from findocgpt.eval.golden_qa import (
#     GoldenQAError,
#     load_golden_qa,
#     validate_gold_chunk_ids,
# )
# from findocgpt.eval.report_generator import (
#     METRICS,
#     generate_ablation_report,
#     values,
# )
# from findocgpt.eval.significance import (
#     bootstrap_confidence_interval,
#     paired_permutation_test,
# )
# from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
# from findocgpt.retrieval.rerank import CrossEncoderReranker
# from findocgpt.retrieval.retriever import load_retrieval_config
# from findocgpt.storage.bm25_store import BM25Store
# from findocgpt.storage.pinecone_store import PineconeStore
# from findocgpt.storage.postgres_store import PostgresStore
# from pathlib import Path


# def _known_chunk_ids(pg: PostgresStore) -> set[str]:
#     """Only chunks from filings marked 'complete' -- a flat SELECT over the
#     whole chunks table would also count rows from 'partial'/'failed'
#     filings, which shouldn't count as valid golden-label targets."""
#     known_chunk_ids: set[str] = set()
#     for filing in pg.list_filings(status="complete"):
#         known_chunk_ids.update(pg.get_chunk_ids_for_filing(filing["id"]))
#     return known_chunk_ids


# def _filters_by_question_id(pg: PostgresStore, questions) -> dict[str, dict]:
#     """Scope each question to its own filing, same fix as the Batch 7
#     isolation test -- derived from the question's own gold chunk, no
#     manual filing_id bookkeeping needed."""
#     all_gold_ids = [cid for q in questions for cid in q.gold_chunk_ids]
#     records = pg.get_chunks_by_ids(all_gold_ids)

#     filters: dict[str, dict] = {}
#     for q in questions:
#         if not q.gold_chunk_ids:
#             continue
#         filing_ids = {
#             records[cid].filing_id for cid in q.gold_chunk_ids if cid in records
#         }
#         if len(filing_ids) == 1:
#             filters[q.question_id] = {"filing_id": {"$eq": filing_ids.pop()}}
#         elif len(filing_ids) > 1:
#             filters[q.question_id] = {
#                 "filing_id": {"$in": list(filing_ids)}
#             }  # needs $in support in dense_search/Pinecone filter builder — check PineconeStore.query() handles this operator
#     return filters


# def main(golden_qa_path: str, out_path: str, limit: int | None = None) -> int:
#     try:
#         questions = load_golden_qa(golden_qa_path)
#     except (FileNotFoundError, GoldenQAError) as exc:
#         print(f"Cannot run ablation: {exc}", file=sys.stderr)
#         return 2

#     if limit is not None:
#         questions = questions[:limit]
#         print(f"Limited ablation to {len(questions)} questions.")

#     # NEW — exclude questions whose gold chunks reference filings not in
#     # the current corpus (JPM/KO/other-company FY2020 never re-ingested)
#     EXCLUDED_IDS = {"gqa_035", "gqa_036"}
#     questions = [q for q in questions if q.question_id not in EXCLUDED_IDS]
#     print(f"Excluded {len(EXCLUDED_IDS)} out-of-corpus questions: {EXCLUDED_IDS}")

#     embedder = SentenceTransformerEmbedder()
#     reranker = CrossEncoderReranker()
#     config = load_retrieval_config()

#     with PostgresStore() as pg:
#         pc = PineconeStore()
#         bm25 = BM25Store()

#         try:
#             validate_gold_chunk_ids(questions, _known_chunk_ids(pg))
#         except GoldenQAError as exc:
#             print(f"golden_qa.jsonl validation failed: {exc}", file=sys.stderr)
#             return 2

#         filters_by_qid = _filters_by_question_id(pg, questions)
#         NO_FILTER: dict[str, dict] = {}

#         print(f"Running ablation over {len(questions)} questions...")

#         results: list[AblationResult] = [
#             # --- honest rows: no oracle filter ---
#             run_naive_baseline_ablation(questions, embedder, pc, config),
#             run_dense_ablation(
#                 questions, embedder, pc, config, NO_FILTER, name="dense_unfiltered"
#             ),
#             run_sparse_ablation(
#                 questions, bm25, config, NO_FILTER, name="sparse_unfiltered"
#             ),
#             run_hybrid_rrf_ablation(
#                 questions,
#                 embedder,
#                 pc,
#                 bm25,
#                 config,
#                 NO_FILTER,
#                 name="hybrid_unfiltered",
#             ),
#             run_full_ablation(
#                 questions,
#                 embedder,
#                 pc,
#                 bm25,
#                 pg,
#                 reranker,
#                 config,
#                 NO_FILTER,
#                 name="full_unfiltered",
#             ),
#             # --- oracle rows: filing scoped from gold chunk ---
#             run_dense_ablation(
#                 questions, embedder, pc, config, filters_by_qid, name="dense_oracle"
#             ),
#             run_sparse_ablation(
#                 questions, bm25, config, filters_by_qid, name="sparse_oracle"
#             ),
#             run_hybrid_rrf_ablation(
#                 questions,
#                 embedder,
#                 pc,
#                 bm25,
#                 config,
#                 filters_by_qid,
#                 name="hybrid_oracle",
#             ),
#             run_full_ablation(
#                 questions,
#                 embedder,
#                 pc,
#                 bm25,
#                 pg,
#                 reranker,
#                 config,
#                 filters_by_qid,
#                 name="full_oracle",
#             ),
#         ]

#         for r in results:
#             print(
#                 f"  {r.name:24s} P@5={r.mean_precision_at_5:.3f}  "
#                 f"R@5={r.mean_recall_at_5:.3f}  MRR={r.mean_mrr:.3f}"
#             )

#     cis = {
#         r.name: {m: bootstrap_confidence_interval(values(r, m)) for m in METRICS}
#         for r in results
#     }

#     by = {r.name: r for r in results}

#     PAIRS = [
#         ("naive_baseline", "dense_unfiltered"),
#         ("dense_unfiltered", "sparse_unfiltered"),
#         ("sparse_unfiltered", "hybrid_unfiltered"),
#         ("hybrid_unfiltered", "full_unfiltered"),
#         ("sparse_unfiltered", "full_unfiltered"),
#         ("dense_oracle", "sparse_oracle"),
#         ("sparse_oracle", "hybrid_oracle"),
#         ("hybrid_oracle", "full_oracle"),
#         ("sparse_oracle", "full_oracle"),
#     ]

#     comparisons = {
#         m: {
#             (a, b): paired_permutation_test(values(by[a], m), values(by[b], m))
#             for a, b in PAIRS
#         }
#         for m in METRICS
#     }

#     print("\nPaired tests (raw p, Holm applied in report):")
#     for m in METRICS:
#         for (a, b), t in comparisons[m].items():
#             print(
#                 f"  {a} -> {b} | {m:4s} d={t.mean_difference:+.4f} "
#                 f"p={t.p_value:.4f} CI=[{t.confidence_interval.lower:+.3f}, "
#                 f"{t.confidence_interval.upper:+.3f}]"
#             )

#     per_q_path = Path("data/eval_sets/ablation_per_question.json")
#     per_q_path.parent.mkdir(parents=True, exist_ok=True)
#     with per_q_path.open("w") as f:
#         json.dump(
#             {
#                 r.name: [
#                     {
#                         "qid": e.question_id,
#                         "ids": list(e.retrieved_chunk_ids),
#                         "mrr": e.metrics.mrr,
#                         "recall": e.metrics.recall_at_5,
#                     }
#                     for e in r.evaluations
#                 ]
#                 for r in results
#             },
#             f,
#             indent=1,
#         )

#     report_path = generate_ablation_report(results, cis, comparisons, out_path)
#     print(f"\nReport written: {report_path}")
#     return 0


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument("--golden-qa", default="data/eval_sets/golden_qa.v2.jsonl")
#     parser.add_argument("--out", default="docs/ablation_v3_delete_later.md")
#     parser.add_argument("--limit", type=int, default=None)
#     args = parser.parse_args()
#     sys.exit(main(args.golden_qa, args.out, args.limit))
