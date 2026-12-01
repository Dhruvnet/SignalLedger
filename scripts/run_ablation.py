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

def _save_stage_checkpoint(
    results: list[AblationResult],
    path: Path,
) -> None:
    """Atomically save all completed ablation stages."""
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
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
    }

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    temp_path.replace(path)

def main(
    golden_qa_path: str,
    out_path: str,
    limit: int | None = None,
    seed: int = 42,
    filtered: bool = True,
) -> int:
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
    from findocgpt.eval import ablation_runner

    ablation_runner.RESUME_PATH = Path(
        "data/eval_sets/ablation_resume_v2"
        + ("" if filtered else ".nofilter")
        + ".json"
    )
    print(config)
    print(
        f"Scope mode: "
        f"{'cik+fiscal_year from gold filing' if filtered else 'NONE (whole corpus)'}"
    )

    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        try:
            validate_gold_chunk_ids(questions, _known_chunk_ids(pg))
        except GoldenQAError as exc:
            print(f"golden QA validation failed: {exc}", file=sys.stderr)
            return 2

        print(f"Running ablation over {len(questions)} questions...")

        results: list[AblationResult] = []

        checkpoint_path = Path(
            "data/eval_sets/ablation_per_question_v2"
            + ("" if filtered else ".nofilter")
            + ".json"
        )

        stages = [
            (
                "naive_baseline",
                lambda: run_naive_baseline_ablation(
                    questions, embedder, pc, pg, config, filtered
                ),
            ),
            (
                "sparse",
                lambda: run_sparse_ablation(
                    questions, bm25, pg, config, filtered
                ),
            ),
            (
                "hybrid_rrf",
                lambda: run_hybrid_rrf_ablation(
                    questions, embedder, pc, bm25, pg, config, filtered
                ),
            ),
            (
                "full_pipeline",
                lambda: run_full_ablation(
                    questions, embedder, pc, bm25, pg, reranker, config, filtered
                ),
            ),
        ]

        for stage_name, run_stage in stages:
            result = run_stage()
            results.append(result)

            _save_stage_checkpoint(results, checkpoint_path)
            print(f"  [checkpoint] Saved through {stage_name}")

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

    # per_q_path = Path(
    #     "data/eval_sets/ablation_per_question_v2"
    #     + ("" if filtered else ".nofilter")
    #     + ".json"
    # )
    # per_q_path.parent.mkdir(parents=True, exist_ok=True)
    # with per_q_path.open("w") as f:
    #     json.dump(
    #         {
    #             r.name: [
    #                 {
    #                     "qid": e.question_id,
    #                     "ids": list(e.retrieved_chunk_ids),
    #                     "mrr": e.metrics.mrr,
    #                     "recall": e.metrics.recall_at_5,
    #                 }
    #                 for e in r.evaluations
    #             ]
    #             for r in results
    #         },
    #         f,
    #         indent=1,
    #     )

    report_path = generate_ablation_report(results, cis, comparisons, out_path)
    print(f"\nReport written: {report_path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-qa", default="data/eval_sets/golden_qa.v6.jsonl")
    parser.add_argument("--out", default="docs/ablation_report_v2.md")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="unscoped stress test: whole corpus, no cik/fy filter",
    )
    args = parser.parse_args()
    sys.exit(
        main(
            args.golden_qa,
            args.out,
            args.limit,
            args.seed,
            filtered=not args.no_filter,
        )
    )
