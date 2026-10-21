"""
Batch 11 retrieval ablation runner.

Stages:
  0. naive_baseline -- dense only, top_k=final_top_k, no fusion/rerank
  2. sparse         -- BM25 only, top_k=final_top_k
  3. hybrid_rrf     -- dense + sparse, RRF fused
  4. full_pipeline  -- hybrid_rrf + rerank
  *  production     -- real retrieve() path, per-year interleave (not in default table)

All metrics computed per-question so bootstrap CI and paired significance
tests compare stages on the same questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import Callable

from findocgpt.eval.golden_qa import GoldenQuestion
from findocgpt.eval.metrics import RetrievalMetricReport, retrieval_metrics_parent
from findocgpt.ingestion.embedder import Embedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import RerankCandidate, Reranker
from findocgpt.retrieval.retriever import RetrievalConfig, retrieve
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore


@dataclass(frozen=True)
class QuestionEvaluation:
    question_id: str
    retrieved_chunk_ids: tuple[str, ...]
    metrics: RetrievalMetricReport


@dataclass(frozen=True)
class AblationResult:
    name: str
    evaluations: list[QuestionEvaluation]

    @property
    def mean_precision_at_5(self) -> float:
        return _mean([item.metrics.precision_at_5 for item in self.evaluations])

    @property
    def mean_recall_at_5(self) -> float:
        return _mean([item.metrics.recall_at_5 for item in self.evaluations])

    @property
    def mean_mrr(self) -> float:
        return _mean([item.metrics.mrr for item in self.evaluations])

    @property
    def precision_at_5_values(self) -> list[float]:
        """Per-question Precision@5, question order -- lines up 1:1 across
        rows for bootstrap CI and paired tests."""
        return [item.metrics.precision_at_5 for item in self.evaluations]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _evaluate(
    name: str,
    questions: list[GoldenQuestion],
    retrieve_ids: Callable[[GoldenQuestion], list[str]],
    k: int,
) -> AblationResult:
    evaluations: list[QuestionEvaluation] = []
    print(f"  [{name}] starting, {len(questions)} questions")

    for question in questions:
        if not question.gold_chunk_ids:  # unanswerable: scored by abstention
            continue
        print(f"    [{name}] q={question.question_id}", flush=True)
        retrieved_ids = retrieve_ids(question)
        metrics = retrieval_metrics_parent(retrieved_ids, question.gold_chunk_ids, k=k)
        evaluations.append(
            QuestionEvaluation(
                question_id=question.question_id,
                retrieved_chunk_ids=tuple(retrieved_ids),
                metrics=metrics,
            )
        )

    print(f"  [{name}] done")
    return AblationResult(name=name, evaluations=evaluations)


def _scopes(q: GoldenQuestion, pg: PostgresStore) -> list[tuple]:
    fids = {int(c.split(":")[0]) for c in q.gold_chunk_ids}
    ciks = pg.get_cik_for_filing_ids(fids)
    fys = pg.get_fiscal_years_for_filing_ids(fids)
    pairs = sorted({(ciks[f], fys[f]) for f in fids if f in ciks and f in fys})
    if not pairs:
        raise ValueError(f"{q.question_id}: cannot derive cik/fy from gold ids")
    return pairs


def _scoped_ids(q, pg, k, fn, filtered):
    """fn(filters, filing_ids) -> list[chunk_id]. Same scoping for every row."""
    if not filtered:
        return fn(None, None)[:k]
    groups = []
    for cik, fy in _scopes(q, pg):
        ids = set(pg.get_filing_ids(cik, fy))
        groups.append(fn({"cik": cik, "fiscal_year": fy}, ids))
    out, seen = [], set()
    for grp in zip_longest(*groups):  # interleave years, like prod
        for c in grp:
            if c and c not in seen:
                seen.add(c)
                out.append(c)
    return out[:k]


def run_naive_baseline_ablation(questions, embedder, pc, pg, config, filtered=True):
    def ids_for(q):
        def fn(filters, ids):
            hits = dense_search(q.query, embedder, pc, config.final_top_k, filters)
            return [h.chunk_id for h in hits if ids is None or h.filing_id in ids]

        return _scoped_ids(q, pg, config.final_top_k, fn, filtered)

    return _evaluate("naive_baseline", questions, ids_for, config.final_top_k)


def run_sparse_ablation(questions, bm25, pg, config, filtered=True):
    def ids_for(q):
        fn = lambda filters, ids: [
            h.chunk_id for h in sparse_search(q.query, bm25, config.final_top_k, ids)
        ]
        return _scoped_ids(q, pg, config.final_top_k, fn, filtered)

    return _evaluate("sparse", questions, ids_for, config.final_top_k)


def run_hybrid_rrf_ablation(questions, embedder, pc, bm25, pg, config, filtered=True):
    def ids_for(q):
        def fn(filters, ids):
            d = dense_search(q.query, embedder, pc, config.dense_top_k, filters)
            if ids is not None:
                d = [h for h in d if h.filing_id in ids]
            s = sparse_search(q.query, bm25, config.sparse_top_k, ids)
            return [h.chunk_id for h in rrf_fuse(d, s, k=config.rrf_k)]

        return _scoped_ids(q, pg, config.final_top_k, fn, filtered)

    return _evaluate("hybrid_rrf", questions, ids_for, config.final_top_k)


def run_full_ablation(
    questions, embedder, pc, bm25, pg, reranker, config, filtered=True
):
    """Real retrieve(): fusion -> parent expand -> rerank -> parent dedupe.
    No concept/hint/section args = stage ablation, not prod-with-LLM."""

    def ids_for(q):
        def fn(filters, ids):
            hits = retrieve(
                q.query, embedder, pg, pc, bm25, reranker, config, filters=filters
            )
            return [h.chunk_id for h in hits]

        return _scoped_ids(q, pg, config.final_top_k, fn, filtered)

    return _evaluate("full_pipeline", questions, ids_for, config.final_top_k)
