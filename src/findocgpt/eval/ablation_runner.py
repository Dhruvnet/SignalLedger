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

import dataclasses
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


def run_naive_baseline_ablation(
    questions: list[GoldenQuestion],
    embedder: Embedder,
    pc: PineconeStore,
    config: RetrievalConfig,
) -> AblationResult:
    return _evaluate(
        name="naive_baseline",
        questions=questions,
        retrieve_ids=lambda q: [
            hit.chunk_id
            for hit in dense_search(q.query, embedder, pc, top_k=config.final_top_k)
        ],
        k=config.final_top_k,
    )


def run_dense_ablation(
    questions: list[GoldenQuestion],
    embedder: Embedder,
    pc: PineconeStore,
    config: RetrievalConfig,
    name: str = "dense",
) -> AblationResult:
    return _evaluate(
        name=name,
        questions=questions,
        retrieve_ids=lambda q: [
            hit.chunk_id
            for hit in dense_search(q.query, embedder, pc, top_k=config.final_top_k)
        ],
        k=config.final_top_k,
    )


def run_sparse_ablation(
    questions: list[GoldenQuestion],
    bm25: BM25Store,
    config: RetrievalConfig,
    name: str = "sparse",
) -> AblationResult:
    return _evaluate(
        name=name,
        questions=questions,
        retrieve_ids=lambda q: [
            hit.chunk_id
            for hit in sparse_search(q.query, bm25, top_k=config.final_top_k)
        ],
        k=config.final_top_k,
    )


def _fused_hits(question, embedder, pc, bm25, config):
    dense_hits = dense_search(
        question.query, embedder, pc, top_k=config.dense_top_k
    )
    sparse_hits = sparse_search(question.query, bm25, top_k=config.sparse_top_k)
    return rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)


def run_hybrid_rrf_ablation(
    questions: list[GoldenQuestion],
    embedder: Embedder,
    pc: PineconeStore,
    bm25: BM25Store,
    config: RetrievalConfig,
    name: str = "hybrid_rrf",
) -> AblationResult:
    def retrieve_ids(question: GoldenQuestion) -> list[str]:
        fused = _fused_hits(question, embedder, pc, bm25, config)
        return [hit.chunk_id for hit in fused[: config.final_top_k]]

    return _evaluate(name, questions, retrieve_ids, config.final_top_k)


def run_full_ablation(
    questions: list[GoldenQuestion],
    embedder: Embedder,
    pc: PineconeStore,
    bm25: BM25Store,
    pg: PostgresStore,
    reranker: Reranker,
    config: RetrievalConfig,
    name: str = "full_pipeline",
) -> AblationResult:
    def retrieve_ids(question: GoldenQuestion) -> list[str]:
        fused = _fused_hits(question, embedder, pc, bm25, config)[
            : config.fusion_candidate_n
        ]
        child_records = pg.get_chunks_by_ids([hit.chunk_id for hit in fused])

        candidates: list[RerankCandidate] = []
        for hit in fused:
            child = child_records.get(hit.chunk_id)
            if child is None:
                continue
            candidates.append(
                RerankCandidate(
                    chunk_id=hit.chunk_id,
                    filing_id=hit.filing_id,
                    parent_text=child.content,
                )
            )

        reranked = reranker.rerank(question.query, candidates, top_k=config.final_top_k)
        return [hit.chunk_id for hit in reranked]

    return _evaluate(name, questions, retrieve_ids, config.final_top_k)


def run_production_ablation(questions, embedder, pg, pc, bm25, reranker, config):
    def retrieve_ids(q):
        qt = "numeric" if q.category.startswith("numeric") else "general"
        k = config.final_top_k_by_query_type.get(qt, config.final_top_k)
        cfg = dataclasses.replace(config, final_top_k=k)
        per_year = []
        for y in q.fiscal_years or [None]:
            f = {"cik": q.cik, "fiscal_year": y} if y else {"cik": q.cik}
            hits = retrieve(
                q.query,
                embedder,
                pg,
                pc,
                bm25,
                reranker,
                cfg,
                filters=f,
                concept=getattr(q, "concept", None),
                query_type=qt,
            )
            per_year.append([h.chunk_id for h in hits])
        # interleave years so top-k sees every year
        return [c for grp in zip_longest(*per_year) for c in grp if c]

    return _evaluate("production", questions, retrieve_ids, config.final_top_k)



# old oracel version 
# """
# Batch 11 retrieval ablation runner.

# Stages:
#   0. naive_baseline          -- single dense hit, top_k=1, no fusion/rerank.
#                                  Non-negotiable first row per DESIGN.md §9.4.
#   1. dense                   -- dense only, top_k=final_top_k
#   2. sparse                  -- BM25 only, top_k=final_top_k
#   3. hybrid_rrf               -- dense + sparse, RRF fused
#   4. metadata_filtered        -- same as hybrid_rrf, with a Pinecone filter applied
#   5. hybrid_parent_expansion -- hybrid + child-text reranking
#   6. full_pipeline            -- hybrid_rrf + parent expansion + rerank

# query_decomposition, structured_numeric, and bull_bear_moderator rows are
# intentionally NOT implemented here -- each depends on files not yet wired
# into this harness (agents/query_decomposer.py, verification/numeric_verifier.py,
# agents/bull_agent.py + bear_agent.py + moderator.py). Add them once those
# exist rather than faking a row.

# All metrics are computed per-question so bootstrap CI and paired
# significance tests can compare stages on the same questions.
# """

# from __future__ import annotations

# from dataclasses import dataclass
# from typing import Callable

# from findocgpt.eval.golden_qa import GoldenQuestion
# from findocgpt.eval.metrics import RetrievalMetricReport, retrieval_metrics
# from findocgpt.ingestion.embedder import Embedder
# from findocgpt.retrieval.dense import dense_search
# from findocgpt.retrieval.fusion import rrf_fuse
# from findocgpt.retrieval.rerank import RerankCandidate, Reranker
# from findocgpt.retrieval.retriever import RetrievalConfig
# from findocgpt.retrieval.sparse import sparse_search
# from findocgpt.storage.bm25_store import BM25Store
# from findocgpt.storage.pinecone_store import PineconeStore
# from findocgpt.storage.postgres_store import PostgresStore
# import dataclasses
# from itertools import zip_longest
# from findocgpt.retrieval.retriever import retrieve
# from findocgpt.eval.metrics import RetrievalMetricReport, retrieval_metrics_parent


# @dataclass(frozen=True)
# class QuestionEvaluation:
#     question_id: str
#     retrieved_chunk_ids: tuple[str, ...]
#     metrics: RetrievalMetricReport


# @dataclass(frozen=True)
# class AblationResult:
#     name: str
#     evaluations: list[QuestionEvaluation]

#     @property
#     def mean_precision_at_5(self) -> float:
#         return _mean([item.metrics.precision_at_5 for item in self.evaluations])

#     @property
#     def mean_recall_at_5(self) -> float:
#         return _mean([item.metrics.recall_at_5 for item in self.evaluations])

#     @property
#     def mean_mrr(self) -> float:
#         return _mean([item.metrics.mrr for item in self.evaluations])

#     @property
#     def precision_at_5_values(self) -> list[float]:
#         """Per-question Precision@5, in question order -- needed for
#         bootstrap CI and paired significance tests (must line up 1:1
#         across rows, same question at the same index)."""
#         return [item.metrics.precision_at_5 for item in self.evaluations]


# def _mean(values: list[float]) -> float:
#     return sum(values) / len(values) if values else 0.0


# def _evaluate(
#     name: str,
#     questions: list[GoldenQuestion],
#     retrieve_ids: Callable[[GoldenQuestion], list[str]],
#     k: int,
# ) -> AblationResult:
#     evaluations: list[QuestionEvaluation] = []
#     print(f"  [{name}] starting, {len(questions)} questions")

#     for question in questions:
#         if (
#             not question.gold_chunk_ids
#         ):  # unanswerable: scored by abstention, not retrieval
#             continue
#         print(f"    [{name}] q={question.question_id}", flush=True)
#         retrieved_ids = retrieve_ids(question)
#         metrics = retrieval_metrics_parent(retrieved_ids, question.gold_chunk_ids, k=k)
#         evaluations.append(
#             QuestionEvaluation(
#                 question_id=question.question_id,
#                 retrieved_chunk_ids=tuple(retrieved_ids),
#                 metrics=metrics,
#             )
#         )

#     print(f"  [{name}] done")
#     return AblationResult(name=name, evaluations=evaluations)


# def run_naive_baseline_ablation(
#     questions: list[GoldenQuestion],
#     embedder: Embedder,
#     pc: PineconeStore,
#     config: RetrievalConfig,
# ) -> AblationResult:
#     return _evaluate(
#         name="naive_baseline",
#         questions=questions,
#         retrieve_ids=lambda q: [
#             hit.chunk_id
#             for hit in dense_search(q.query, embedder, pc, top_k=config.final_top_k)
#             # for hit in dense_search(q.query, embedder, pc, top_k=1)
#         ],
#         k=config.final_top_k,
#     )


# def run_dense_ablation(
#     questions: list[GoldenQuestion],
#     embedder: Embedder,
#     pc: PineconeStore,
#     config: RetrievalConfig,
#     filters_by_question_id: dict[str, dict] | None = None,
#     name: str = "dense",
# ) -> AblationResult:
#     filters_by_question_id = filters_by_question_id or {}
#     return _evaluate(
#         name=name,
#         questions=questions,
#         retrieve_ids=lambda q: [
#             hit.chunk_id
#             for hit in dense_search(
#                 q.query,
#                 embedder,
#                 pc,
#                 top_k=config.final_top_k,
#                 filters=filters_by_question_id.get(q.question_id),  # NEW
#             )
#         ],
#         k=config.final_top_k,
#     )


# def run_sparse_ablation(
#     questions: list[GoldenQuestion],
#     bm25: BM25Store,
#     config: RetrievalConfig,
#     filters_by_question_id: dict[str, dict] | None = None,
#     name: str = "sparse",
# ) -> AblationResult:
#     filters_by_question_id = filters_by_question_id or {}  # NEW

#     def retrieve_ids(
#         question: GoldenQuestion,
#     ) -> list[str]:  # NEW: was a lambda, now a function
#         filters = filters_by_question_id.get(question.question_id)
#         filing_ids = {filters["filing_id"]["$eq"]} if filters else None
#         return [
#             hit.chunk_id
#             for hit in sparse_search(
#                 question.query, bm25, top_k=config.final_top_k, filing_ids=filing_ids
#             )
#         ]

#     return _evaluate(
#         name=name,
#         questions=questions,
#         retrieve_ids=retrieve_ids,
#         k=config.final_top_k,
#     )


# def run_hybrid_rrf_ablation(
#     questions: list[GoldenQuestion],
#     embedder: Embedder,
#     pc: PineconeStore,
#     bm25: BM25Store,
#     config: RetrievalConfig,
#     filters_by_question_id: dict[str, dict] | None = None,
#     name: str = "hybrid_rrf",
# ) -> AblationResult:
#     """
#     filters_by_question_id: optional per-question Pinecone filter, e.g.
#     {"aapl_revenue_001": {"filing_id": {"$eq": 12}}}. When provided, the
#     row is reported as 'metadata_filtered' instead of 'hybrid_rrf' --
#     DESIGN.md's ablation table treats filtering as its own row, not a
#     variant of fusion.
#     """
#     filters_by_question_id = filters_by_question_id or {}

#     def retrieve_ids(question: GoldenQuestion) -> list[str]:
#         filters = filters_by_question_id.get(question.question_id)
#         filing_ids = {filters["filing_id"]["$eq"]} if filters else None  # NEW
#         dense_hits = dense_search(
#             question.query, embedder, pc, top_k=config.dense_top_k, filters=filters
#         )
#         sparse_hits = sparse_search(
#             question.query,
#             bm25,
#             top_k=config.sparse_top_k,
#             filing_ids=filing_ids,  # CHANGED: added filing_ids
#         )
#         fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)
#         return [hit.chunk_id for hit in fused[: config.final_top_k]]

#     return _evaluate(
#         name=name,
#         questions=questions,
#         retrieve_ids=retrieve_ids,
#         k=config.final_top_k,
#     )


# def run_parent_expansion_ablation(
#     questions: list[GoldenQuestion],
#     embedder: Embedder,
#     pc: PineconeStore,
#     bm25: BM25Store,
#     pg: PostgresStore,
#     config: RetrievalConfig,
#     filters_by_question_id: dict[str, dict] | None = None,
# ) -> AblationResult:
#     filters_by_question_id = filters_by_question_id or {}

#     def retrieve_ids(question: GoldenQuestion) -> list[str]:
#         filters = filters_by_question_id.get(question.question_id)
#         filing_ids = {filters["filing_id"]["$eq"]} if filters else None  # NEW
#         dense_hits = dense_search(
#             question.query, embedder, pc, top_k=config.dense_top_k, filters=filters
#         )
#         sparse_hits = sparse_search(
#             question.query,
#             bm25,
#             top_k=config.sparse_top_k,
#             filing_ids=filing_ids,  # CHANGED
#         )
#         fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)[
#             : config.fusion_candidate_n
#         ]

#         records = pg.get_chunks_by_ids([hit.chunk_id for hit in fused])
#         parent_ids = {r.parent_chunk_id for r in records.values() if r.parent_chunk_id}
#         if parent_ids:
#             pg.get_chunks_by_ids(list(parent_ids))

#         return [hit.chunk_id for hit in fused[: config.final_top_k]]

#     return _evaluate(
#         name="hybrid_parent_expansion",
#         questions=questions,
#         retrieve_ids=retrieve_ids,
#         k=config.final_top_k,
#     )


# def run_full_ablation(
#     questions: list[GoldenQuestion],
#     embedder: Embedder,
#     pc: PineconeStore,
#     bm25: BM25Store,
#     pg: PostgresStore,
#     reranker: Reranker,
#     config: RetrievalConfig,
#     filters_by_question_id: dict[str, dict] | None = None,
#     name: str = "full_pipeline",
# ) -> AblationResult:
#     filters_by_question_id = filters_by_question_id or {}

#     def retrieve_ids(question: GoldenQuestion) -> list[str]:
#         filters = filters_by_question_id.get(question.question_id)
#         filing_ids = {filters["filing_id"]["$eq"]} if filters else None  # NEW
#         dense_hits = dense_search(
#             question.query, embedder, pc, top_k=config.dense_top_k, filters=filters
#         )
#         sparse_hits = sparse_search(
#             question.query,
#             bm25,
#             top_k=config.sparse_top_k,
#             filing_ids=filing_ids,  # CHANGED
#         )
#         fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)[
#             : config.fusion_candidate_n
#         ]

#         # child_records = pg.get_chunks_by_ids([hit.chunk_id for hit in fused])
#         # parent_ids = {
#         #     child_records[hit.chunk_id].parent_chunk_id
#         #     for hit in fused
#         #     if hit.chunk_id in child_records
#         #     and child_records[hit.chunk_id].parent_chunk_id
#         # }
#         # parent_records = pg.get_chunks_by_ids(list(parent_ids)) if parent_ids else {}

#         child_records = pg.get_chunks_by_ids([hit.chunk_id for hit in fused])

#         candidates: list[RerankCandidate] = []
#         for hit in fused:
#             child = child_records.get(hit.chunk_id)
#             if child is None:
#                 continue
#             candidates.append(
#                 RerankCandidate(
#                     chunk_id=hit.chunk_id,
#                     filing_id=hit.filing_id,
#                     parent_text=child.content,
#                 )
#             )

#         reranked = reranker.rerank(question.query, candidates, top_k=config.final_top_k)
#         return [hit.chunk_id for hit in reranked]

#     return _evaluate(
#         name=name,
#         questions=questions,
#         retrieve_ids=retrieve_ids,
#         k=config.final_top_k,
#     )


# def run_production_ablation(questions, embedder, pg, pc, bm25, reranker, config):
#     def retrieve_ids(q):
#         qt = "numeric" if q.category.startswith("numeric") else "general"
#         k = config.final_top_k_by_query_type.get(qt, config.final_top_k)
#         cfg = dataclasses.replace(config, final_top_k=k)
#         per_year = []
#         for y in q.fiscal_years or [None]:
#             f = {"cik": q.cik, "fiscal_year": y} if y else {"cik": q.cik}
#             hits = retrieve(
#                 q.query,
#                 embedder,
#                 pg,
#                 pc,
#                 bm25,
#                 reranker,
#                 cfg,
#                 filters=f,
#                 concept=getattr(q, "concept", None),
#                 query_type=qt,
#             )
#             per_year.append([h.chunk_id for h in hits])
#         # interleave years so top-k sees every year
#         return [c for grp in zip_longest(*per_year) for c in grp if c]

#     return _evaluate("production", questions, retrieve_ids, config.final_top_k)
