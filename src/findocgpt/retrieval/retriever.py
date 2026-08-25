"""
src/findocgpt/retrieval/retriever.py

Top-level: dense + sparse -> RRF fuse -> top-N candidates -> parent
expansion -> rerank -> top-K Evidence Set.

Requires PostgresStore.get_chunks_by_ids(chunk_ids) -> dict[str, ChunkRecord]
w/ .parent_chunk_id, .content. Does not exist yet -- add it (patch below).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from findocgpt.ingestion.embedder import Embedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import RerankCandidate, Reranker, RerankedHit
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

_DEFAULT_CONFIG_PATH = Path("configs/retrieval.yaml")


@dataclass(frozen=True)
class RetrievalConfig:
    rrf_k: int = 60
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_candidate_n: int = 20
    final_top_k: int = 5


def load_retrieval_config(path: Path = _DEFAULT_CONFIG_PATH) -> RetrievalConfig:
    if not path.exists():
        return RetrievalConfig()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return RetrievalConfig(
        rrf_k=raw.get("rrf_k", 60),
        dense_top_k=raw.get("dense_top_k", 20),
        sparse_top_k=raw.get("sparse_top_k", 20),
        fusion_candidate_n=raw.get("fusion_candidate_n", 20),
        final_top_k=raw.get("final_top_k", 5),
    )


def retrieve(
    query: str,
    embedder: Embedder,
    pg: PostgresStore,
    pc: PineconeStore,
    bm25: BM25Store,
    reranker: Reranker,
    config: Optional[RetrievalConfig] = None,
    filters: Optional[dict] = None,
) -> list[RerankedHit]:
    config = config or RetrievalConfig()

    dense_hits = dense_search(query, embedder, pc, top_k=config.dense_top_k, filters=filters)
    sparse_hits = sparse_search(query, bm25, top_k=config.sparse_top_k)
    fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)
    candidates = fused[: config.fusion_candidate_n]

    if not candidates:
        return []

    child_records = pg.get_chunks_by_ids([c.chunk_id for c in candidates])
    parent_ids = {
        child_records[c.chunk_id].parent_chunk_id
        for c in candidates
        if c.chunk_id in child_records and child_records[c.chunk_id].parent_chunk_id
    }
    parent_records = pg.get_chunks_by_ids(list(parent_ids)) if parent_ids else {}

    rerank_candidates: list[RerankCandidate] = []
    for c in candidates:
        child = child_records.get(c.chunk_id)
        if child is None:
            continue  # vanished between index write and query -- skip not crash
        parent = parent_records.get(child.parent_chunk_id)
        parent_text = parent.content if parent is not None else child.content
        rerank_candidates.append(RerankCandidate(c.chunk_id, c.filing_id, parent_text))

    return reranker.rerank(query, rerank_candidates, top_k=config.final_top_k)