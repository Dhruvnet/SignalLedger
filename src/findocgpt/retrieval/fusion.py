"""
src/findocgpt/retrieval/fusion.py

RRF fusion (DESIGN.md §6.1). k pulled from config, never hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass

from findocgpt.retrieval.dense import RetrievalHit


@dataclass(frozen=True)
class FusedHit:
    chunk_id: str
    filing_id: int
    rrf_score: float
    sources: tuple[str, ...]


def rrf_fuse(
    dense_hits: list[RetrievalHit],
    sparse_hits: list[RetrievalHit],
    k: int,
    w_dense: float = 1.0,
    w_sparse: float = 1.0,
) -> list[FusedHit]:
    """score(chunk) = sum over retrievers where chunk appears of
    1/(k + rank). Chunk absent from a retriever contributes 0 for that
    term. Dedup is implicit -- keyed by chunk_id, scores summed not
    duplicated."""
    scores: dict[str, float] = {}
    filing_of: dict[str, int] = {}
    sources_of: dict[str, set[str]] = {}

    for hits, w in ((dense_hits, w_dense), (sparse_hits, w_sparse)):
            for rank, hit in enumerate(hits, start=1):
                scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + w / (k + rank)
                filing_of[hit.chunk_id] = hit.filing_id
                sources_of.setdefault(hit.chunk_id, set()).add(hit.source)

    fused = [
        FusedHit(cid, filing_of[cid], score, tuple(sorted(sources_of[cid])))
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda h: h.rrf_score, reverse=True)
    return fused
