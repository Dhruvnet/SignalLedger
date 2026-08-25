"""
src/findocgpt/retrieval/dense.py

Dense retrieval leg (DESIGN.md §6). Embeds query w/ BGE query-side prefix
(via embedder.embed_query, same trick as ingestion) and ranks chunks via
Pinecone's vector query.

Requires PineconeStore.query(vector, top_k, filter=None) -> list[dict],
each dict shaped {"chunk_id": str, "score": float, "filing_id": int}.
Does not exist on Batch 5's PineconeStore -- add it (patch below).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from findocgpt.ingestion.embedder import Embedder
from findocgpt.storage.pinecone_store import PineconeStore


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    filing_id: int
    score: float
    source: str  # "dense" | "sparse"


def dense_search(
    query: str,
    embedder: Embedder,
    pc: PineconeStore,
    top_k: int = 20,
    filters: Optional[dict] = None,
) -> list[RetrievalHit]:
    query_vector = embedder.embed_query(query)
    raw_hits = pc.query(query_vector, top_k=top_k, filter=filters)
    return [
        RetrievalHit(chunk_id=h["chunk_id"], filing_id=h["filing_id"], score=h["score"], source="dense")
        for h in raw_hits
    ]