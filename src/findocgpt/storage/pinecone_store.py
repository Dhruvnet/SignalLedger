"""
src/findocgpt/storage/pinecone_store.py

Pinecone is derived, rebuildable storage (DESIGN_v5.md §3) — same chunk_ids
as Postgres/BM25. Actual embedding happens in ingestion_pipeline (Batch 6);
this module only writes/reads/deletes vectors it's handed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from pinecone import Pinecone
from pinecone.errors.exceptions import NotFoundError

from findocgpt.storage.chunk_record import ChunkRecord


class PineconeStoreError(Exception):
    pass


@dataclass(frozen=True)
class PineconeConfig:
    api_key: str
    index_name: str
    dimension: int = 384  # bge-small-en-v1.5, per configs/embedding.yaml

    @classmethod
    def from_env(cls) -> "PineconeConfig":
        api_key = os.environ.get("PINECONE_API_KEY")
        index_name = os.environ.get("PINECONE_INDEX_NAME", "findocgpt")
        if not api_key:
            raise PineconeStoreError("PINECONE_API_KEY not set in .env.")
        return cls(api_key=api_key, index_name=index_name)


class PineconeStore:
    def __init__(self, config: Optional[PineconeConfig] = None):
        self.config = config or PineconeConfig.from_env()
        self._client = Pinecone(api_key=self.config.api_key)
        self._index = self._client.Index(self.config.index_name)

    def write_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        """chunks and embeddings must be the same length and order — the
        caller (ingestion_pipeline, Batch 6) owns producing embeddings."""
        if len(chunks) != len(embeddings):
            raise PineconeStoreError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch."
            )
        if not chunks:
            return

        vectors = [
            {
                "id": c.chunk_id,
                "values": emb,
                "metadata": {
                    "filing_id": c.filing_id,
                    "chunk_type": c.chunk_type,
                    "item_key": c.item_key or "",
                    "section_title": c.section_title or "",
                    **{k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float, bool))},
                },
            }
            for c, emb in zip(chunks, embeddings)
        ]

        batch_size = 100  # keep upsert batches reasonable regardless of filing size
        for i in range(0, len(vectors), batch_size):
            self._index.upsert(vectors=vectors[i : i + batch_size])

    def get_chunk_ids_for_filing(self, filing_id: int, top_k: int = 10_000) -> set[str]:
        """Pinecone has no single-call 'list all ids matching this metadata
        filter' primitive, so this uses a filtered query with a zero vector
        as a pragmatic workaround. Fine at per-filing chunk-count scale
        (dozens-hundreds) — not meant for listing the whole index."""
        zero_vector = [0.0] * self.config.dimension
        result = self._index.query(
            vector=zero_vector,
            filter={"filing_id": {"$eq": filing_id}},
            top_k=top_k,
            include_metadata=False,
            include_values=False,
        )
        return {match["id"] for match in result.get("matches", [])}

    def delete_filing(self, filing_id: int) -> None:
        """Clear all Pinecone vectors for a filing before re-writing.

        A missing namespace means there are no vectors to delete, so treat
        Pinecone's 404 response as an already-clean state.
        """
        try:
            self._index.delete(
                filter={"filing_id": {"$eq": filing_id}}
            )
        except NotFoundError:
            pass
        
    def query(self, vector: list[float], top_k: int = 20, filter: dict | None = None) -> list[dict]:
        """Real Pinecone client call. self._index = pinecone Index handle."""
        result = self._index.query(vector=vector, top_k=top_k, filter=filter, include_metadata=True)
        return [
            {
                "chunk_id": match.id,
                "score": match.score,
                "filing_id": match.metadata["filing_id"],
            }
            for match in result.matches
        ]