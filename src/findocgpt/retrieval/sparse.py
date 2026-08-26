"""
src/findocgpt/retrieval/sparse.py

Sparse (BM25) leg. BM25Store only persists tokenized text (Batch 5
docstring) -- actual rank_bm25.BM25Okapi index built here, in memory.

Requires BM25Store.get_all_chunks() -> list[row] w/ .chunk_id, .filing_id,
.tokens (list[str]). Does not exist yet -- add it (patch below).

Index cached, rebuilt only when store's row count changes. Fine at
portfolio scale; flag before real corpus growth.
"""

from __future__ import annotations

from typing import Optional

from rank_bm25 import BM25Okapi

from findocgpt.retrieval.dense import RetrievalHit
from findocgpt.storage.bm25_store import BM25Store


import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Must match BM25Store's tokenizer exactly (storage/bm25_store.py) --
    was text.lower().split(), diverged from indexer's regex tokenizer,
    silently broke matching on any punctuation-adjacent term. Fixed to
    reuse the same regex."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, bm25: BM25Okapi, chunk_ids: list[str], filing_ids: list[int]):
        self._bm25 = bm25
        self._chunk_ids = chunk_ids
        self._filing_ids = filing_ids

    def search(self, query: str, top_k: int) -> list[RetrievalHit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            RetrievalHit(self._chunk_ids[i], self._filing_ids[i], float(scores[i]), "sparse")
            for i in ranked
            if scores[i] > 0
        ]


_cached_index: Optional[BM25Index] = None
_cached_row_count: int = -1


def build_bm25_index(bm25: BM25Store, force_rebuild: bool = False) -> BM25Index:
    global _cached_index, _cached_row_count
    rows = bm25.get_all_chunks()
    if not force_rebuild and _cached_index is not None and _cached_row_count == len(rows):
        return _cached_index

    corpus = [row.tokens for row in rows]
    chunk_ids = [row.chunk_id for row in rows]
    filing_ids = [row.filing_id for row in rows]

    if not corpus:
        _cached_index = BM25Index(None, [], [])
    else:
        _cached_index = BM25Index(BM25Okapi(corpus), chunk_ids, filing_ids)
    _cached_row_count = len(rows)
    return _cached_index


def sparse_search(query: str, bm25: BM25Store, top_k: int = 20) -> list[RetrievalHit]:
    return build_bm25_index(bm25).search(query, top_k)