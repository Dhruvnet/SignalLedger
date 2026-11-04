# """
# src/findocgpt/retrieval/rerank.py

# Cross-encoder rerank (DESIGN.md §6.3), runs only on pre-fusion top-N.
# Model pinned: BAAI/bge-reranker-base.

# CrossEncoderReranker untested live -- no huggingface.co in this sandbox
# (same constraint as Batch 6 embedder). FakeReranker is what tests exercise.
# """

# from __future__ import annotations

# import hashlib
# from dataclasses import dataclass
# from typing import Protocol


# @dataclass(frozen=True)
# class RerankCandidate:
#     chunk_id: str
#     filing_id: int
#     parent_text: str


# @dataclass(frozen=True)
# class RerankedHit:
#     chunk_id: str
#     filing_id: int
#     parent_text: str
#     rerank_score: float


# class Reranker(Protocol):
#     def rerank(self, query: str, candidates: list[RerankCandidate], top_k: int) -> list[RerankedHit]: ...


# class CrossEncoderReranker:
#     MODEL_NAME = "BAAI/bge-reranker-base"

#     def __init__(self):
#         self._model = None

#     def _ensure_loaded(self):
#         if self._model is None:
#             from sentence_transformers import CrossEncoder
#             self._model = CrossEncoder(self.MODEL_NAME, max_length=512)

#     def rerank(self, query: str, candidates: list[RerankCandidate], top_k: int) -> list[RerankedHit]:
#         if not candidates:
#             return []
#         self._ensure_loaded()
#         pairs = [(query, c.parent_text) for c in candidates]
#         scores = self._model.predict(pairs)
#         scored = [
#             RerankedHit(c.chunk_id, c.filing_id, c.parent_text, float(s))
#             for c, s in zip(candidates, scores)
#         ]
#         scored.sort(key=lambda h: h.rerank_score, reverse=True)
#         return scored[:top_k]


# class FakeReranker:
#     """Token-overlap score, hash tiebreak. Not semantic -- deterministic
#     for offline tests, same role as FakeEmbedder."""

#     def rerank(self, query: str, candidates: list[RerankCandidate], top_k: int) -> list[RerankedHit]:
#         query_tokens = set(query.lower().split())
#         scored = []
#         for c in candidates:
#             overlap = len(query_tokens & set(c.parent_text.lower().split()))
#             tiebreak = int(hashlib.sha256(c.chunk_id.encode()).hexdigest(), 16) % 1000 / 1_000_000
#             scored.append(RerankedHit(c.chunk_id, c.filing_id, c.parent_text, overlap + tiebreak))
#         scored.sort(key=lambda h: h.rerank_score, reverse=True)
#         return scored[:top_k]


"""
src/findocgpt/retrieval/rerank.py

Cross-encoder rerank (DESIGN.md §6.3), runs only on pre-fusion top-N.
Model pinned: BAAI/bge-reranker-base.

Scores CHILD text when available (max_length=512 would truncate a
1200-2000 token parent and only score its first ~512 tokens), returns
PARENT text for downstream synthesis.

CrossEncoderReranker untested live -- no huggingface.co in this sandbox
(same constraint as Batch 6 embedder). FakeReranker is what tests exercise.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol
import os
import threading

@dataclass(frozen=True)
class RerankCandidate:
    chunk_id: str
    filing_id: int
    parent_text: str
    parent_chunk_id: str | None = None
    child_text: str | None = None


@dataclass(frozen=True)
class RerankedHit:
    chunk_id: str
    filing_id: int
    parent_text: str
    rerank_score: float
    parent_chunk_id: str | None = None
    child_text: str | None = None


def _score_text(c: RerankCandidate) -> str:
    return c.child_text or c.parent_text


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[RerankCandidate], top_k: int
    ) -> list[RerankedHit]: ...


class CrossEncoderReranker:
    MODEL_NAME = os.getenv(
        "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    def __init__(self, model_name: str | None = None,
                 max_length: int = 512, batch_size: int = 16):
        self.model_name = model_name or self.MODEL_NAME
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()  # serialize CPU inference

    def _ensure_loaded(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:  # double-checked
                    import torch
                    from sentence_transformers import CrossEncoder

                    torch.set_num_threads(os.cpu_count() or 4)
                    self._model = CrossEncoder(
                        self.model_name, max_length=self.max_length
                    )

    def warmup(self):
        self._ensure_loaded()
        self._model.predict([("warmup query", "warmup passage")])

    def rerank(
        self, query: str, candidates: list[RerankCandidate], top_k: int
    ) -> list[RerankedHit]:
        if not candidates:
            return []
        self._ensure_loaded()
        def _windows(text: str, size: int = 220, stride: int = 110) -> list[str]:
            w = text.split()
            if len(w) <= size:
                return [text]
            starts = list(range(0, len(w) - size, stride)) + [len(w) - size]
            return [" ".join(w[i:i + size]) for i in starts]

        pairs, owner = [], []
        for ci, c in enumerate(candidates):
            for win in _windows(_score_text(c)):
                pairs.append((query, win))
                owner.append(ci)
        with self._predict_lock:
            raw = self._model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        scores = [float("-inf")] * len(candidates)
        for ci, s in zip(owner, raw):
            scores[ci] = max(scores[ci], float(s))
        scored = [
            RerankedHit(
                c.chunk_id, c.filing_id, c.parent_text, float(s),
                c.parent_chunk_id, c.child_text,
            )
            for c, s in zip(candidates, scores)
        ]
        scored.sort(key=lambda h: h.rerank_score, reverse=True)
        return scored[:top_k]

class FakeReranker:
    """Token-overlap score, hash tiebreak. Not semantic -- deterministic
    for offline tests, same role as FakeEmbedder."""

    def rerank(
        self, query: str, candidates: list[RerankCandidate], top_k: int
    ) -> list[RerankedHit]:
        query_tokens = set(query.lower().split())
        scored = []
        for c in candidates:
            overlap = len(query_tokens & set(_score_text(c).lower().split()))
            tiebreak = (
                int(hashlib.sha256(c.chunk_id.encode()).hexdigest(), 16)
                % 1000
                / 1_000_000
            )
            scored.append(
                RerankedHit(
                    c.chunk_id,
                    c.filing_id,
                    c.parent_text,
                    overlap + tiebreak,
                    c.parent_chunk_id,
                    c.child_text,
                )
            )
        scored.sort(key=lambda h: h.rerank_score, reverse=True)
        return scored[:top_k]
