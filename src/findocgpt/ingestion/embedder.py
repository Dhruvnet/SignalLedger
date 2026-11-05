"""
src/findocgpt/ingestion/embedder.py

Embedding interface for ingestion (documents) and retrieval (queries,
Batch 7). bge-small-en-v1.5 is an asymmetric-search model family: documents
are embedded as-is, but queries need a fixed instruction prefix prepended or
retrieval quality drops noticeably — this is "the query-prefix trick" DESIGN.md
§5 step 8 refers to. Getting this right matters enough to centralize it here
rather than let callers each remember to add it.

SentenceTransformerEmbedder needs to download BAAI/bge-small-en-v1.5 from
huggingface.co on first use — no network route to that host in this dev
sandbox (only pypi/npm/github allowlisted), so it's untested live here.
FakeEmbedder exists for offline pipeline testing; swap in the real one
wherever huggingface.co is reachable.
"""

from __future__ import annotations

from typing import Protocol
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
# Per BAAI/bge-small-en-v1.5's model card: documents get no prefix, queries
# get this exact instruction prepended. Pinned here, not in configs/embedding.yaml,
# because it's a property of the model family, not a tunable — changing it
# without changing the model would silently degrade retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

EMBEDDING_DIM = 384  # bge-small-en-v1.5, matches PineconeConfig.dimension default


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class EmbedderError(Exception):
    pass

    _CACHE = Path("data/cache/embeddings.sqlite3")

    def _key(self, text: str) -> str:
        return hashlib.sha256((self.model_name + "\x00" + text).encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._CACHE.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._CACHE)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
            keys = [self._key(t) for t in texts]
            found: dict[str, bytes] = {}
            uniq = list(dict.fromkeys(keys))
            for i in range(0, len(uniq), 500):
                part = uniq[i : i + 500]
                q = ",".join("?" * len(part))
                found.update(conn.execute(f"SELECT k, v FROM emb WHERE k IN ({q})", part))
            todo = [(k, t) for k, t in dict.fromkeys(zip(keys, texts)) if k not in found]
            if todo:
                self._ensure_loaded()
                vecs = self._model.encode([t for _, t in todo], convert_to_numpy=True).astype(np.float32)
                rows = [(k, v.tobytes()) for (k, _), v in zip(todo, vecs)]
                conn.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
                conn.commit()
                found.update(rows)
            return [np.frombuffer(found[k], dtype=np.float32).tolist() for k in keys]
        finally:
            conn.close()
            
            
class SentenceTransformerEmbedder:
    """Real embedder — lazy-loads the model on first call so importing this
    module never requires network access, only calling it does."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbedderError(
                    "sentence-transformers not installed. "
                    "pip install sentence-transformers"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbedderError(
                    f"Failed to load '{self.model_name}' — needs network access to "
                    f"huggingface.co on first run to download weights. Original error: {exc}"
                ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._ensure_loaded()
        if not texts:
            return []
        return self._model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        self._ensure_loaded()
        prefixed = BGE_QUERY_PREFIX + text
        return self._model.encode([prefixed], convert_to_numpy=True)[0].tolist()


class FakeEmbedder:
    """Deterministic, network-free stand-in for tests and offline pipeline
    validation. NOT semantically meaningful — vectors are a fixed-length hash
    of the text, so identical text -> identical vector, different text ->
    (almost certainly) different vector, which is all reconciliation-style
    pipeline tests actually need. Never use this for real retrieval quality
    work; only for exercising write paths."""

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        import hashlib

        h = hashlib.sha256(text.encode("utf-8")).digest()
        # repeat/truncate the digest to fill `dim` floats in [0, 1)
        raw = (h * ((self.dim // len(h)) + 1))[: self.dim]
        return [b / 255.0 for b in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(BGE_QUERY_PREFIX + text)