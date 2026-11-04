"""
src/findocgpt/storage/bm25_store.py

Sparse/lexical store -- same chunk_ids as Postgres/Pinecone. rank-bm25's
BM25Okapi has no notion of "a store": it's a scored index built from an
in-memory corpus. This module owns persistence and satisfies the write
path + reconciliation's read path + retrieval's corpus-read path.

Persisted as a single JSON file mapping chunk_id -> {filing_id, tokens}.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from findocgpt.storage.chunk_record import ChunkRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STEM_SUFFIXES = ("ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "s")


def _stem(w: str) -> str:
    """Crude suffix stripper. employee/employees/employed/employ -> 'employ'.
    Numbers and short words untouched. Index and query MUST both use this."""
    if len(w) < 5 or not w.isalpha():
        return w
    for suf in _STEM_SUFFIXES:
        if suf == "s" and w.endswith("ss"):
            continue
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    return w.rstrip("e") if len(w) > 4 else w


def _tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower())]


class BM25StoreError(Exception):
    pass


@dataclass(frozen=True)
class BM25ChunkRow:
    chunk_id: str
    filing_id: int
    tokens: list[str]


class BM25Store:
    def __init__(self, index_path: Optional[str] = None):
        self.index_path = Path(
            index_path or os.environ.get("BM25_INDEX_PATH", "data/processed/bm25_index.json")
        )
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if self.index_path.exists():
            with open(self.index_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f)

    def write_chunks(self, chunks: list[ChunkRecord]) -> None:
        for c in chunks:
            self._data[c.chunk_id] = {"filing_id": c.filing_id, "tokens": _tokenize(c.content)}
        self._save()

    def get_chunk_ids_for_filing(self, filing_id: int) -> set[str]:
        return {cid for cid, entry in self._data.items() if entry["filing_id"] == filing_id}

    def delete_filing(self, filing_id: int) -> None:
        self._data = {cid: e for cid, e in self._data.items() if e["filing_id"] != filing_id}
        self._save()

    def all_chunk_ids(self) -> set[str]:
        return set(self._data.keys())

    def get_all_chunks(self) -> list[BM25ChunkRow]:
        """Every persisted tokenized chunk across all filings -- retrieval's
        sparse.py needs this to build/rebuild the in-memory BM25Okapi index."""
        return [
            BM25ChunkRow(chunk_id=cid, filing_id=entry["filing_id"], tokens=entry["tokens"])
            for cid, entry in self._data.items()
        ]
