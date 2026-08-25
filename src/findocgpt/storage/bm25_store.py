"""
src/findocgpt/storage/bm25_store.py

Sparse/lexical store — same chunk_ids as Postgres/Pinecone. rank-bm25's
BM25Okapi has no notion of "a store": it's a scored index built from an
in-memory corpus. This module owns persistence (what's actually "written")
and satisfies the write path + reconciliation's read path for Batch 5.
Rebuilding an actual BM25Okapi index from this data is Batch 7's concern
(retrieval/sparse.py), not this one's.

Persisted as a single JSON file mapping chunk_id -> {filing_id, tokens}.
"""

from __future__ import annotations
from dataclasses import dataclass

import json
import os
import re
from pathlib import Path
from typing import Optional

from findocgpt.storage.chunk_record import ChunkRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Deliberately dumb, deterministic tokenizer — BM25's scoring is the
    lever for retrieval quality, not tokenization sophistication. Revisit
    only if Batch 7's eval numbers actually point here."""
    return _TOKEN_RE.findall(text.lower())


class BM25StoreError(Exception):
    pass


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
    
    
    from dataclasses import dataclass


@dataclass(frozen=True)
class BM25ChunkRow:
    chunk_id: str
    filing_id: int
    tokens: list[str]

def get_all_chunks(self) -> list["BM25ChunkRow"]:
    """Return every persisted tokenized chunk, across all filings."""
    return [
        BM25ChunkRow(chunk_id=r["chunk_id"], filing_id=r["filing_id"], tokens=r["tokens"])
        for r in self._rows  # or whatever your internal store is
    ]