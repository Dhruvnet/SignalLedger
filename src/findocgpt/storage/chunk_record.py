"""
src/findocgpt/storage/chunk_record.py

Shared chunk representation written to all three stores with an identical
chunk_id. That identical ID is what lets RRF fusion (Batch 7) treat a dense
hit and a sparse hit as the same underlying chunk, and what lets
reconciliation.py detect a partial write across stores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    filing_id: int
    chunk_type: str          # "parent" | "child"
    content: str
    item_key: Optional[str] = None
    section_title: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    token_count: Optional[int] = None
    metadata: dict = field(default_factory=dict)