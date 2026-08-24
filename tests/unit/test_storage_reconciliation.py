"""
Batch 5 definition of done: write a dummy filing's chunks to all 3 stores,
confirm reconciliation reports clean.

No live Postgres/Pinecone in this environment (sandboxed network, no docker),
so this exercises reconciliation.py's actual logic against fakes that
implement the same read/write surface reconcile_filing() calls:
  pg:   get_chunk_ids_for_filing, update_filing_status, log_reconciliation, list_filings
  pc:   get_chunk_ids_for_filing
  bm25: get_chunk_ids_for_filing
reconciliation.py imports the concrete store classes at module level (for
type hints), so psycopg2/pinecone must be installed even though these fakes
never open a real connection.
"""

from __future__ import annotations

import sys

import pytest

from findocgpt.storage.chunk_record import ChunkRecord
from findocgpt.storage.reconciliation import reconcile_filing, reconcile_all


class FakePostgresStore:
    """Anchor store — mirrors PostgresStore's chunk/filing bookkeeping."""

    def __init__(self):
        self.chunks_by_filing: dict[int, set[str]] = {}
        self.chunk_records: dict[int, list[ChunkRecord]] = {}
        self.filings: dict[int, dict] = {}
        self.reconciliation_log: list[dict] = []

    def register_filing(self, filing_id: int, status: str = "complete"):
        self.filings[filing_id] = {"id": filing_id, "status": status}

    def write_chunks(self, chunks: list[ChunkRecord]):
        for c in chunks:
            self.chunks_by_filing.setdefault(c.filing_id, set()).add(c.chunk_id)
            self.chunk_records.setdefault(c.filing_id, []).append(c)

    def get_chunk_ids_for_filing(self, filing_id: int, chunk_type=None) -> set[str]:
        if chunk_type is None:
            return set(self.chunks_by_filing.get(filing_id, set()))
        return {
            c.chunk_id for c in self.chunk_records.get(filing_id, [])
            if c.chunk_type == chunk_type
        }

    def update_filing_status(self, filing_id: int, status: str, chunk_count=None):
        self.filings[filing_id]["status"] = status
        if chunk_count is not None:
            self.filings[filing_id]["chunk_count"] = chunk_count

    def log_reconciliation(self, filing_id, status, postgres_count, pinecone_count, bm25_count, details):
        self.reconciliation_log.append({
            "filing_id": filing_id, "status": status,
            "postgres_count": postgres_count, "pinecone_count": pinecone_count,
            "bm25_count": bm25_count, "details": details,
        })

    def list_filings(self, status=None):
        rows = list(self.filings.values())
        return [r for r in rows if status is None or r["status"] == status]


class FakePineconeStore:
    def __init__(self):
        self.chunks_by_filing: dict[int, set[str]] = {}

    def write_chunks(self, chunks: list[ChunkRecord], embeddings=None):
        for c in chunks:
            self.chunks_by_filing.setdefault(c.filing_id, set()).add(c.chunk_id)

    def get_chunk_ids_for_filing(self, filing_id: int) -> set[str]:
        return set(self.chunks_by_filing.get(filing_id, set()))

    def delete_filing(self, filing_id: int):
        self.chunks_by_filing.pop(filing_id, None)


class FakeBM25Store:
    def __init__(self):
        self.chunks_by_filing: dict[int, set[str]] = {}

    def write_chunks(self, chunks: list[ChunkRecord]):
        for c in chunks:
            self.chunks_by_filing.setdefault(c.filing_id, set()).add(c.chunk_id)

    def get_chunk_ids_for_filing(self, filing_id: int) -> set[str]:
        return set(self.chunks_by_filing.get(filing_id, set()))

    def delete_filing(self, filing_id: int):
        self.chunks_by_filing.pop(filing_id, None)


def _dummy_chunks(filing_id: int) -> list[ChunkRecord]:
    parent = ChunkRecord(
        chunk_id=f"{filing_id}:parent:0001", filing_id=filing_id, chunk_type="parent",
        content="Item 1A. Risk Factors. " * 50, item_key="1A", section_title="Risk Factors",
        token_count=1400, metadata={"company": "DUMMYCO", "fiscal_year": 2023},
    )
    child_a = ChunkRecord(
        chunk_id=f"{filing_id}:child:0001", filing_id=filing_id, chunk_type="child",
        content="Our business is subject to risks related to supply chain disruption.",
        item_key="1A", section_title="Risk Factors", parent_chunk_id=parent.chunk_id,
        token_count=400, metadata={"company": "DUMMYCO", "fiscal_year": 2023},
    )
    child_b = ChunkRecord(
        chunk_id=f"{filing_id}:child:0002", filing_id=filing_id, chunk_type="child",
        content="We face cybersecurity risks that could materially affect operations.",
        item_key="1A", section_title="Risk Factors", parent_chunk_id=parent.chunk_id,
        token_count=380, metadata={"company": "DUMMYCO", "fiscal_year": 2023},
    )
    # parent listed first: schema.sql's parent_chunk_id FK requires the
    # parent row to exist before a child can reference it.
    return [parent, child_a, child_b]


@pytest.fixture
def stores():
    return FakePostgresStore(), FakePineconeStore(), FakeBM25Store()


def _children(chunks: list[ChunkRecord]) -> list[ChunkRecord]:
    return [c for c in chunks if c.chunk_type == "child"]


def test_clean_write_reconciles_clean(stores):
    """Pinecone/BM25 only ever receive child chunks (DESIGN.md §5) — parent
    chunks are Postgres-only. A clean reconciliation must NOT flag the
    parent as 'missing_in_pinecone'."""
    pg, pc, bm25 = stores
    filing_id = 1
    pg.register_filing(filing_id, status="complete")
    chunks = _dummy_chunks(filing_id)  # 1 parent + 2 children
    children = _children(chunks)

    pg.write_chunks(chunks)  # parent + children, source of truth
    pc.write_chunks(children, embeddings=[[0.0] * 384 for _ in children])
    bm25.write_chunks(children)

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "clean"
    # count basis is child-only (2), matching what's actually indexed
    assert result.postgres_count == result.pinecone_count == result.bm25_count == 2
    assert not result.missing_in_pinecone
    assert not result.missing_in_bm25
    assert not result.extra_in_pinecone
    assert not result.extra_in_bm25
    # status must NOT be downgraded on a clean result
    assert pg.filings[filing_id]["status"] == "complete"
    assert len(pg.reconciliation_log) == 1
    assert pg.reconciliation_log[0]["status"] == "clean"


def test_partial_pinecone_write_flagged(stores):
    """Simulates the exact failure mode DESIGN.md §3 calls out: Postgres
    succeeds, Pinecone write drops one child chunk (e.g. timeout mid-batch)."""
    pg, pc, bm25 = stores
    filing_id = 2
    pg.register_filing(filing_id, status="complete")
    chunks = _dummy_chunks(filing_id)
    children = _children(chunks)

    pg.write_chunks(chunks)
    pc.write_chunks(children[:1], embeddings=[[0.0] * 384 for _ in children[:1]])  # drops child_b
    bm25.write_chunks(children)

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "partial"
    assert result.missing_in_pinecone == {children[1].chunk_id}
    assert not result.missing_in_bm25
    assert pg.filings[filing_id]["status"] == "partial"  # downgraded
    assert pg.reconciliation_log[-1]["status"] == "partial"


def test_extra_chunk_in_bm25_flagged_as_partial(stores):
    """Stale chunk left behind in one store after e.g. a re-chunk — extras
    must be caught too, not just missing entries."""
    pg, pc, bm25 = stores
    filing_id = 3
    pg.register_filing(filing_id, status="complete")
    chunks = _dummy_chunks(filing_id)
    children = _children(chunks)

    pg.write_chunks(chunks)
    pc.write_chunks(children, embeddings=[[0.0] * 384 for _ in children])
    bm25.write_chunks(children)
    bm25.chunks_by_filing[filing_id].add("3:child:9999-stale")

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "partial"
    assert result.extra_in_bm25 == {"3:child:9999-stale"}


def test_parent_chunk_never_flagged_missing(stores):
    """Regression for the Batch 5/6 mismatch: writing ONLY children to
    Pinecone/BM25 while Postgres holds parent+child must still reconcile
    clean — the parent's absence from the other two stores is correct, not
    a partial-write symptom."""
    pg, pc, bm25 = stores
    filing_id = 4
    pg.register_filing(filing_id, status="complete")
    chunks = _dummy_chunks(filing_id)
    parent_id = next(c.chunk_id for c in chunks if c.chunk_type == "parent")
    children = _children(chunks)

    pg.write_chunks(chunks)
    pc.write_chunks(children, embeddings=[[0.0] * 384 for _ in children])
    bm25.write_chunks(children)

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "clean"
    assert parent_id not in result.missing_in_pinecone
    assert parent_id not in result.missing_in_bm25


def test_reconcile_all_only_checks_complete_filings(stores):
    pg, pc, bm25 = stores
    pg.register_filing(10, status="complete")
    pg.register_filing(11, status="pending")  # not ingested yet, must be skipped

    chunks_10 = _dummy_chunks(10)
    children_10 = _children(chunks_10)
    pg.write_chunks(chunks_10)
    pc.write_chunks(children_10, embeddings=[[0.0] * 384 for _ in children_10])
    bm25.write_chunks(children_10)

    results = reconcile_all(pg, pc, bm25)

    assert len(results) == 1
    assert results[0].filing_id == 10
    assert results[0].status == "clean"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
