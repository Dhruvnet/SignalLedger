"""
src/findocgpt/storage/reconciliation.py

Closes the "what if 2 of 3 stores write successfully" gap (DESIGN_v5.md §3).
Postgres is the anchor; Pinecone's and BM25's chunk_id sets are compared
against it, not against each other. Any mismatch -> status 'partial', logged,
never silent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.bm25_store import BM25Store


@dataclass(frozen=True)
class ReconciliationResult:
    filing_id: int
    status: str  # "clean" | "partial"
    postgres_count: int
    pinecone_count: int
    bm25_count: int
    missing_in_pinecone: set = field(default_factory=set)
    missing_in_bm25: set = field(default_factory=set)
    extra_in_pinecone: set = field(default_factory=set)
    extra_in_bm25: set = field(default_factory=set)

    def as_details_dict(self) -> dict:
        return {
            "missing_in_pinecone": sorted(self.missing_in_pinecone),
            "missing_in_bm25": sorted(self.missing_in_bm25),
            "extra_in_pinecone": sorted(self.extra_in_pinecone),
            "extra_in_bm25": sorted(self.extra_in_bm25),
        }


def reconcile_filing(
    filing_id: int,
    pg: PostgresStore,
    pc: PineconeStore,
    bm25: BM25Store,
    log_result: bool = True,
) -> ReconciliationResult:
    # Only child chunks are ever written to Pinecone/BM25 (DESIGN.md §5 —
    # parent chunks are Postgres-only context, not retrieval units), so the
    # anchor set diffed against those two stores must be child-only too.
    pg_ids = pg.get_chunk_ids_for_filing(filing_id, chunk_type="child")
    pc_ids = pc.get_chunk_ids_for_filing(filing_id)
    bm25_ids = bm25.get_chunk_ids_for_filing(filing_id)

    missing_in_pinecone = pg_ids - pc_ids
    missing_in_bm25 = pg_ids - bm25_ids
    extra_in_pinecone = pc_ids - pg_ids
    extra_in_bm25 = bm25_ids - pg_ids

    is_clean = not (missing_in_pinecone or missing_in_bm25 or extra_in_pinecone or extra_in_bm25)
    status = "clean" if is_clean else "partial"

    result = ReconciliationResult(
        filing_id=filing_id, status=status,
        postgres_count=len(pg_ids), pinecone_count=len(pc_ids), bm25_count=len(bm25_ids),
        missing_in_pinecone=missing_in_pinecone, missing_in_bm25=missing_in_bm25,
        extra_in_pinecone=extra_in_pinecone, extra_in_bm25=extra_in_bm25,
    )

    if not is_clean:
        pg.update_filing_status(filing_id, status="partial")

    if log_result:
        pg.log_reconciliation(
            filing_id=filing_id, status=status,
            postgres_count=result.postgres_count, pinecone_count=result.pinecone_count,
            bm25_count=result.bm25_count, details=result.as_details_dict(),
        )

    return result


def reconcile_all(pg: PostgresStore, pc: PineconeStore, bm25: BM25Store) -> list[ReconciliationResult]:
    """Scheduled/on-demand sweep across every 'complete'-status filing."""
    filings = pg.list_filings(status="complete")
    return [reconcile_filing(f["id"], pg, pc, bm25) for f in filings]