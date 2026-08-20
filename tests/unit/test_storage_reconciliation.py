"""
Batch 5 definition of done: write a dummy filing's chunks to all 3 stores
and reconciliation reports clean.

Requires a running local Postgres (docker-compose up, schema applied) and a
real Pinecone index (dimension must match PineconeConfig.dimension, 384 for
bge-small-en-v1.5) — hits real infrastructure, consistent with how Batches
2-4 test against live SEC data rather than mocks.
"""

import random
import uuid

import pytest # type: ignore

from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.chunk_record import ChunkRecord
from findocgpt.storage.reconciliation import reconcile_filing


def _dummy_embedding(dim: int = 384) -> list[float]:
    return [random.random() for _ in range(dim)]


@pytest.fixture
def stores(tmp_path):
    pg = PostgresStore()
    pg.apply_schema()
    pc = PineconeStore()
    bm25 = BM25Store(index_path=str(tmp_path / "bm25_test_index.json"))
    yield pg, pc, bm25
    pg.close()


def test_dummy_filing_reconciles_clean(stores):
    pg, pc, bm25 = stores

    filing_id = pg.upsert_ingested_filing(
        cik="0000320193",
        accession_number=f"test-{uuid.uuid4()}",
        fiscal_year=2023,
        form="10-K",
        ticker="AAPL",
        status="ingesting",
    )

    chunks = [
        ChunkRecord(
            chunk_id=f"{filing_id}-chunk-{i}",
            filing_id=filing_id,
            chunk_type="child",
            content=f"Dummy chunk content number {i} for reconciliation testing.",
            item_key="1A",
            section_title="Risk Factors",
        )
        for i in range(5)
    ]
    embeddings = [_dummy_embedding() for _ in chunks]

    pg.write_chunks(chunks)
    pc.write_chunks(chunks, embeddings)
    bm25.write_chunks(chunks)
    pg.update_filing_status(filing_id, status="complete", chunk_count=len(chunks))

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "clean", result.as_details_dict()
    assert result.postgres_count == 5
    assert result.pinecone_count == 5
    assert result.bm25_count == 5


def test_partial_write_detected(stores):
    """Simulate the exact failure mode reconciliation exists to catch: chunks
    land in Postgres + BM25 but Pinecone's write silently fails/is skipped."""
    pg, pc, bm25 = stores

    accession_number = f"test-partial-{uuid.uuid4()}"
    filing_id = pg.upsert_ingested_filing(
        cik="0000320193",
        accession_number=accession_number,
        fiscal_year=2023,
        form="10-K",
        ticker="AAPL",
        status="ingesting",
    )

    chunks = [
        ChunkRecord(
            chunk_id=f"{filing_id}-chunk-{i}",
            filing_id=filing_id,
            chunk_type="child",
            content=f"Partial-write test chunk {i}.",
            item_key="3",
        )
        for i in range(3)
    ]

    pg.write_chunks(chunks)
    bm25.write_chunks(chunks)
    # deliberately skip pc.write_chunks(...) to simulate a failed Pinecone write
    pg.update_filing_status(filing_id, status="complete", chunk_count=len(chunks))

    result = reconcile_filing(filing_id, pg, pc, bm25)

    assert result.status == "partial"
    assert result.missing_in_pinecone == {c.chunk_id for c in chunks}

    # reconciliation must flag the filing itself, not just return an
    # in-memory result the caller could ignore
    updated = pg.get_filing_status(cik="0000320193", accession_number=accession_number)
    assert updated["status"] == "partial"