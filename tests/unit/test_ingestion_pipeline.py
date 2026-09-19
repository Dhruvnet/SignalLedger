"""
Batch 6 definition of done: run full ingestion on 1 (dummy, real-shaped)
company end-to-end; confirm re-running skips straight to "already ingested."

No live SEC/Postgres/Pinecone reachable in this sandbox (locked-down network,
no docker) -- same constraint as Batch 5. Reuses the Batch 5 fakes' shape but
needs the fuller PostgresStore surface (get_filing_status, upsert_ingested_filing)
that reconciliation.py's fakes didn't need, so this file defines its own.

html_parser.parse_filing_sections and chunker.chunk_parsed_filing run for
real -- only the network-touching edges (sec_client.get_html, xbrl_client)
are faked/stubbed, via parse_fn injection and fetch_xbrl_context=False.
"""

from __future__ import annotations

from datetime import date

import pytest

from findocgpt.ingestion.chunker import ChunkerConfig
from findocgpt.ingestion.embedder import FakeEmbedder
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch
from findocgpt.ingestion.html_parser import parse_filing_sections
from findocgpt.ingestion.ingestion_pipeline import ingest_filing
from findocgpt.storage.chunk_record import ChunkRecord


class FakePostgresStore:
    def __init__(self):
        self._filings: dict[int, dict] = {}
        self._by_key: dict[tuple, int] = {}
        self._next_id = 1
        self.chunk_records: dict[int, list[ChunkRecord]] = {}
        self.reconciliation_log: list[dict] = []

    def get_filing_status(self, cik, accession_number):
        fid = self._by_key.get((cik, accession_number))
        return dict(self._filings[fid]) if fid is not None else None

    def upsert_ingested_filing(
        self, cik, accession_number, fiscal_year, form, ticker=None, status="pending"
    ):
        key = (cik, accession_number)
        if key in self._by_key:
            fid = self._by_key[key]
            self._filings[fid]["status"] = status
            return fid
        fid = self._next_id
        self._next_id += 1
        self._by_key[key] = fid
        self._filings[fid] = {
            "id": fid,
            "cik": cik,
            "accession_number": accession_number,
            "fiscal_year": fiscal_year,
            "form": form,
            "ticker": ticker,
            "status": status,
            "chunk_count": 0,
        }
        return fid

    def update_filing_status(self, filing_id, status, chunk_count=None):
        self._filings[filing_id]["status"] = status
        if chunk_count is not None:
            self._filings[filing_id]["chunk_count"] = chunk_count

    def write_chunks(self, chunks):
        for c in chunks:
            self.chunk_records.setdefault(c.filing_id, []).append(c)

    def get_chunk_ids_for_filing(self, filing_id, chunk_type=None):
        records = self.chunk_records.get(filing_id, [])
        if chunk_type is None:
            return {c.chunk_id for c in records}
        return {c.chunk_id for c in records if c.chunk_type == chunk_type}

    def log_reconciliation(
        self, filing_id, status, postgres_count, pinecone_count, bm25_count, details
    ):
        self.reconciliation_log.append({"filing_id": filing_id, "status": status})

    def list_filings(self, status=None):
        rows = list(self._filings.values())
        return [r for r in rows if status is None or r["status"] == status]
    
    def delete_chunks_for_filing(self, filing_id):
        return 0


class FakePineconeStore:
    def __init__(self):
        self.chunks_by_filing: dict[int, set[str]] = {}
        self.written_embeddings: dict[str, list[float]] = {}

    def write_chunks(self, chunks, embeddings):
        assert len(chunks) == len(embeddings)
        for c, emb in zip(chunks, embeddings):
            self.chunks_by_filing.setdefault(c.filing_id, set()).add(c.chunk_id)
            self.written_embeddings[c.chunk_id] = emb

    def get_chunk_ids_for_filing(self, filing_id):
        return set(self.chunks_by_filing.get(filing_id, set()))

    def delete_filing(self, filing_id: int) -> None:
        self.chunks_by_filing.pop(filing_id, None)


class FakeBM25Store:
    def __init__(self):
        self.chunks_by_filing: dict[int, set[str]] = {}

    def write_chunks(self, chunks):
        for c in chunks:
            self.chunks_by_filing.setdefault(c.filing_id, set()).add(c.chunk_id)

    def get_chunk_ids_for_filing(self, filing_id):
        return set(self.chunks_by_filing.get(filing_id, set()))

    def delete_filing(self, filing_id: int) -> None:
        self.chunks_by_filing.pop(filing_id, None)


def _dummy_10k_html() -> str:
    risk = "Our business faces material risk from adverse market conditions. " * 300
    mdna = "Revenue increased year over year due to strong demand. " * 300
    legal = "Refer to Note 30 for a description of material legal proceedings."
    return f"""
    <html><body>
    <p>Item 1A. Risk Factors</p><p>{risk}</p>
    <p>Item 3. Legal Proceedings</p><p>{legal}</p>
    <p>Item 7. Management's Discussion and Analysis</p><p>{mdna}</p>
    <p>Item 8. Financial Statements</p><p>See attached.</p>
    </body></html>
    """


@pytest.fixture
def dummy_filing():
    return FilingMatch(
        cik="9999999999",
        accession_number="0009999999-99-000099",
        primary_document="dummy-10k.htm",
        form="10-K",
        report_date=date(2023, 12, 30),
        filing_date=date(2024, 2, 1),
        is_amendment=False,
    )


@pytest.fixture
def fake_parse_fn():
    html = _dummy_10k_html()

    def _parse(filing: FilingMatch):
        return parse_filing_sections(
            html, cik=filing.cik, accession_number=filing.accession_number
        )

    return _parse


@pytest.fixture
def stores():
    return FakePostgresStore(), FakePineconeStore(), FakeBM25Store()


def test_full_ingestion_end_to_end(dummy_filing, fake_parse_fn, stores):
    pg, pc, bm25 = stores
    embedder = FakeEmbedder()

    result = ingest_filing(
        dummy_filing,
        pg,
        pc,
        bm25,
        embedder,
        ticker="DUMMY",
        parse_fn=fake_parse_fn,
        fetch_xbrl_context=False,
    )

    assert result.status == "complete"
    assert result.chunk_count > 0
    assert result.parsing_confidence == "high"
    assert result.reconciliation is not None
    assert result.reconciliation.status == "clean"

    # source of truth actually has parent + child chunks
    all_ids = pg.get_chunk_ids_for_filing(result.filing_id)
    child_ids = pg.get_chunk_ids_for_filing(result.filing_id, chunk_type="child")
    parent_ids = pg.get_chunk_ids_for_filing(result.filing_id, chunk_type="parent")
    assert child_ids and parent_ids
    assert all_ids == child_ids | parent_ids

    # only children reached Pinecone/BM25 (DESIGN.md §5) -- no parent leakage
    assert pc.get_chunk_ids_for_filing(result.filing_id) == child_ids
    assert bm25.get_chunk_ids_for_filing(result.filing_id) == child_ids

    # embeddings actually attached, one per child
    for cid in child_ids:
        assert cid in pc.written_embeddings
        assert len(pc.written_embeddings[cid]) == embedder.dim

    assert pg._filings[result.filing_id]["status"] == "complete"
    assert pg._filings[result.filing_id]["chunk_count"] == result.chunk_count


def test_rerun_skips_already_ingested(dummy_filing, fake_parse_fn, stores):
    pg, pc, bm25 = stores
    embedder = FakeEmbedder()

    first = ingest_filing(
        dummy_filing,
        pg,
        pc,
        bm25,
        embedder,
        ticker="DUMMY",
        parse_fn=fake_parse_fn,
        fetch_xbrl_context=False,
    )
    assert first.status == "complete"

    calls = {"n": 0}

    def _parse_fn_that_should_not_be_called(filing):
        calls["n"] += 1
        raise AssertionError("parse_fn must not be called on a skip path")

    second = ingest_filing(
        dummy_filing,
        pg,
        pc,
        bm25,
        embedder,
        ticker="DUMMY",
        parse_fn=_parse_fn_that_should_not_be_called,
        fetch_xbrl_context=False,
    )

    assert second.status == "skipped"
    assert second.filing_id == first.filing_id
    assert second.chunk_count == first.chunk_count
    assert calls["n"] == 0  # confirms zero re-parsing, not just zero re-fetch


def test_truly_empty_html_marks_failed(stores):
    """Truly empty HTML makes html_parser.parse_filing_sections raise
    ParsingError (not the paragraph-fallback path, which still produces a
    'full_text' chunk for garbage-but-non-empty HTML and is a legitimate low
    confidence case, not a failure). Must end in status='failed', never
    silently 'complete' with 0 chunks -- DESIGN.md §11 requires explicit
    failure, not a silent pass."""
    pg, pc, bm25 = stores
    embedder = FakeEmbedder()

    filing = FilingMatch(
        cik="1111111111",
        accession_number="0001111111-11-000011",
        primary_document="blank.htm",
        form="10-K",
        report_date=date(2023, 12, 30),
        filing_date=date(2024, 2, 1),
        is_amendment=False,
    )

    def _parse_fn_empty(f):
        return parse_filing_sections("", cik=f.cik, accession_number=f.accession_number)

    result = ingest_filing(
        filing,
        pg,
        pc,
        bm25,
        embedder,
        parse_fn=_parse_fn_empty,
        fetch_xbrl_context=False,
    )

    assert result.status == "failed"
    assert result.chunk_count == 0
    assert result.error is not None
    assert pg._filings[result.filing_id]["status"] == "failed"


def test_garbage_but_nonempty_html_still_completes_low_confidence(stores):
    """Distinguishes the paragraph-fallback case from a true failure: HTML
    with no recognizable Item headers still produces one chunkable
    'full_text' section and should complete (parsing_confidence='low'), not
    fail outright -- downstream consumers decide what to do with low
    confidence, ingestion itself shouldn't discard the data."""
    pg, pc, bm25 = stores
    embedder = FakeEmbedder()

    filing = FilingMatch(
        cik="2222222222",
        accession_number="0002222222-22-000022",
        primary_document="garbage.htm",
        form="10-K",
        report_date=date(2023, 12, 30),
        filing_date=date(2024, 2, 1),
        is_amendment=False,
    )

    def _parse_fn_garbage(f):
        return parse_filing_sections(
            "<html><body><p>nothing useful here, no Item headers at all</p></body></html>",
            cik=f.cik,
            accession_number=f.accession_number,
        )

    result = ingest_filing(
        filing,
        pg,
        pc,
        bm25,
        embedder,
        parse_fn=_parse_fn_garbage,
        fetch_xbrl_context=False,
    )

    assert result.status == "complete"
    assert result.chunk_count > 0
    assert result.parsing_confidence == "low"


def test_partial_write_surfaces_as_partial_status(dummy_filing, fake_parse_fn, stores):
    """If Pinecone silently drops a chunk mid-write, ingest_filing's own
    reconciliation call must catch it and report 'partial', not 'complete'."""
    pg, pc, bm25 = stores
    embedder = FakeEmbedder()

    original_write = pc.write_chunks

    def _flaky_write(chunks, embeddings):
        original_write(chunks[:-1], embeddings[:-1])  # drop the last child

    pc.write_chunks = _flaky_write

    result = ingest_filing(
        dummy_filing,
        pg,
        pc,
        bm25,
        embedder,
        ticker="DUMMY",
        parse_fn=fake_parse_fn,
        fetch_xbrl_context=False,
    )

    assert result.status == "partial"
    assert result.reconciliation.status == "partial"
    assert pg._filings[result.filing_id]["status"] == "partial"
