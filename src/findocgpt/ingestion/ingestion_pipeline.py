"""
src/findocgpt/ingestion/ingestion_pipeline.py

Full orchestration (DESIGN.md §4/§5):

    check ingested_filings
        -> skip if already complete
        -> parse
        -> chunk
        -> embed child chunks
        -> write Postgres
        -> clear/rebuild derived stores
        -> wait for Pinecone visibility
        -> reconcile
        -> mark complete or partial

Postgres is the source of truth. Pinecone and BM25 are derived stores.

parse_fn is injected (defaults to html_parser.fetch_and_parse) specifically
so this module is testable without a live SEC connection.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from findocgpt.ingestion.chunker import ChunkerConfig, chunk_parsed_filing
from findocgpt.ingestion.embedder import Embedder
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch
from findocgpt.ingestion.html_parser import ParsedFiling, fetch_and_parse
from findocgpt.ingestion.xbrl_client import (
    XBRLDataError,
    get_net_income,
    get_revenue,
)
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.storage.reconciliation import (
    ReconciliationResult,
    reconcile_filing,
)

logger = logging.getLogger(__name__)

ParseFn = Callable[[FilingMatch], ParsedFiling]


class IngestionError(Exception):
    pass


@dataclass(frozen=True)
class IngestionResult:
    filing_id: int
    status: str  # "skipped" | "complete" | "partial" | "failed"
    chunk_count: int
    parsing_confidence: Optional[str] = None
    xbrl_context: dict = field(default_factory=dict)
    reconciliation: Optional[ReconciliationResult] = None
    error: Optional[str] = None


def _best_effort_xbrl_context(cik: str, fiscal_year: int) -> dict:
    """Fetch selected XBRL facts as filing-level context.

    Missing structured data must not fail ingestion. These facts are used
    later by the numeric verifier as an independent evidence source.
    """
    context: dict = {}

    try:
        revenue = get_revenue(cik, fiscal_year)
        context["revenue"] = {
            "value": revenue.value,
            "tag": revenue.tag,
            "unit": revenue.unit,
            "form": revenue.form,
            "accession_number": revenue.accession_number,
        }
    except XBRLDataError as exc:
        logger.warning(
            "XBRL revenue lookup failed for CIK %s FY%s: %s",
            cik,
            fiscal_year,
            exc,
        )

    try:
        net_income = get_net_income(cik, fiscal_year)
        context["net_income"] = {
            "value": net_income.value,
            "tag": net_income.tag,
            "unit": net_income.unit,
            "form": net_income.form,
            "accession_number": net_income.accession_number,
        }
    except XBRLDataError as exc:
        logger.warning(
            "XBRL net_income lookup failed for CIK %s FY%s: %s",
            cik,
            fiscal_year,
            exc,
        )

    return context


def _wait_for_pinecone(
    filing_id: int,
    expected_chunk_ids: set[str],
    pc: PineconeStore,
    timeout_seconds: float = 30.0,
    poll_interval: float = 1.0,
) -> None:
    """Wait until all expected vectors are query-visible in Pinecone, or
    until timeout. Does NOT raise on timeout -- a permanently-missing
    vector (real partial write) and a still-propagating one (eventual
    consistency lag) look identical from here. reconcile_filing is the
    actual source of truth for complete-vs-partial; this function's only
    job is to give real propagation lag a chance to resolve before that
    check runs, not to gate it.
    """

    if not expected_chunk_ids:
        return

    deadline = time.monotonic() + timeout_seconds
    attempt = 0

    while time.monotonic() < deadline:
        attempt += 1

        actual_ids = pc.get_chunk_ids_for_filing(filing_id)

        missing_ids = expected_chunk_ids - actual_ids

        if not missing_ids:
            logger.info(
                "Pinecone vectors for filing_id=%s are fully visible "
                "after %s attempt(s).",
                filing_id,
                attempt,
            )
            return

        logger.info(
            "Waiting for Pinecone visibility for filing_id=%s: "
            "%s/%s vectors visible.",
            filing_id,
            len(expected_chunk_ids) - len(missing_ids),
            len(expected_chunk_ids),
        )

        time.sleep(poll_interval)

    actual_ids = pc.get_chunk_ids_for_filing(filing_id)
    missing_ids = expected_chunk_ids - actual_ids

    logger.warning(
        "Pinecone vectors for filing_id=%s not fully visible after %ss "
        "(%s of %s still missing) -- proceeding to reconciliation, which "
        "will correctly classify this as partial.",
        filing_id,
        timeout_seconds,
        len(missing_ids),
        len(expected_chunk_ids),
    )


def ingest_filing(
    filing: FilingMatch,
    pg: PostgresStore,
    pc: PineconeStore,
    bm25: BM25Store,
    embedder: Embedder,
    ticker: Optional[str] = None,
    parse_fn: ParseFn = fetch_and_parse,
    chunker_config: Optional[ChunkerConfig] = None,
    fetch_xbrl_context: bool = True,
) -> IngestionResult:
    """Run the full ingestion pipeline for one filing.

    A filing already marked ``complete`` is skipped.

    A filing marked ``partial`` or ``failed`` is rebuilt. Postgres remains
    the source of truth while Pinecone and BM25 are treated as derived,
    rebuildable stores.
    """

    existing = pg.get_filing_status(
        filing.cik,
        filing.accession_number,
    )

    if existing is not None and existing.get("status") == "complete":
        return IngestionResult(
            filing_id=existing["id"],
            status="skipped",
            chunk_count=existing.get("chunk_count", 0),
        )

    fiscal_year = filing.report_date.year

    filing_id = pg.upsert_ingested_filing(
        cik=filing.cik,
        accession_number=filing.accession_number,
        fiscal_year=fiscal_year,
        form=filing.form,
        ticker=ticker,
        status="ingesting",
    )

    try:
        # --------------------------------------------------------------
        # Parse filing
        # --------------------------------------------------------------

        parsed = parse_fn(filing)

        xbrl_context = (
            _best_effort_xbrl_context(
                filing.cik,
                fiscal_year,
            )
            if fetch_xbrl_context
            else {}
        )

        # --------------------------------------------------------------
        # Chunk filing
        # --------------------------------------------------------------

        base_metadata = {
            "cik": filing.cik,
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "form": filing.form,
        }

        chunks = chunk_parsed_filing(
            parsed,
            filing_id,
            base_metadata=base_metadata,
            config=chunker_config,
        )

        if not chunks:
            raise IngestionError(
                f"CIK {filing.cik} accession "
                f"{filing.accession_number}: parser produced "
                f"zero chunkable sections — parsing_confidence "
                f"was '{parsed.parsing_confidence}'."
            )

        child_chunks = [chunk for chunk in chunks if chunk.chunk_type == "child"]

        if not child_chunks:
            raise IngestionError(
                f"CIK {filing.cik} accession "
                f"{filing.accession_number}: parser produced chunks "
                f"but zero child retrieval chunks."
            )

        # --------------------------------------------------------------
        # Embed child chunks
        # --------------------------------------------------------------

        embeddings = embedder.embed_documents([chunk.content for chunk in child_chunks])

        if len(embeddings) != len(child_chunks):
            raise IngestionError(
                f"Embedder returned {len(embeddings)} embeddings "
                f"for {len(child_chunks)} child chunks."
            )

        # --------------------------------------------------------------
        # Write source-of-truth store
        #
        # Parent chunks must exist before children because child chunks
        # reference parent_chunk_id.
        # --------------------------------------------------------------

        deleted = pg.delete_chunks_for_filing(filing_id)
        if deleted:
            logger.info(
                "Deleted %s stale Postgres chunks for filing_id=%s before rewrite.",
                deleted,
                filing_id,
            )
        pg.write_chunks(chunks)

        # --------------------------------------------------------------
        # Rebuild derived stores
        #
        # A partial/failed prior ingestion may have left stale vectors or
        # BM25 records behind. Clear this filing's derived data first.
        # --------------------------------------------------------------

        logger.info(
            "Clearing existing derived data for filing_id=%s.",
            filing_id,
        )

        pc.delete_filing(filing_id)
        bm25.delete_filing(filing_id)

        logger.info(
            "Writing %s child chunks to Pinecone and BM25 for filing_id=%s.",
            len(child_chunks),
            filing_id,
        )

        pc.write_chunks(
            child_chunks,
            embeddings,
        )

        bm25.write_chunks(child_chunks)

        # --------------------------------------------------------------
        # Wait for Pinecone visibility
        #
        # Pinecone may accept an upsert before the vectors are immediately
        # query-visible. Do not reconcile until the expected IDs appear.
        # --------------------------------------------------------------

        expected_pinecone_ids = {chunk.chunk_id for chunk in child_chunks}

        _wait_for_pinecone(
            filing_id=filing_id,
            expected_chunk_ids=expected_pinecone_ids,
            pc=pc,
        )

        # --------------------------------------------------------------
        # Reconcile all stores
        #
        # Postgres child chunks are the anchor.
        # --------------------------------------------------------------

        reconciliation = reconcile_filing(
            filing_id,
            pg,
            pc,
            bm25,
        )

        final_status = "complete" if reconciliation.status == "clean" else "partial"

        # Only mark complete AFTER reconciliation succeeds.
        pg.update_filing_status(
            filing_id,
            status=final_status,
            chunk_count=len(chunks),
        )

        return IngestionResult(
            filing_id=filing_id,
            status=final_status,
            chunk_count=len(chunks),
            parsing_confidence=parsed.parsing_confidence,
            xbrl_context=xbrl_context,
            reconciliation=reconciliation,
        )

    except Exception as exc:
        pg.update_filing_status(
            filing_id,
            status="failed",
        )

        logger.exception(
            "Ingestion failed for CIK %s accession %s",
            filing.cik,
            filing.accession_number,
        )

        return IngestionResult(
            filing_id=filing_id,
            status="failed",
            chunk_count=0,
            error=str(exc),
        )
