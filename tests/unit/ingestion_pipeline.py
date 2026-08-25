"""
src/findocgpt/ingestion/ingestion_pipeline.py

Full orchestration (DESIGN.md §4/§5): check ingested_filings -> skip or
ingest -> parse -> chunk -> embed children -> write all 3 stores ->
reconciliation -> mark complete. "Ingestion happens once per filing, ever"
(DESIGN.md §3) is enforced here via the skip-if-complete check up front.

parse_fn is injected (defaults to html_parser.fetch_and_parse) specifically
so this module is testable without a live SEC connection — this dev sandbox
has no network route to sec.gov, so all pipeline tests here run against a
fake parse_fn that returns a pre-built ParsedFiling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from findocgpt.ingestion.chunker import ChunkerConfig, chunk_parsed_filing
from findocgpt.ingestion.embedder import Embedder
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch
from findocgpt.ingestion.html_parser import ParsedFiling, fetch_and_parse
from findocgpt.ingestion.xbrl_client import XBRLDataError, get_net_income, get_revenue
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.storage.reconciliation import ReconciliationResult, reconcile_filing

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
    """Cross-referenced XBRL facts attached as filing-level metadata — used
    by the numeric verifier (Batch 8) as one of its two independent paths.
    Best-effort: a company legitimately not reporting a concept (e.g. a
    non-calendar-FY mismatch, or a tag this filer never used) must not fail
    the whole ingestion — DESIGN.md §11's failure table treats missing
    structured data as a verifier-time UNVERIFIED/INSUFFICIENT_EVIDENCE case,
    not an ingestion-time hard failure."""
    context: dict = {}
    try:
        revenue = get_revenue(cik, fiscal_year)
        context["revenue"] = {
            "value": revenue.value, "tag": revenue.tag, "unit": revenue.unit,
            "form": revenue.form, "accession_number": revenue.accession_number,
        }
    except XBRLDataError as exc:
        logger.warning("XBRL revenue lookup failed for CIK %s FY%s: %s", cik, fiscal_year, exc)

    try:
        net_income = get_net_income(cik, fiscal_year)
        context["net_income"] = {
            "value": net_income.value, "tag": net_income.tag, "unit": net_income.unit,
            "form": net_income.form, "accession_number": net_income.accession_number,
        }
    except XBRLDataError as exc:
        logger.warning("XBRL net_income lookup failed for CIK %s FY%s: %s", cik, fiscal_year, exc)

    return context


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
    """Run the full ingestion pipeline for one filing. Idempotent: re-running
    against a filing already at status='complete' skips straight through
    without touching SEC, the parser, or the embedder again."""

    existing = pg.get_filing_status(filing.cik, filing.accession_number)
    if existing is not None and existing.get("status") == "complete":
        return IngestionResult(
            filing_id=existing["id"],
            status="skipped",
            chunk_count=existing.get("chunk_count", 0),
        )

    # DESIGN.md: match fiscal year off reportDate, never filingDate.
    # FilingMatch carries report_date (a date), not a fiscal_year int
    # directly -- derive it here, once, rather than scattering
    # `.report_date.year` across callers.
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
        parsed = parse_fn(filing)

        xbrl_context = (
            _best_effort_xbrl_context(filing.cik, fiscal_year)
            if fetch_xbrl_context
            else {}
        )

        base_metadata = {"ticker": ticker, "fiscal_year": fiscal_year, "form": filing.form}
        chunks = chunk_parsed_filing(parsed, filing_id, base_metadata=base_metadata, config=chunker_config)

        if not chunks:
            raise IngestionError(
                f"CIK {filing.cik} accession {filing.accession_number}: parser produced "
                f"zero chunkable sections — parsing_confidence was '{parsed.parsing_confidence}'."
            )

        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        embeddings = embedder.embed_documents([c.content for c in child_chunks])

        # Write order matters for the parent_chunk_id FK: `chunks` (Postgres)
        # is already parent-before-child per chunker.py's guarantee.
        pg.write_chunks(chunks)
        pc.write_chunks(child_chunks, embeddings)
        bm25.write_chunks(child_chunks)

        pg.update_filing_status(filing_id, status="complete", chunk_count=len(chunks))

        reconciliation = reconcile_filing(filing_id, pg, pc, bm25)
        # reconcile_filing already downgrades status to 'partial' internally
        # on mismatch — read it back rather than re-deriving the status here.
        final_status = "complete" if reconciliation.status == "clean" else "partial"

        return IngestionResult(
            filing_id=filing_id,
            status=final_status,
            chunk_count=len(chunks),
            parsing_confidence=parsed.parsing_confidence,
            xbrl_context=xbrl_context,
            reconciliation=reconciliation,
        )

    except Exception as exc:
        pg.update_filing_status(filing_id, status="failed")
        logger.exception(
            "Ingestion failed for CIK %s accession %s", filing.cik, filing.accession_number
        )
        return IngestionResult(
            filing_id=filing_id,
            status="failed",
            chunk_count=0,
            error=str(exc),
        )