"""
scripts/run_ingestion.py

Real CLI entrypoint. Was NotImplementedError since Batch 1 -- Batch 6's
pipeline modules existed but nothing wired them to a command line.

Usage:
    python scripts/run_ingestion.py --ticker AAPL --years 2022 2023
    python scripts/run_ingestion.py --ticker AAPL --years 2022 2023 --fake-embedder
"""
from __future__ import annotations
from dotenv import load_dotenv

load_dotenv()

import argparse
import logging
import sys

from findocgpt.ingestion.cik_resolver import ResolutionError, resolve
from findocgpt.ingestion.embedder import FakeEmbedder, SentenceTransformerEmbedder
from findocgpt.ingestion.fiscal_year_matcher import NoMatchingFilingError, match_fiscal_year
from findocgpt.ingestion.ingestion_pipeline import ingest_filing
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("run_ingestion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest 10-K filings for a company.")
    parser.add_argument("--ticker", required=True, help="Ticker or company name, e.g. AAPL")
    parser.add_argument("--years", nargs="+", type=int, required=True, help="Fiscal years to ingest")
    parser.add_argument(
        "--fake-embedder", action="store_true",
        help="Use FakeEmbedder instead of real bge-small-en-v1.5 (no huggingface.co access needed)",
    )
    parser.add_argument(
        "--prefer-amendment", action="store_true",
        help="Prefer 10-K/A over original 10-K when both exist for a fiscal year",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        entity = resolve(args.ticker)
    except ResolutionError as exc:
        logger.error("Could not resolve '%s': %s", args.ticker, exc)
        return 1

    logger.info("Resolved '%s' -> CIK %s (%s)", args.ticker, entity.cik, entity.title)

    embedder = FakeEmbedder() if args.fake_embedder else SentenceTransformerEmbedder()
    if args.fake_embedder:
        logger.warning(
            "Using FakeEmbedder -- vectors are NOT semantically meaningful. "
            "Real retrieval quality cannot be evaluated with this run."
        )

    pg = PostgresStore()
    pc = PineconeStore()
    bm25 = BM25Store()

    results = []
    for year in args.years:
        try:
            filing = match_fiscal_year(entity.cik, year, prefer_amendment=args.prefer_amendment)
        except NoMatchingFilingError as exc:
            logger.error("Fiscal year %s: %s", year, exc)
            results.append((year, "no_filing_found"))
            continue

        logger.info(
            "Fiscal year %s -> %s accession %s (report_date=%s)",
            year, filing.form, filing.accession_number, filing.report_date,
        )

        result = ingest_filing(filing, pg=pg, pc=pc, bm25=bm25, embedder=embedder, ticker=entity.ticker)

        logger.info(
            "Fiscal year %s: filing_id=%s status=%s chunk_count=%s parsing_confidence=%s",
            year, result.filing_id, result.status, result.chunk_count, result.parsing_confidence,
        )
        if result.status == "failed":
            logger.error("Fiscal year %s failed: %s", year, result.error)
        if result.reconciliation is not None and result.reconciliation.status != "clean":
            logger.warning(
                "Fiscal year %s reconciliation NOT clean: %s",
                year, result.reconciliation.as_details_dict(),
            )

        results.append((year, result.status))

    logger.info("=== Summary for %s (CIK %s) ===", entity.ticker, entity.cik)
    for year, status in results:
        logger.info("  FY%s: %s", year, status)

    failed = [y for y, s in results if s in ("failed", "no_filing_found", "partial")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
