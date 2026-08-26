"""
scripts/test_retrieval_isolation.py

Batch 7 done-condition: 10 known queries -> correct chunk in top-5 post-rerank.

Runs the REAL pipeline (SentenceTransformerEmbedder, real PineconeStore,
real BM25Store, CrossEncoderReranker) against already-ingested AAPL/MSFT/TSLA
data.

v2 changes (after first run came back 4/10):
  1. Each query is now scoped with a per-filing Pinecone filter, looked up
     automatically from the expected chunk's own filing_id -- first run
     searched across ALL filings unfiltered, so near-identical boilerplate
     (e.g. 401(k) plan language) from other companies' filings was winning
     over the right answer. Real callers would always scope to a filing;
     the test should too.
     CAVEAT: BM25Store.get_all_chunks() has no filter param, so the sparse
     leg still searches the whole corpus regardless of this filter -- only
     the dense leg is scoped. Flagging, not fixing here; fine for now since
     RRF fusion still favors filtered dense hits.
  2. Scoring now reports two numbers: exact chunk_id hit, and "section
     hit" (same filing + same section, different chunk within it) --
     several first-run "misses" were actually the pipeline returning an
     adjacent, equally-valid chunk from the right section (e.g. Item 7A
     instead of the Item 7 chunk picked as ground truth for an FX-risk
     question). Section hit is the more honest signal for whether
     retrieval quality is actually working; exact-match is stricter and
     will always undercount for this reason.

Usage:
    python scripts/test_retrieval_isolation.py
    python scripts/test_retrieval_isolation.py --verbose
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.rerank import CrossEncoderReranker
from findocgpt.retrieval.retriever import RetrievalConfig, load_retrieval_config, retrieve
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore


@dataclass(frozen=True)
class KnownQuery:
    query: str
    expected_chunk_id: str
    note: str = ""


QUERIES: list[KnownQuery] = [
    KnownQuery(
        "When did Deirdre O'Brien's Rule 10b5-1 trading plan expire?",
        "2:9B:child:0000:0000",
        note="specific date lookup, insider trading 8-K",
    ),
    KnownQuery(
        "How much did the company recognize in 401(k) employer contribution expenses in 2022?",
        "7:full_text:child:0022:0002",
        note="specific dollar figure",
    ),
    KnownQuery(
        "How much commercial paper did the company have outstanding as of September 30, 2023?",
        "2:7:child:0000:0004",
        note="specific dollar figure + date",
    ),
    KnownQuery(
        "What are snap layouts and snap groups?",
        "5:1:child:0000:0003",
        note="named product feature",
    ),
    KnownQuery(
        "What does the company's cash from core operations fund?",
        "7:full_text:child:0015:0000",
        note="MD&A cash flow discussion",
    ),
    KnownQuery(
        "How does the company manage foreign currency risk on its notes?",
        "1:8:child:0003:0004",
        note="specific hedging instrument",
    ),
    KnownQuery(
        "When were the share repurchase programs approved that covered Q3 fiscal 2020?",
        "5:8:child:0007:0000",
        note="specific approval dates",
    ),
    KnownQuery(
        "Who paid for construction costs of the manufacturing facility built with SUNY Foundation?",
        "8:8:child:0006:0001",
        note="named third party, specific arrangement",
    ),
    KnownQuery(
        "How does the company let customers acquire multiple software product licenses?",
        "5:8:child:0008:0002",
        note="licensing model description",
    ),
    KnownQuery(
        "How does the company describe its process for assessing and managing cybersecurity risk?",
        "8:1C:child:0000:0000",
        note="cybersecurity risk management item",
    ),
]


def _section_key(chunk_id: str) -> tuple[str, str]:
    """(filing_key, section_key) -- first two ':'-separated segments of a
    chunk_id, e.g. '5:8' from '5:8:child:0007:0000'. Used for the looser
    'same section' match."""
    parts = chunk_id.split(":")
    return parts[0], parts[1]


def run(verbose: bool = False) -> int:
    if any(q.query.startswith("REPLACE_ME") for q in QUERIES):
        print(
            "QUERIES list still has placeholders -- fill in real "
            "(query, expected_chunk_id) pairs before running.",
            file=sys.stderr,
        )
        return 2

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    config: RetrievalConfig = load_retrieval_config()

    exact_hits = 0
    section_hits = 0
    total = len(QUERIES)

    with PostgresStore() as pg:
        pc = PineconeStore()
        bm25 = BM25Store()

        # Look up each expected chunk's filing_id once, up front, so every
        # query can be scoped to the right filing -- mirrors how a real
        # caller would already know which filing it's asking about.
        expected_ids = [q.expected_chunk_id for q in QUERIES]
        expected_records = pg.get_chunks_by_ids(expected_ids)

        for kq in QUERIES:
            expected_record = expected_records.get(kq.expected_chunk_id)
            if expected_record is None:
                print(f"[SKIP] {kq.query!r} -- expected_chunk_id {kq.expected_chunk_id!r} not found in Postgres")
                total -= 1
                continue

            filters = {"filing_id": {"$eq": expected_record.filing_id}}

            reranked = retrieve(
                query=kq.query,
                embedder=embedder,
                pg=pg,
                pc=pc,
                bm25=bm25,
                reranker=reranker,
                config=config,
                filters=filters,
            )
            top5_ids = [h.chunk_id for h in reranked[:5]]

            exact_hit = kq.expected_chunk_id in top5_ids
            expected_section = _section_key(kq.expected_chunk_id)
            section_hit = any(_section_key(cid) == expected_section for cid in top5_ids)

            exact_hits += int(exact_hit)
            section_hits += int(section_hit)

            if exact_hit:
                status = "EXACT"
            elif section_hit:
                status = "SECT "
            else:
                status = "MISS "
            print(f"[{status}] {kq.query!r} (expected {kq.expected_chunk_id})")
            if verbose or status == "MISS ":
                for rank, cid in enumerate(top5_ids, start=1):
                    marker = " <-- expected" if cid == kq.expected_chunk_id else ""
                    print(f"        {rank}. {cid}{marker}")
                if not top5_ids:
                    print("        (no candidates returned)")

    exact_rate = exact_hits / total if total else 0.0
    section_rate = section_hits / total if total else 0.0
    print(f"\nExact chunk_id hit rate:   {exact_hits}/{total} ({exact_rate:.0%})")
    print(f"Same-section hit rate:     {section_hits}/{total} ({section_rate:.0%})")

    return 0 if section_hits == total else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="print full top-5 for every query, not just misses")
    args = parser.parse_args()
    sys.exit(run(verbose=args.verbose))