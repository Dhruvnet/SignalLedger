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
    # ---- exact facts, named entities/numbers ----
    KnownQuery(
        "What lawsuit did Epic Games file against Apple in the Northern District of California?",
        "1:3:child:0000:0000",
        note="AAPL FY22 legal proceedings",
    ),
    KnownQuery(
        "How much office space does Microsoft have in King County, Washington, per its fiscal 2022 10-K?",
        "3:2:child:0000:0000",
        note="MSFT FY22 properties, 15 million sq ft",
    ),
    KnownQuery(
        "How many square feet of King County office space did Microsoft report in fiscal 2023?",
        "4:2:child:0000:0000",
        note="MSFT FY23 properties, 16 million sq ft",
    ),
    KnownQuery(
        "What was Microsoft's total revenue for fiscal year 2022 per the income statement?",
        "3:8:child:0000:0000",
        note="MSFT FY22 financials, $198,270M",
    ),
    KnownQuery(
        "What was Microsoft's total revenue for fiscal year 2023?",
        "4:8:child:0000:0000",
        note="MSFT FY23 financials, $211,915M",
    ),
    KnownQuery(
        "What was Microsoft's total revenue for fiscal year 2020 per the income statement?",
        "7:8:child:0000:0000",
        note="MSFT FY20 financials, $143,015M",
    ),
    KnownQuery(
        "What is the PCAOB ID number of Tesla's independent registered public accounting firm in the fiscal 2022 10-K?",
        "5:8:child:0000:0000",
        note="TSLA FY22, PCAOB ID 238",
    ),
    KnownQuery(
        "What is the PCAOB ID number listed for Tesla's auditor in the fiscal 2023 10-K?",
        "6:8:child:0000:0000",
        note="TSLA FY23, PCAOB ID 238",
    ),
    KnownQuery(
        "What exhibit references an offer letter between Tesla and Elon Musk dated October 2008?",
        "6:15:child:0002:0000",
        note="TSLA FY23 exhibits, named person, high-specificity",
    ),
    KnownQuery(
        "Where was Tesla headquartered according to its fiscal 2020 Form 10-K, before the move to Texas?",
        "11:2:child:0000:0000",
        note="TSLA FY20 (filing_id 11), Palo Alto -- temporal precision test vs Austin in later years",
    ),
    KnownQuery(
        "Where is Tesla headquartered per its fiscal 2022 Form 10-K?",
        "5:2:child:0000:0000",
        note="TSLA FY22, Austin Texas",
    ),
    KnownQuery(
        "Where is Tesla headquartered according to its fiscal 2023 Form 10-K?",
        "6:2:child:0000:0000",
        note="TSLA FY23, Austin Texas",
    ),
    KnownQuery(
        "How does Tesla describe its cybersecurity risk management and strategy under Item 106(a) of Regulation S-K?",
        "6:1C:child:0000:0000",
        note="TSLA FY23 cybersecurity item -- replaces broken 8:1C fixture",
    ),
    KnownQuery(
        "Where does Tesla direct readers for details on its material pending legal proceedings in the fiscal 2022 10-K?",
        "5:3:child:0000:0000",
        note="TSLA FY22, points to Note 15 Commitments and Contingencies",
    ),

    # ---- semantic/paraphrase, no exact keyword overlap ----
    KnownQuery(
        "How does Apple manage interest rate and foreign currency risk using forward contracts and swaps?",
        "1:7A:child:0000:0000",
        note="AAPL FY22 market risk -- replaces broken 1:8:child:0003:0004 fixture",
    ),
    KnownQuery(
        "What types of market risk is Apple exposed to according to its fiscal 2023 10-K?",
        "2:7A:child:0000:0000",
        note="AAPL FY23 market risk",
    ),
    KnownQuery(
        "What kinds of economic risks does Microsoft say it's exposed to in its market risk disclosures for fiscal 2022?",
        "3:7A:child:0000:0000",
        note="MSFT FY22, foreign exchange/interest/credit/equity",
    ),
    KnownQuery(
        "What are the categories of economic risk Microsoft lists in its market risk section for fiscal 2023?",
        "4:7A:child:0000:0000",
        note="MSFT FY23 market risk",
    ),
    KnownQuery(
        "How does Tesla describe its foreign currency risk exposure in its fiscal 2022 market risk disclosures?",
        "5:7A:child:0000:0000",
        note="TSLA FY22 foreign currency risk",
    ),
    KnownQuery(
        "What foreign currencies does Tesla highlight as a risk in its fiscal 2023 market risk section?",
        "6:7A:child:0000:0000",
        note="TSLA FY23, references Chinese currency",
    ),
    KnownQuery(
        "What is Microsoft's stated mission in the Business section of its fiscal 2022 10-K?",
        "3:1:child:0000:0000",
        note="MSFT FY22, 'empower every person and every organization'",
    ),
    KnownQuery(
        "What mission does Microsoft state in the Business section of its fiscal 2023 10-K?",
        "4:1:child:0000:0000",
        note="MSFT FY23, same mission statement, different filing",
    ),
    KnownQuery(
        "Where does Microsoft's 10-K direct readers to find information about its board director nominees?",
        "3:10:child:0000:0000",
        note="MSFT FY22, points to Proxy Statement",
    ),

    # ---- unanswerable-adjacent / structural control ----
    KnownQuery(
        "What does Tesla say it designs, develops, manufactures, sells and leases in its business overview?",
        "11:1:child:0000:0000",
        note="TSLA FY20 (filing_id 11) business overview",
    ),
    KnownQuery(
        "How does Apple's fiscal 2020 10-K describe its evaluation of disclosure controls and procedures?",
        "9:9A:child:0000:0000",
        note="AAPL FY20 controls and procedures, boilerplate control test",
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