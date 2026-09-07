"""
scripts/backfill_missing_vectors.py

Re-embeds and re-writes chunk_ids flagged by reconciliation_log as missing
from Pinecone and/or BM25. Reads chunk content from Postgres (source of
truth, per reconciliation.py's own anchor-set design).

Run:
    python scripts/backfill_missing_vectors.py --ids 8:8:child:0006:0004,8:8:child:0012:0003,8:8:child:0012:0004,8:8:child:0013:0000,2:15:child:0000:0004,2:8:child:0002:0004,2:8:child:0003:0004,2:8:child:0004:0004,2:8:child:0005:0000,1:8:child:0000:0005,1:8:child:0001:0004,1:8:child:0005:0003
    python scripts/backfill_missing_vectors.py --reconcile-after 1,2,8
"""
from __future__ import annotations
import argparse
from dotenv import load_dotenv
load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.reconciliation import reconcile_filing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True, help="comma-separated chunk_ids to backfill")
    parser.add_argument(
        "--reconcile-after",
        type=str,
        default=None,
        help="comma-separated filing_ids to re-run reconcile_filing on after backfill",
    )
    args = parser.parse_args()
    chunk_ids = args.ids.split(",")

    pg = PostgresStore()
    pc = PineconeStore()
    bm25 = BM25Store()
    embedder = SentenceTransformerEmbedder()

    records = pg.get_chunks_by_ids(chunk_ids)
    missing_from_pg = [cid for cid in chunk_ids if cid not in records]
    if missing_from_pg:
        print(f"WARNING: not even in Postgres, can't backfill: {missing_from_pg}")

    chunks = [records[cid] for cid in chunk_ids if cid in records]
    if not chunks:
        print("Nothing to backfill.")
        return

    texts = [c.content for c in chunks]
    embeddings = embedder.embed_documents(texts)

    pc.write_chunks(chunks, embeddings)
    print(f"Wrote {len(chunks)} chunks to Pinecone.")

    bm25.write_chunks(chunks)
    print(f"Wrote {len(chunks)} chunks to BM25.")

    if args.reconcile_after:
        for fid_str in args.reconcile_after.split(","):
            fid = int(fid_str)
            result = reconcile_filing(fid, pg, pc, bm25)
            print(
                f"filing_id={fid}: status={result.status} "
                f"pg={result.postgres_count} pc={result.pinecone_count} bm25={result.bm25_count}"
            )
            if result.status != "clean":
                print(f"  still missing_in_pinecone={sorted(result.missing_in_pinecone)}")
                print(f"  still missing_in_bm25={sorted(result.missing_in_bm25)}")


if __name__ == "__main__":
    main()