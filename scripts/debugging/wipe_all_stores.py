"""
scripts/debugging/wipe_all_stores.py

Deletes EVERYTHING from Postgres (chunks, ingested_filings, reconciliation_log,
ids restart at 1), Pinecone (default namespace) and the BM25 JSON.
IRREVERSIBLE. Run pg_dump + snapshot_gold_chunks.py first.

  python scripts/debugging/wipe_all_stores.py          # asks you to type WIPE
  python scripts/debugging/wipe_all_stores.py --yes    # no prompt
"""
from dotenv import load_dotenv

load_dotenv()

import argparse
import sys
import time

from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore


def _pinecone_count(pc: PineconeStore) -> int:
    stats = pc._index.describe_index_stats()
    n = getattr(stats, "total_vector_count", None)
    if n is None:
        n = stats["total_vector_count"]
    return int(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    pg, pc, bm25 = PostgresStore(), PineconeStore(), BM25Store()

    with pg._cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM chunks")
        n_chunks = cur.fetchone()["n"]
        cur.execute("SELECT count(*) AS n FROM ingested_filings")
        n_filings = cur.fetchone()["n"]
    print(f"BEFORE  postgres: {n_filings} filings / {n_chunks} chunks | "
          f"pinecone: {_pinecone_count(pc)} vectors | bm25: {len(bm25.all_chunk_ids())} chunks")

    if not args.yes and input("Type WIPE to delete all of it: ").strip() != "WIPE":
        print("aborted")
        return 1

    with pg._cursor() as cur:
        cur.execute(
            "TRUNCATE TABLE reconciliation_log, chunks, ingested_filings RESTART IDENTITY CASCADE"
        )
    pg._conn.commit()

    try:
        pc._index.delete(delete_all=True)
    except Exception as exc:  # noqa: BLE001
        # Pinecone 404s when the namespace is already empty/nonexistent
        if "404" in str(exc) or "not found" in str(exc).lower():
            print("pinecone: namespace already empty")
        else:
            raise

    bm25._data = {}
    bm25._save()

    time.sleep(3)  # Pinecone stats are eventually consistent
    with pg._cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM chunks")
        n_after = cur.fetchone()["n"]
    print(f"AFTER   postgres chunks: {n_after} | pinecone: {_pinecone_count(pc)} | "
          f"bm25: {len(BM25Store().all_chunk_ids())}")
    pg.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())