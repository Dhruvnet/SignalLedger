"""
scripts/sample_chunks.py

Helper for building scripts/test_retrieval_isolation.py's QUERIES list.
Pulls N random child chunks straight through PostgresStore (no raw psql
needed) and prints a short preview of each so you can eyeball which ones
are distinctive enough to use as ground truth.

Usage:
    python scripts/sample_chunks.py
    python scripts/sample_chunks.py --n 15 --preview-chars 200
    python scripts/sample_chunks.py --ticker AAPL
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from findocgpt.storage.postgres_store import PostgresStore

load_dotenv()


def sample(n: int, preview_chars: int, ticker: str | None) -> None:
    with PostgresStore() as pg:
        with pg._cursor() as cur:
            if ticker:
                cur.execute(
                    """
                    SELECT c.chunk_id, c.section_title, c.content
                    FROM chunks c
                    JOIN ingested_filings f ON f.id = c.filing_id
                    WHERE c.chunk_type = 'child' AND f.ticker = %s
                    ORDER BY random()
                    LIMIT %s
                    """,
                    (ticker, n),
                )
            else:
                cur.execute(
                    """
                    SELECT chunk_id, section_title, content
                    FROM chunks
                    WHERE chunk_type = 'child'
                    ORDER BY random()
                    LIMIT %s
                    """,
                    (n,),
                )
            rows = cur.fetchall()

    for i, row in enumerate(rows, start=1):
        preview = " ".join(row["content"].split())[:preview_chars]
        print(f"{i:>2}. {row['chunk_id']}  [{row['section_title']}]")
        print(f"    {preview}...")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10, help="number of chunks to sample")
    parser.add_argument("--preview-chars", type=int, default=150, help="chars of content to preview")
    parser.add_argument("--ticker", default=None, help="filter to one ticker, e.g. AAPL")
    args = parser.parse_args()
    sample(args.n, args.preview_chars, args.ticker)