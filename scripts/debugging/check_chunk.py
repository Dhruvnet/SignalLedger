"""
scripts/check_chunk.py

One-off: dump full chunk content for a filing to a file instead of psql
terminal (which truncates long content columns). Adjust the WHERE clause
per query, or pass a raw SQL string via --sql.

Run:
    python scripts/check_chunk.py --filing-id 10 --like "outstanding" "indebtedness"
    python scripts/check_chunk.py --sql "SELECT * FROM reconciliation_log WHERE filing_id IN (1,2,8) ORDER BY checked_at DESC"
"""

from __future__ import annotations
import argparse
from dotenv import load_dotenv
load_dotenv()

from findocgpt.storage.postgres_store import PostgresStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filing-id", type=int, default=None)
    parser.add_argument("--like", nargs="*", default=None, help="ILIKE terms, ANDed together")
    parser.add_argument("--sql", type=str, default=None, help="raw SQL, overrides --filing-id/--like")
    parser.add_argument("--out", type=str, default="docs/chunk_check_output.txt")
    args = parser.parse_args()

    pg = PostgresStore()
    # Uses whatever raw connection PostgresStore wraps -- adjust attribute
    # name (._conn / .conn / .engine) if this doesn't match your real class.
    conn = pg._conn if hasattr(pg, "_conn") else pg.conn

    if args.sql:
        sql = args.sql
    else:
        conditions = ["filing_id = %s"] if args.filing_id else []
        params = [args.filing_id] if args.filing_id else []
        if args.like:
            for term in args.like:
                conditions.append("content ILIKE %s")
                params.append(f"%{term}%")
        where = " AND ".join(conditions) or "TRUE"
        sql = f"SELECT chunk_id, filing_id, chunk_type, section_title, content FROM chunks WHERE {where}"

    with conn.cursor() as cur:
        cur.execute(sql, params if not args.sql else None)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"Query: {sql}\nRows: {len(rows)}\n\n")
        for row in rows:
            f.write("=" * 70 + "\n")
            for col, val in zip(cols, row):
                f.write(f"{col}: {val}\n")
            f.write("\n")

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()