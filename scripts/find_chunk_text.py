"""
python scripts/find_chunk_text.py "capitalized interest" 3
python scripts/find_chunk_text.py --filings
"""
import os
import sys

import psycopg
from dotenv import load_dotenv

load_dotenv()
arg = sys.argv[1]
filing_id = int(sys.argv[2]) if len(sys.argv) > 2 else None

with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
    if arg == "--filings":
        rows = conn.execute(
            "SELECT id, ticker, fiscal_year, form, accession_number, status "
            "FROM ingested_filings ORDER BY id"
        ).fetchall()
    else:
        sql = "SELECT chunk_id, chunk_type FROM chunks WHERE content ILIKE %s"
        params = [f"%{arg}%"]
        if filing_id is not None:
            sql += " AND filing_id = %s"
            params.append(filing_id)
        rows = conn.execute(sql + " ORDER BY chunk_id", params).fetchall()
for r in rows:
    print(r)