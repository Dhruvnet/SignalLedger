# scripts/dump_for_labeling.py
import os, sys, argparse, psycopg
from dotenv import load_dotenv
load_dotenv()

ap = argparse.ArgumentParser()
ap.add_argument("ticker"); ap.add_argument("fy", type=int)
ap.add_argument("--items", nargs="+", default=["1A"])
ap.add_argument("--max", type=int, default=60)
ap.add_argument("--min-words", type=int, default=40)
a = ap.parse_args()

with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
    rows = conn.execute(
        "SELECT c.chunk_id, c.item_key, c.content FROM chunks c "
        "JOIN ingested_filings f ON f.id=c.filing_id "
        "WHERE c.chunk_type='child' AND f.ticker=%s AND f.fiscal_year=%s "
        "AND c.item_key = ANY(%s) ORDER BY c.chunk_id LIMIT %s",
        (a.ticker, a.fy, a.items, a.max)).fetchall()

for cid, item, text in rows:
    t = " ".join(text.split())
    if len(t.split()) >= a.min_words:
        print(f"### {cid} | item {item}\n{t}\n")