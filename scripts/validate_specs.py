# python scripts/validate_specs.py data\eval_sets\specs.jsonl

import json, os, sys
import psycopg
from dotenv import load_dotenv

load_dotenv()
specs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
bad = 0
with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
    for s in specs:
        a = s.get("gold_anchor")
        if not a:
            continue
        # map (cik, fy) -> filing id; adjust column name if yours differs
        fil = conn.execute(
            "SELECT id FROM ingested_filings WHERE fiscal_year=%s "
            "AND accession_number LIKE %s",
            (s["fiscal_year"], "%"),
        ).fetchall()
        rows = conn.execute(
            "SELECT c.chunk_id, c.filing_id FROM chunks c "
            "JOIN ingested_filings f ON f.id=c.filing_id "
            "WHERE c.chunk_type='child' AND c.content ILIKE %s "
            "AND f.fiscal_year=%s",
            (f"%{a}%", s["fiscal_year"]),
        ).fetchall()
        if not rows:
            bad += 1
            print(f"MISSING  {s['id']}: anchor not found -> {a!r}")
        else:
            print(f"OK       {s['id']}: {[r[0] for r in rows][:3]}")
print(f"{bad} bad anchors")