"""
scripts/debugging/snapshot_gold_chunks.py  -- run BEFORE wipe_all_stores.py

Saves the text + (cik, fiscal_year, item_key) of every chunk that
golden_qa.jsonl points at, so gold labels can be re-mapped after re-ingest.
"""
from dotenv import load_dotenv

load_dotenv()

import json
from pathlib import Path

from findocgpt.storage.postgres_store import PostgresStore

GOLDEN = Path("data/eval_sets/golden_qa.jsonl")
OUT = Path("data/eval_sets/gold_chunk_snapshot.json")


def main() -> None:
    ids: set[str] = set()
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.update(json.loads(line).get("gold_chunk_ids") or [])

    pg = PostgresStore()
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.chunk_type, c.item_key, c.content,
                   f.cik, f.fiscal_year, f.ticker
            FROM chunks c JOIN ingested_filings f ON f.id = c.filing_id
            WHERE c.chunk_id = ANY(%s)
            """,
            (sorted(ids),),
        )
        snap = {r["chunk_id"]: dict(r) for r in cur.fetchall()}

    missing = sorted(ids - snap.keys())
    OUT.write_text(json.dumps(snap, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"gold ids referenced: {len(ids)} | snapshotted: {len(snap)} | dangling: {len(missing)}")
    if missing:
        print("DANGLING (already dead labels, fix by hand):", missing)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()