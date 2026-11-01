"""
scripts/export_label_sheet.py

Export golden rows that the e2e scorer cannot grade (no gold_numeric_value,
no gold_numeric_values, no gold_answer_summary) to a CSV for HAND labeling.

Label from the GOLD CHUNK TEXT (or the filing). Never copy numbers out of the
pipeline's own answer: that makes the eval circular.

Usage (repo root):
  python scripts/export_label_sheet.py --category cross_year
  python scripts/export_label_sheet.py                  # every ungradable row
  python scripts/export_label_sheet.py --no-db          # skip chunk text
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GOLDEN = "data/eval_sets/golden_qa.v4.jsonl"
DEFAULT_OUT = "docs/label_sheet_v5.csv"
MAX_CHARS_PER_CHUNK = 2500


def has_reference(row: dict) -> bool:
    return (
        bool((row.get("gold_answer_summary") or "").strip())
        or row.get("gold_numeric_value") is not None
        or bool(row.get("gold_numeric_values"))
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=DEFAULT_GOLDEN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--category", default=None, help="e.g. cross_year")
    ap.add_argument("--no-db", action="store_true", help="do not fetch gold chunk text")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.golden).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    todo = [r for r in rows if not has_reference(r)]
    if args.category:
        todo = [r for r in todo if r.get("category") == args.category]
    print(f"{len(rows)} rows, {len(todo)} need a reference")

    pg = None
    if not args.no_db:
        try:
            from findocgpt.storage.postgres_store import PostgresStore

            pg = PostgresStore()
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: no DB ({exc}); chunk text will be empty")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    missing_total = 0
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "question_id", "category", "company", "fiscal_years", "query",
            "gold_chunk_ids", "gold_chunk_text",
            # ---- fill these by hand ----
            "gold_values",        # numbers as written in the filing, separated by ;  e.g. 394328;383285
            "unit",               # million | billion | thousand | raw   (REQUIRED if gold_values filled)
            "gold_answer_summary",  # optional short factual sentence (text rows)
        ])
        for r in todo:
            ids = r.get("gold_chunk_ids") or []
            text = ""
            if pg and ids:
                recs = pg.get_chunks_by_ids(ids)
                missing = [i for i in ids if i not in recs]
                if missing:
                    missing_total += len(missing)
                    print(f"  {r['question_id']}: gold chunk ids not in DB (stale? remap): {missing}")
                text = "\n\n".join(
                    f"[{i}]\n{recs[i].content[:MAX_CHARS_PER_CHUNK]}" for i in ids if i in recs
                )
            w.writerow([
                r["question_id"], r.get("category"), r.get("company"),
                " ".join(str(y) for y in r.get("fiscal_years") or []),
                r.get("query"), ";".join(ids), text, "", "", "",
            ])
    print(f"wrote {out}  ({missing_total} stale gold chunk ids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())