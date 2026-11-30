"""
scripts/sample_golden.py

Usage:
  python scripts/sample_golden.py
  python scripts/sample_golden.py --per-cat 2 --seed 7
  python scripts/sample_golden.py --e2e docs/e2e_v6.jsonl
  python scripts/sample_golden.py --check-ids          # needs Postgres up

Prints:
  1. rows per category
  2. field coverage per category (what gold data exists)
  3. N sample rows per category (long strings trimmed)
  4. --e2e:     per category, observed query_type and failure_stage
  5. --check-ids: gold chunk ids missing from Postgres, per category
"""
from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COVERAGE_FIELDS = (
    "gold_chunk_ids",
    "gold_alt_chunk_ids",
    "gold_numeric_value",
    "gold_numeric_values",
    "gold_answer_summary",
    "gold_status",
    "concept",
    "expect_query_type",
    "expected_behavior",
    "review_note",
)


def trim(v, n=200):
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "..."
    if isinstance(v, list) and len(v) > 4:
        return [trim(x, n) for x in v[:4]] + [f"... +{len(v) - 4} more"]
    return v


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def has(row: dict, key: str) -> bool:
    v = row.get(key)
    return v not in (None, "", [], {})


def latest_e2e(path: Path) -> dict[str, dict]:
    latest = {}
    for rec in load_jsonl(path):
        if rec.get("_meta"):
            continue
        latest[rec["question_id"]] = rec
    return latest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/eval_sets/golden_qa.v4.jsonl")
    ap.add_argument("--per-cat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--e2e", default=None, help="e2e results jsonl, e.g. docs/e2e_v6.jsonl")
    ap.add_argument("--check-ids", action="store_true", help="verify gold ids exist in Postgres")
    a = ap.parse_args()

    rows = load_jsonl(Path(a.golden))
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category"))].append(r)

    print(f"=== {len(rows)} rows, {len(by_cat)} categories ===")
    for cat, rs in sorted(by_cat.items()):
        print(f"  {cat:<22s} {len(rs)}")

    print("\n=== field coverage (rows with non-empty field / rows) ===")
    for cat, rs in sorted(by_cat.items()):
        cov = {f: sum(has(r, f) for r in rs) for f in COVERAGE_FIELDS}
        cov = {f: c for f, c in cov.items() if c}
        print(f"  {cat:<22s} n={len(rs)}  {cov}")

    all_keys = Counter(k for r in rows for k in r)
    print("\n=== all keys seen (key: row count) ===")
    print(" ", dict(all_keys.most_common()))

    rng = random.Random(a.seed)
    print(f"\n=== samples ({a.per_cat} per category, seed={a.seed}) ===")
    for cat, rs in sorted(by_cat.items()):
        for r in rng.sample(rs, min(a.per_cat, len(rs))):
            print(f"\n--- {cat} / {r.get('question_id')} ---")
            print(json.dumps({k: trim(v) for k, v in r.items()}, indent=2, ensure_ascii=False))

    if a.e2e:
        e2e = latest_e2e(Path(a.e2e))
        print(f"\n=== e2e: {a.e2e} ({len(e2e)} records) ===")
        for cat, rs in sorted(by_cat.items()):
            recs = [e2e[r["question_id"]] for r in rs if r["question_id"] in e2e]
            if not recs:
                continue
            print(f"\n  {cat} (n={len(recs)})")
            print("    query_type    :", dict(Counter(x.get("query_type") for x in recs)))
            print("    expect_type   :", dict(Counter(x.get("expect_query_type") for x in recs)))
            print("    failure_stage :", dict(Counter(x.get("failure_stage") for x in recs)))
            print("    strict_pass   :", sum(bool(x.get("strict_pass")) for x in recs))

    if a.check_ids:
        from findocgpt.storage.postgres_store import PostgresStore

        pg = PostgresStore()
        print("\n=== gold ids missing from Postgres ===")
        for cat, rs in sorted(by_cat.items()):
            ids = sorted({c for r in rs for c in (r.get("gold_chunk_ids") or [])})
            found: set[str] = set()
            for i in range(0, len(ids), 200):
                found |= set(pg.get_chunks_by_ids(ids[i : i + 200]).keys())
            missing = [c for c in ids if c not in found]
            print(f"  {cat:<22s} {len(missing)}/{len(ids)} missing  {missing[:3]}")


if __name__ == "__main__":
    main()