"""
scripts/debugging/remap_gold_chunks.py  -- run AFTER re-ingest + clean reconciliation

Maps each old gold chunk (text from gold_chunk_snapshot.json) to the new chunk
in the same filing (cik + fiscal_year) with the best word-overlap. Writes
golden_qa.remapped.jsonl (does NOT overwrite golden_qa.jsonl). Review the
report, fix UNMATCHED by hand, then replace the original.
"""
from dotenv import load_dotenv

load_dotenv()

import json
import re
from pathlib import Path

from findocgpt.storage.postgres_store import PostgresStore

GOLDEN = Path("data/eval_sets/golden_qa.jsonl")
SNAP = Path("data/eval_sets/gold_chunk_snapshot.json")
OUT = Path("data/eval_sets/golden_qa.remapped.jsonl")
MIN_CONTAINMENT = 0.60  # share of old chunk's distinct words found in the new chunk


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def best_match(old: dict, candidates: list[dict]) -> tuple[str | None, float]:
    old_w = _words(old["content"])
    if not old_w:
        return None, 0.0
    best_id, best_score, best_jac = None, 0.0, 0.0
    for c in candidates:
        if c["chunk_type"] != old["chunk_type"]:
            continue
        new_w = _words(c["content"])
        inter = len(old_w & new_w)
        contain = inter / len(old_w)
        jac = inter / len(old_w | new_w) if (old_w | new_w) else 0.0
        if (contain, jac) > (best_score, best_jac):
            best_id, best_score, best_jac = c["chunk_id"], contain, jac
    return (best_id if best_score >= MIN_CONTAINMENT else None), best_score


def main() -> None:
    snap = json.loads(SNAP.read_text(encoding="utf-8"))
    pg = PostgresStore()

    cache: dict[tuple[str, int], list[dict]] = {}

    def candidates(cik: str, fy: int) -> list[dict]:
        key = (cik, fy)
        if key not in cache:
            with pg._cursor() as cur:
                cur.execute(
                    """SELECT c.chunk_id, c.chunk_type, c.content
                       FROM chunks c JOIN ingested_filings f ON f.id = c.filing_id
                       WHERE f.cik = %s AND f.fiscal_year = %s""",
                    (cik, fy),
                )
                cache[key] = [dict(r) for r in cur.fetchall()]
        return cache[key]

    out_rows, unmatched = [], 0
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        new_ids = []
        for old_id in row.get("gold_chunk_ids") or []:
            old = snap.get(old_id)
            if old is None:
                print(f"{row['question_id']}: {old_id} NOT IN SNAPSHOT (dangling before wipe)")
                unmatched += 1
                continue
            new_id, score = best_match(old, candidates(old["cik"], old["fiscal_year"]))
            if new_id is None:
                print(f"{row['question_id']}: {old_id} UNMATCHED (best containment {score:.2f}) -> fix by hand")
                unmatched += 1
            else:
                tag = "same" if new_id == old_id else "moved"
                print(f"{row['question_id']}: {old_id} -> {new_id} ({tag}, containment {score:.2f})")
                new_ids.append(new_id)
        row["gold_chunk_ids"] = new_ids
        out_rows.append(row)

    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {OUT} | unmatched/dangling labels: {unmatched}")
    print("Rows with empty gold_chunk_ids that are not category=unanswerable will FAIL golden_qa.py validation until fixed.")


if __name__ == "__main__":
    main()