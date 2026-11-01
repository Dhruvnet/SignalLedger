"""
scripts/apply_labels.py

Merge a hand-filled label sheet into a NEW golden file. Never overwrites the
input golden file.

Sheet columns used: question_id, gold_values, unit, gold_answer_summary.
  gold_values : numbers separated by ';'  (commas inside a number are fine)
  unit        : million | billion | thousand | raw   (required with gold_values)

Writes gold_numeric_values (list of raw numbers) + gold_answer_summary, and sets
labeled_by="human_v5". Pass the output to run_e2e_eval.py with --golden.

Usage (repo root):
  python scripts/apply_labels.py --sheet docs/label_sheet_v5.csv \
      --golden data/eval_sets/golden_qa.v4.jsonl \
      --out data/eval_sets/golden_qa.v5.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MULT = {"raw": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9}


def parse_values(cell: str, unit: str, qid: str) -> list[float]:
    unit = (unit or "").strip().lower()
    if unit not in MULT:
        raise ValueError(f"{qid}: unit must be one of {sorted(MULT)}, got {unit!r}")
    out = []
    for part in cell.split(";"):
        part = part.strip().replace(",", "").replace("$", "")
        if not part:
            continue
        try:
            out.append(float(part) * MULT[unit])
        except ValueError as exc:
            raise ValueError(f"{qid}: cannot parse number {part!r}") from exc
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--golden", default="data/eval_sets/golden_qa.v4.jsonl")
    ap.add_argument("--out", default="data/eval_sets/golden_qa.v5.jsonl")
    args = ap.parse_args()

    if Path(args.out).resolve() == Path(args.golden).resolve():
        raise SystemExit("refusing to overwrite the input golden file")

    labels: dict[str, dict] = {}
    with open(args.sheet, newline="", encoding="utf-8-sig") as f:
        for rec in csv.DictReader(f):
            qid = rec["question_id"].strip()
            vals = (rec.get("gold_values") or "").strip()
            summ = (rec.get("gold_answer_summary") or "").strip()
            if not vals and not summ:
                continue
            labels[qid] = {
                "values": parse_values(vals, rec.get("unit", ""), qid) if vals else [],
                "summary": summ,
            }

    rows = [
        json.loads(line)
        for line in Path(args.golden).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    known = {r["question_id"] for r in rows}
    unknown = sorted(set(labels) - known)
    if unknown:
        raise SystemExit(f"sheet has ids not in golden file: {unknown}")

    applied = 0
    for r in rows:
        lab = labels.get(r["question_id"])
        if not lab:
            continue
        if lab["values"]:
            r["gold_numeric_values"] = lab["values"]
        if lab["summary"]:
            r["gold_answer_summary"] = lab["summary"]
        r["labeled_by"] = "human_v5"
        applied += 1

    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    still = sum(
        1 for r in rows
        if not ((r.get("gold_answer_summary") or "").strip()
                or r.get("gold_numeric_value") is not None
                or r.get("gold_numeric_values"))
    )
    print(f"applied {applied} labels -> {args.out}; {still} rows still ungradable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())