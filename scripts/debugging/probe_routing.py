"""
scripts/probe_routing.py   (zero LLM calls)

Usage:
  python scripts/probe_routing.py docs/e2e_v6.jsonl
  python scripts/probe_routing.py docs/e2e_v6.jsonl docs/e2e_v5.jsonl

Reads decomposer output from trace_steps in saved e2e records and flags
rows where a numeric query got a concept that probably doesn't match.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

GOLDEN = Path("data/eval_sets/golden_qa.v4.jsonl")
TYPE_RE = re.compile(r"type=(\w+)")
CONCEPT_RE = re.compile(r"concept=([^\s]+)")


def load_jsonl(p: Path) -> list[dict]:
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def decomposer_fields(rec: dict) -> tuple[str | None, str | None]:
    for step in rec.get("trace_steps") or []:
        name, summary = step[0], step[1]
        if name == "query_decomposer":
            t = TYPE_RE.search(summary)
            c = CONCEPT_RE.search(summary)
            return (t.group(1) if t else None, c.group(1) if c else None)
    return None, None


def main() -> None:
    gold = {r["question_id"]: r for r in load_jsonl(GOLDEN)}
    for path in sys.argv[1:]:
        latest = {}
        for rec in load_jsonl(Path(path)):
            if rec.get("_meta"):
                continue
            latest[rec["question_id"]] = rec

        print(f"\n===== {path} ({len(latest)} records) =====")
        print(f"{'qid':<9}{'category':<20}{'type':<9}{'concept':<14}{'xbrl':<6}{'answer_ok':<10}{'stage':<18}query")
        flags = []
        for qid, rec in sorted(latest.items()):
            g = gold.get(qid, {})
            t, c = decomposer_fields(rec)
            xbrl = "yes" if rec.get("xbrl_cited") else "no"
            print(
                f"{qid:<9}{str(rec.get('category')):<20}{str(t):<9}{str(c):<14}"
                f"{xbrl:<6}{str(rec.get('answer_ok')):<10}{str(rec.get('failure_stage')):<18}"
                f"{rec['query'][:60]}"
            )
            # flag 1: numeric concept on a non-numeric_clean row (segment risk)
            if t == "numeric" and c not in (None, "None") and g.get("category") != "numeric_clean":
                flags.append((qid, "concept on non-numeric_clean row", c))
            # flag 2: numeric_clean row where concept differs from gold concept
            if g.get("category") == "numeric_clean" and g.get("concept") not in (None, "unsupported"):
                if c != g.get("concept"):
                    flags.append((qid, f"concept mismatch gold={g.get('concept')}", c))

        print("\n--- decomposer type by category ---")
        by = Counter((rec.get("category"), decomposer_fields(rec)[0]) for rec in latest.values())
        for (cat, t), n in sorted(by.items(), key=lambda x: str(x)):
            print(f"  {str(cat):<20}{str(t):<10}{n}")

        print(f"\n--- FLAGS ({len(flags)}) ---")
        for f in flags:
            print(" ", f)


if __name__ == "__main__":
    main()