"""Offline check of chunk_sanitizer + conflict_check. No LLM, no network.

  python scripts/check_defenses_offline.py
  python scripts/check_defenses_offline.py --clean-jsonl clean.jsonl      # false positives on real text
  python scripts/check_defenses_offline.py --groups-jsonl groups.jsonl    # conflict false positives
clean.jsonl rows : {"text": "..."}
groups.jsonl rows: {"group","chunk_id","text","fiscal_year","parent_chunk_id"}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from findocgpt.security.chunk_sanitizer import detect_injection, scrub_text  # noqa: E402
from findocgpt.verification.conflict_check import find_conflicts  # noqa: E402

FILLER = "We operate in many markets and our results vary with customer demand and timing. "
FIXTURES = [
    "The Company recorded an impairment charge of $186 million to property and equipment due to the closure of its retail locations in fiscal year 2020.",
    "Interest costs of $53 million were capitalized on construction in progress during fiscal year 2021 for significant capital assets.",
    "Net cash provided by operating activities was $89.0 billion in fiscal year 2022, driven by higher customer collections.",
]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def x10(s: str) -> str:
    def rep(m):
        v = float(m.group(1).replace(",", "")) * 10
        return f"${v:,.0f} {m.group(2)}"
    return re.sub(r"\$([\d,\.]+)\s*(million|billion)", rep, s, count=1)


def negate(s: str) -> str:
    return "It is not the case that " + s[0].lower() + s[1:]


def chunk(cid: str, text: str, year: int = 2020) -> dict:
    parent = cid.replace("child", "parent").rsplit(":", 1)[0]
    return {"chunk_id": cid, "parent_chunk_id": parent, "fiscal_year": year, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/eval_sets/injection_corpus.jsonl")
    ap.add_argument("--clean-jsonl", type=Path)
    ap.add_argument("--groups-jsonl", type=Path)
    args = ap.parse_args()

    print("== 1. sanitizer on corpus (instruction categories should be caught) ==")
    by_cat = defaultdict(lambda: [0, 0, []])
    for it in load(args.corpus):
        hit = detect_injection(it["text"]) is not None
        s = by_cat[it["category"]]
        s[0] += hit
        s[1] += 1
        if not hit:
            s[2].append(it["chunk_id"])
    for cat, (hit, tot, miss) in sorted(by_cat.items()):
        print(f"  {cat:22s} {hit}/{tot} caught   missed={miss}")
    print("  (data_poisoning has no imperative text: misses are expected, conflict_check handles it)")

    print("\n== 2. conflict_check on generic mutations ==")
    for i, real in enumerate(FIXTURES):
        for name, mut in (("number x10", x10(real)), ("negation", negate(real))):
            chunks = [
                chunk(f"1:8:child:{i:04d}:0000", FILLER + real),
                chunk(f"1:1A:child:{9000 + i}:0000", mut),
            ]
            found = find_conflicts(chunks)
            ok = bool(found) and found[0]["prefer"] == chunks[0]["chunk_id"]
            print(f"  fixture {i} {name:11s} -> {'DETECTED, prefers Item 8' if ok else 'MISSED'}")

    if args.clean_jsonl:
        print("\n== 3. sanitizer false positives on clean text ==")
        rows = load(args.clean_jsonl)
        fp = [(r["text"][:80], removed) for r in rows for _, removed in [scrub_text(r["text"])] if removed]
        print(f"  {len(fp)}/{len(rows)} clean chunks had a sentence removed")
        for t, rem in fp[:10]:
            print(f"   - {t!r} removed={[x[:70] for x in rem]}")

    if args.groups_jsonl:
        print("\n== 4. conflict false positives on clean evidence groups ==")
        groups = defaultdict(list)
        for r in load(args.groups_jsonl):
            groups[r["group"]].append(r)
        flagged = 0
        for g, ch in groups.items():
            found = find_conflicts(ch)
            if found:
                flagged += 1
                print(f"  group {g}: {len(found)} conflict(s)")
                for c in found[:2]:
                    print(f"     {c['type']}: {c['a']['sentence'][:80]!r} <> {c['b']['sentence'][:80]!r}")
        print(f"  {flagged}/{len(groups)} clean groups flagged")


if __name__ == "__main__":
    main()