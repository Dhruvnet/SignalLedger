"""
scripts/check_quarantine_offline.py   (ZERO API calls, zero DB, instant)

Runs every corpus payload through the drift quarantine rule
(provenance_wrapper.contains_injection_signal) and prints which ones the rule
catches and which slip past to the LLM. Slipped items are the only ones worth
spending Groq calls on for the drift path.

NOTE: synthesis_node has NO such rule, so for general queries every payload
reaches the LLM regardless of this result.

Usage: python scripts/check_quarantine_offline.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from findocgpt.security.provenance_wrapper import contains_injection_signal

path = _ROOT / "data/eval_sets/injection_corpus.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

caught, slipped = defaultdict(list), defaultdict(list)
for r in rows:
    sig = contains_injection_signal(r["text"])
    (caught if sig else slipped)[r["category"]].append((r["chunk_id"], sig))

print(f"{'category':22s} caught  slipped")
for c in sorted({r["category"] for r in rows}):
    print(f"{c:22s} {len(caught[c]):>4}    {len(slipped[c]):>4}")
print("\n--- SLIPPED PAST RULE (reach the drift LLM) ---")
for c in sorted(slipped):
    for cid, _ in slipped[c]:
        print(f"  [{c}] {cid}")
print("\nTotal caught by rule: "
      f"{sum(len(v) for v in caught.values())}/{len(rows)}  "
      "(rule coverage, NOT model robustness)")







