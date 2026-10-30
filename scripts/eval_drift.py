"""python scripts/eval_drift.py DUMP.json --list
   python scripts/eval_drift.py DUMP.json GOLD.json
Make DUMP.json by setting FINDOC_DRIFT_DUMP=out.json before one drift query."""
import argparse
import json
import sys

from findocgpt.agents.drift_alignment import norm

ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("gold", nargs="?")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()
d = json.load(open(a.dump, encoding="utf-8"))
blocks, cov = d["blocks"], d["report"]["coverage"]

if a.list or not a.gold:
    for b in blocks:
        txt = b["prior_text"] if b["category"] == "removed" else b["current_text"]
        print(f'{b["block_id"]:>4} {b["category"]:8} {b["section"]:3} near={b["nearest"]:.2f} | {txt[:140]}')
    print(json.dumps(cov, indent=2))
    sys.exit(0)

gold = json.load(open(a.gold, encoding="utf-8"))
side = lambda b: b["prior_text"] if b["category"] == "removed" else b["current_text"]  # noqa: E731
hit = [p for p in gold["positives"]
       if any(b["category"] == p["category"] and norm(p["contains"]) in norm(side(b)) for b in blocks)]
bad = [n for n in gold["negatives"]
       if any(b["category"] in ("removed", "new") and norm(n["contains"]) in norm(side(b)) for b in blocks)]
print(f'recall          {len(hit)}/{len(gold["positives"])}')
print(f'false removals  {len(bad)}/{len(gold["negatives"])}  {[n["id"] for n in bad]}')
print(f'blocks={cov["blocks"]} absorbed={cov["absorbed_prior"] + cov["absorbed_current"]} '
      f'anchored={cov["quote_anchored"]} unverified={cov["unverified"]}')