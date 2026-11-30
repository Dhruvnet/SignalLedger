import json
from pathlib import Path

P = Path("docs/e2e_results_v6.jsonl")
latest = {}
for l in P.open(encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if not r.get("_meta"):
            latest[r["question_id"]] = r

n = 0
with P.open("a", encoding="utf-8") as f:
    for r in latest.values():
        j = r.get("judge") or {}
        if (j.get("ref_kind") == "hand-labeled"
                and r.get("gold_numeric_value") is None
                and r.get("gold_answer_summary")):
            r["judge"] = None
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
print("cleared", n)