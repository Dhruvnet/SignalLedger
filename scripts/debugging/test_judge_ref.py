import json, sys
sys.path.insert(0, "scripts")
import judge

judge._call = lambda p: (
    print(p.split("EVIDENCE")[0])
    or {"claims": [], "correctness": 5, "completeness": 5, "relevance": 5, "reason": "stub"}
)

L = {}
for l in open("docs/e2e_results_v6.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if not r.get("_meta"):
            L[r["question_id"]] = r
G = {}
for l in open("data/eval_sets/golden_qa.v6.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        G[r["question_id"]] = r

for qid in ("g2_013", "g2_091"):
    print("=" * 30, qid)
    print("RESULT:", judge.judge_one(G[qid], L[qid]))