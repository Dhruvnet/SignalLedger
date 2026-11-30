import json, sys

qid = sys.argv[1]
latest = {}
for l in open("docs/e2e_results_v6.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if not r.get("_meta"):
            latest[r["question_id"]] = r
r = latest[qid]
for k in ("query", "gold_answer_summary", "answer", "answer_ok", "failure_stage", "judge"):
    print(f"--- {k}\n{r.get(k)}\n")