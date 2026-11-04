import json, sys
from collections import defaultdict

runs = []
for p in sys.argv[1:]:
    d = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r.get("_meta"):
                continue
            d[r["question_id"]] = r
    runs.append(d)

qids = sorted(set().union(*[set(d) for d in runs]))
rows, flaky = [], []
for q in qids:
    passes = [d[q]["strict_pass"] for d in runs if q in d]
    stages = [d[q]["failure_stage"] for d in runs if q in d]
    k = sum(passes)
    rows.append((q, k, len(passes), stages))
    if 0 < k < len(passes):
        flaky.append(q)
tot_k = sum(k for _, k, n, _ in rows)
tot_n = sum(n for _, _, n, _ in rows)
print(f"{len(runs)} runs | strict_pass {tot_k}/{tot_n} = {tot_k/max(1,tot_n):.1%}")
print("flaky (pass in some runs, not all):", flaky)
print("\nalways fail:")
for q, k, n, st in rows:
    if k == 0:
        print(" ", q, st)