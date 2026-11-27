# scripts/debugging/dump_cite_misses.py
import json
G = {}
for l in open("data/eval_sets/golden_qa.v5.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); G[r["question_id"]] = r
latest = {}
for l in open("docs/e2e_dev_v5.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if not r.get("_meta"):
            latest[r["question_id"]] = r
want = {"citation", "citation_alt_ok", "wrong_answer", "retrieval", "unverified"}
out = []
for q, r in latest.items():
    if r["failure_stage"] not in want:
        continue
    g = G[q]
    ev = dict(zip(r["evidence_chunk_ids"], r["evidence_texts"]))
    ref = g.get("gold_answer_summary") or g.get("gold_numeric_values") or g.get("gold_numeric_value")
    out.append(f"=== {q} [{r['failure_stage']}] {r['company']}\nQ: {r['query']}\n"
               f"GOLD ids: {r['gold_chunk_ids']}\nGOLD ref: {ref}\n"
               f"CITED: {r['citations']}\nANSWER: {(r['answer'] or '')[:500]}")
    for c in r["citations"][:2]:
        out.append(f"  cited text[{c}]: {ev.get(c, '<not in evidence pack>')[:300]!r}")
    out.append("")
open("docs/dev_v5_review.txt", "w", encoding="utf-8").write("\n".join(out))
print("wrote docs/dev_v5_review.txt,", sum(o.startswith("===") for o in out), "rows")