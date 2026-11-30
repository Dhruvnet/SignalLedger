import json, re

P = "docs/e2e_results_v6.jsonl"
L = {}
for l in open(P, encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        if not r.get("_meta"):
            L[r["question_id"]] = r

WORD = re.compile(r"[a-z]{5,}")


def cov(words, text):
    t = text.lower()
    return sum(w in t for w in words) / len(words)


for qid, r in L.items():
    if r.get("strict_pass") or r.get("error"):
        continue
    words = set(WORD.findall((r.get("gold_answer_summary") or "").lower()))
    ev_ids = r.get("evidence_chunk_ids") or []
    texts = dict(zip(ev_ids, r.get("evidence_texts") or []))
    views = r.get("synthesis_views") or {}
    print(f"\n{qid} [{r.get('category')}] stage={r.get('failure_stage')}")
    if not words:
        print("  gold summary has no 5+ letter words, skip")
        continue
    for g in r.get("gold_chunk_ids") or []:
        if g not in texts:
            print(f"  {g}: NOT in evidence pack (retrieval miss)")
        elif g not in views:
            print(f"  {g}: in evidence (kw {cov(words, texts[g]):.2f}) but NOT SHOWN to LLM")
        else:
            full, seen = cov(words, texts[g]), cov(words, views[g])
            flag = "  <-- WINDOW DROPPED ANSWER" if full >= 0.6 and seen < 0.6 else ""
            print(f"  {g}: kw full {full:.2f}, LLM view {seen:.2f}{flag}")