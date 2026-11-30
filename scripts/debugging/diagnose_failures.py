import json
from pathlib import Path
from collections import Counter

SOURCE = Path("docs/e2e_results_v6.jsonl")
OUTPUT = Path("docs/debugging/eval_diagnosis.txt")


def ids(x):
    """Normalize a list of chunk ids / citation dicts / strings into a set of strings."""
    if not x:
        return set()
    if not isinstance(x, (list, tuple, set)):
        x = [x]
    out = set()
    for item in x:
        if isinstance(item, dict):
            item = item.get("chunk_id") or item.get("id") or item.get("doc_id") or json.dumps(item, sort_keys=True)
        out.add(str(item))
    return out


def trunc(s, n=300):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + "..."


raw = [json.loads(l) for l in SOURCE.open(encoding="utf-8") if l.strip()]
print(f"raw lines: {len(raw)}")
records = list({r["question_id"]: r for r in raw}.values())  # last wins
N = len(records)
lines = []


def out(s=""):
    lines.append(s)


# ---------- 1. Re-score over ALL N (errors/refusals count as failures) ----------
passed = sum(1 for r in records if r.get("strict_pass") is True)
errors = [r for r in records if r.get("error")]
out(f"ALL-N strict pass: {passed}/{N} = {passed / N:.1%}")
out(f"Records with error: {len(errors)}")
out("Failure stage counts: " + str(Counter(r.get("failure_stage") or "pass" for r in records)))

by_cat = {}
for r in records:
    c = by_cat.setdefault(r.get("category", "?"), [0, 0])
    c[1] += 1
    c[0] += r.get("strict_pass") is True
out("\nBy category (all-N):")
for cat, (k, n) in sorted(by_cat.items()):
    out(f"  {cat}: {k}/{n}")

# ---------- 2. Per-failure diagnosis ----------
failed = [r for r in records if r.get("strict_pass") is not True]
out(f"\n{'=' * 90}\nFAILED RECORDS: {len(failed)}\n{'=' * 90}")

flags = Counter()
for r in failed:
    gold = ids(r.get("gold_chunk_ids"))
    evid = ids(r.get("evidence_chunk_ids"))
    cites = ids(r.get("citations"))

    gold_missing_from_evid = gold - evid
    gold_not_cited = gold - cites
    cited_not_gold = cites - gold
    cited_in_evid_not_gold = cited_not_gold & evid

    out(f"\n--- {r.get('question_id')} | {r.get('category')} | stage={r.get('failure_stage')}")
    out(f"Q: {trunc(r.get('query'), 200)}")
    out(f"answered={r.get('answered')} verified={r.get('verified')} gold_in_evid={r.get('gold_in_evid')} "
        f"evid_cov={r.get('gold_evid_coverage')} cite_hit={r.get('cite_hit')} cite_cov={r.get('cite_coverage')}")
    out(f"gold={len(gold)} evid={len(evid)} cites={len(cites)}")
    out(f"  gold NOT in evidence : {sorted(gold_missing_from_evid)}")
    out(f"  gold NOT cited       : {sorted(gold_not_cited)}")
    out(f"  cited but not gold   : {sorted(cited_not_gold)}")

    # Diagnosis flags
    if r.get("error"):
        flags["pipeline_error"] += 1
        out(f"  >> ERROR [{r.get('error_type')}]: {trunc(r.get('error'), 400)}")
    elif not r.get("answered"):
        flags["refusal"] += 1
        out(f"  >> REFUSAL. gold_in_evid={r.get('gold_in_evid')} (True = evidence present, model/prompt/verifier refused)")
        out(f"     answer: {trunc(r.get('answer'))}")
        out(f"     verification_report: {trunc(r.get('verification_report'), 500)}")
        out(f"     unverified_markers: {trunc(r.get('unverified_markers'), 200)}")
    elif len(gold) > 1 and r.get("gold_in_evid") and gold_missing_from_evid:
        flags["multi_gold_partial_retrieval"] += 1
        out("  >> gold_in_evid=True but not ALL gold chunks retrieved: metric only checks ANY gold, not ALL")
    elif cited_in_evid_not_gold and not (gold & cites):
        flags["alt_source_candidate"] = flags.get("alt_source_candidate", 0) + 1
        out("  >> Cited chunks are in evidence but not in gold. Check answer_ok; if correct, add as alt gold.")
        out(f"     answer_ok={r.get('answer_ok')}")
    elif gold_missing_from_evid and not evid & gold:
        flags["retrieval_miss"] += 1
        out("  >> RETRIEVAL MISS: no gold chunk in evidence")
    elif gold & cites:
        flags["gold_cited_but_still_failed"] += 1
        out("  >> Gold retrieved AND cited, yet strict_pass false. Scorer/judge issue.")
        out(f"     answer_ok={r.get('answer_ok')} verified={r.get('verified')}")
        out(f"     judge: {trunc(r.get('judge'), 600)}")
        out(f"     gold_answer_summary: {trunc(r.get('gold_answer_summary'), 400)}")
        out(f"     answer: {trunc(r.get('answer'), 600)}")
    else:
        flags["citation_miss"] += 1
        out("  >> Gold retrieved but not cited")
    if r.get("partial_result"):
        out(f"  partial_result: {r.get('partial_result_reason')}")

out(f"\n{'=' * 90}\nDIAGNOSIS SUMMARY\n{'=' * 90}")
for k, v in flags.most_common():
    out(f"  {k}: {v}")

# ---------- 3. Cross-year metric sanity check ----------
out("\nCross-year gold_in_evid vs coverage (all records):")
for r in records:
    if r.get("category") == "cross_year":
        out(f"  {r.get('question_id')}: gold_in_evid={r.get('gold_in_evid')} "
            f"evid_cov={r.get('gold_evid_coverage')} cite_cov={r.get('cite_coverage')} "
            f"n_gold={len(ids(r.get('gold_chunk_ids')))} strict={r.get('strict_pass')}")

OUTPUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:8]))
print(f"\nFull diagnosis saved to {OUTPUT}")
print("Flags:", dict(flags))