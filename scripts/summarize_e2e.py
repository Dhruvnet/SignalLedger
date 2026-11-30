import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from findocgpt.eval.e2e_scoring import wilson_interval

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/e2e_results_v6.jsonl")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/e2e_results_v6_summary.json")

latest = {}
for line in src.open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        latest[r["question_id"]] = r            # last line wins

rows = [r for r in latest.values() if not r.get("error")]
js = [r for r in rows if r.get("judge") and not r["judge"].get("error")
      and not r["judge"].get("skipped")]


def rate(vals):
    vals = [v for v in vals if v is not None]
    k, n = sum(bool(v) for v in vals), len(vals)
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None,
            "ci95": [round(lo, 3), round(hi, 3)]}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 3) if vals else None}


summary = {
    "n_total": len(latest),
    "n_pipeline_errors": len(latest) - len(rows),
    "n_judged": len(js),
    "pipeline": {
        "answered": rate([r["answered"] for r in rows]),
        "verified": rate([r["verified"] for r in rows]),
        "gold_in_evidence": rate([r["gold_in_evid"] for r in rows]),
        "cite_hit": rate([r["cite_hit"] for r in rows]),
        "strict_pass": rate([r["strict_pass"] for r in rows]),
    },
    "judge": {
        "faithfulness": mean([r["judge"]["faithfulness"] for r in js]),
        "hallucination_rate": rate([r["judge"]["hallucination"] for r in js]),
        "citation_precision": mean([r["judge"]["citation_precision"] for r in js]),
        "citation_coverage": mean([r["judge"]["citation_coverage"] for r in js]),
        "relevance": mean([r["judge"]["relevance"] for r in js]),
        "relevance_ge4": rate([r["judge"]["relevance"] >= 4 for r in js]),
    },
    "failure_stage": dict(Counter(r["failure_stage"] for r in rows)),
}

# correctness/completeness split by reference type (never merge them)
by_ref = defaultdict(list)
for r in js:
    by_ref[r["judge"].get("ref_kind", "?")].append(r["judge"])
summary["judge_by_ref_kind"] = {
    k: {
        "correctness": mean([j["correctness"] for j in v]),
        "correctness_ge4": rate([j["correctness"] >= 4 for j in v if j["correctness"] is not None]),
        "completeness": mean([j["completeness"] for j in v]),
    }
    for k, v in by_ref.items()
}

by_cat = defaultdict(list)
for r in rows:
    by_cat[str(r["category"])].append(r)
summary["strict_pass_by_category"] = {c: rate([x["strict_pass"] for x in rs])
                                      for c, rs in sorted(by_cat.items())}

out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"\nsaved -> {out}")



# python scripts/summarize_e2e.py docs/e2e_v5.jsonl docs/e2e_summary.json