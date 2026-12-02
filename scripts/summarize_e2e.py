import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from findocgpt.eval.e2e_scoring import wilson_interval, latency_summary

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/e2e_results_FINAL_v2.jsonl")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/e2e_results_summary_FINAL_v2.json")

latest = {}
for line in src.open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("_meta"):
            continue
        latest[r["question_id"]] = r  # last line wins

rows = [r for r in latest.values() if not r.get("error")]
js = [
    r
    for r in rows
    if r.get("judge") and not r["judge"].get("error") and not r["judge"].get("skipped")
]


def rate(vals):
    vals = [v for v in vals if v is not None]
    k, n = sum(bool(v) for v in vals), len(vals)
    lo, hi = wilson_interval(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 3) if n else None,
        "ci95": [round(lo, 3), round(hi, 3)],
    }


def mean(vals):
    vals = [v for v in vals if v is not None]
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 3) if vals else None}


# USD per 1M tokens. Fill from groq.com/pricing before trusting cost.
PRICE = {
    "openai/gpt-oss-120b": {"in": 0.15, "out": 0.60},
    "openai/gpt-oss-20b": {"in": 0.075, "out": 0.30},
}


def tok(r, key):
    u = r.get("usage")
    return sum(v[key] for v in u.values()) if u else None


def row_cost(r):
    u = r.get("usage")
    if not u:
        return None
    total = 0.0
    for m, v in u.items():
        p = PRICE.get(m, {})
        if p.get("in") is None or p.get("out") is None:
            return None
        total += v["prompt"] * p["in"] / 1e6 + v["completion"] * p["out"] / 1e6
    return total


summary = {
    "source_file": str(src),
    "n_total": len(latest),
    "n_pipeline_errors": len(latest) - len(rows),
    "n_judged": len(js),
    "pipeline": {
        "answered": rate([r["answered"] for r in rows]),
        "verified": rate([r["verified"] for r in rows]),
        "gold_in_evidence": rate([r["gold_in_evid"] for r in rows]),
        "cite_hit": rate([r["cite_hit"] for r in rows]),
        "gold_all_in_evidence": rate(
            [
                (
                    None
                    if r.get("gold_evid_coverage") is None
                    else r["gold_evid_coverage"] == 1.0
                )
                for r in rows
            ]
        ),
        "cite_all_gold": rate(
            [
                None if r.get("cite_coverage") is None else r["cite_coverage"] == 1.0
                for r in rows
            ]
        ),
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
    "latency_s": latency_summary([r.get("secs") for r in rows]),
    "latency_mean_s": mean([r.get("secs") for r in rows]),
    "tokens_per_query": {
        "prompt": mean([tok(r, "prompt") for r in rows]),
        "completion": mean([tok(r, "completion") for r in rows]),
        "llm_calls": mean([tok(r, "calls") for r in rows]),
    },
    "cost_usd_per_query": mean([row_cost(r) for r in rows]),
}

# correctness/completeness split by reference type (never merge them)
by_ref = defaultdict(list)
for r in js:
    by_ref[r["judge"].get("ref_kind", "?")].append(r["judge"])
summary["judge_by_ref_kind"] = {
    k: {
        "correctness": mean([j["correctness"] for j in v]),
        "correctness_ge4": rate(
            [j["correctness"] >= 4 for j in v if j["correctness"] is not None]
        ),
        "completeness": mean([j["completeness"] for j in v]),
    }
    for k, v in by_ref.items()
}

by_cat = defaultdict(list)
for r in rows:
    by_cat[str(r["category"])].append(r)
summary["strict_pass_by_category"] = {
    c: rate([x["strict_pass"] for x in rs]) for c, rs in sorted(by_cat.items())
}
by_qt = defaultdict(list)
for r in rows:
    by_qt[str(r.get("query_type"))].append(r)
summary["by_query_type"] = {
    q: {
        "latency_s": latency_summary([x.get("secs") for x in rs]),
        "tokens_prompt": mean([tok(x, "prompt") for x in rs]),
        "tokens_completion": mean([tok(x, "completion") for x in rs]),
        "cost_usd": mean([row_cost(x) for x in rs]),
    }
    for q, rs in sorted(by_qt.items())
}
_costs = [c for c in (row_cost(r) for r in rows) if c is not None]
cost_line = None
if _costs:
    _avg = sum(_costs) / len(_costs)
    summary["cost_usd_per_query"] = {
        "n": len(_costs),
        "mean": round(_avg, 5),  # 5 decimals: 3 rounds $0.0016 up to 0.002
        "per_1000_queries": round(_avg * 1000, 2),
    }
    _models = {m for r in rows if r.get("usage") for m in r["usage"]}
    _p_in = summary["tokens_per_query"]["prompt"]["mean"]
    _p_out = summary["tokens_per_query"]["completion"]["mean"]
    if len(_models) == 1 and _p_in is not None and _p_out is not None:
        _pr = PRICE[next(iter(_models))]
        cost_line = (
            f"{_p_in:,.0f} x ${_pr['in']}/1M + {_p_out:,.0f} x ${_pr['out']}/1M "
            f"= ${_avg:.4f} per query (~${_avg * 1000:.2f} per 1,000 queries)"
        )
    else:  # several models: a single formula would be wrong
        cost_line = (
            f"${_avg:.4f} per query (~${_avg * 1000:.2f} per 1,000 queries), "
            f"models: {sorted(_models)}"
        )
    summary["cost_formula"] = cost_line

out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"\nsaved -> {out}")
if cost_line:
    print("COST:", cost_line)


# python scripts/summarize_e2e.py docs/e2e_v5.jsonl docs/e2e_summary.json
