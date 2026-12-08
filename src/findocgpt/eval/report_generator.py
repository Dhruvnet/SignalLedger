# final draft with removed oracel 
"""
Deterministic Markdown report for retrieval ablation (no timestamps ->
identical inputs give identical file, diffable in git).

Inputs
  results      list[AblationResult]; FIRST must be naive_baseline
  cis          {row_name: {metric: ConfidenceInterval}}
  comparisons  {metric: {(baseline, treatment): PairedTestResult}}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from findocgpt.eval.ablation_runner import AblationResult
from findocgpt.eval.significance import ConfidenceInterval, PairedTestResult

ALPHA = 0.05
MIN_N_OVERALL = 100

# metric label -> how to pull per-question values from an AblationResult
METRICS: dict[str, str] = {
    "P@5": "precision_at_5",
    "R@5": "recall_at_5",
    "MRR": "mrr",
}


def values(r: AblationResult, metric: str) -> list[float]:
    if metric == "P@5":
        return list(r.precision_at_5_values)
    attr = METRICS[metric]
    return [getattr(e.metrics, attr) for e in r.evaluations]


def mean(r: AblationResult, metric: str) -> float:
    v = values(r, metric)
    return sum(v) / len(v) if v else 0.0


def holm_adjust(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni. Many pairwise tests at 0.05 -> false 'significant'
    way too often without this."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    sep = ["---"] + ["---:"] * (len(headers) - 1)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def _ci(ci: Optional[ConfidenceInterval]) -> str:
    return "n/a" if ci is None else f"{ci.mean:.3f} [{ci.lower:.3f}, {ci.upper:.3f}]"


def _ablation_table(rows_in: list[AblationResult], base: AblationResult) -> list[str]:
    best = {m: max(mean(r, m) for r in rows_in) for m in METRICS}
    headers = ["stage", *METRICS, "ΔMRR vs naive", "ΔR@5 vs naive"]
    rows = []
    for r in rows_in:
        cells = [f"`{r.name}`"]
        for m in METRICS:
            v = f"{mean(r, m):.3f}"
            cells.append(f"**{v}**" if mean(r, m) == best[m] and len(rows_in) > 1 else v)
        if r is base:
            cells += ["-", "-"]
        else:
            cells += [f"{mean(r, 'MRR') - mean(base, 'MRR'):+.3f}",
                      f"{mean(r, 'R@5') - mean(base, 'R@5'):+.3f}"]
        rows.append(cells)
    return _table(headers, rows)


def generate_ablation_report(
    results: list[AblationResult],
    cis: dict[str, dict[str, ConfidenceInterval]],
    comparisons: dict[str, dict[tuple[str, str], PairedTestResult]],
    output_path: str | Path,
    run_meta: Optional[dict] = None,
    title: str = "Retrieval Ablation Report",
) -> Path:
    if not results or results[0].name != "naive_baseline":
        raise ValueError("naive_baseline must be the first row")
    sizes = {len(r.evaluations) for r in results}
    if len(sizes) != 1:
        raise ValueError(f"rows have different question counts {sizes}")

    n = sizes.pop()
    base = results[0]
    best = max(results[1:], key=lambda r: mean(r, "MRR"), default=base)

    lines = [f"# {title}", ""]
    if run_meta:
        lines += ["```json", json.dumps(run_meta, indent=2, sort_keys=True), "```", ""]

    # ---- TL;DR
    lines += [
        "## TL;DR", "",
        f"- n = {n} questions.",
        f"- Best row by MRR: `{best.name}` "
        f"MRR **{mean(best, 'MRR'):.3f}** vs naive **{mean(base, 'MRR'):.3f}** "
        f"({mean(best, 'MRR') - mean(base, 'MRR'):+.3f}); "
        f"R@5 {mean(best, 'R@5'):.3f} vs {mean(base, 'R@5'):.3f}.",
        "",
    ]

    # ---- ablation table
    lines += ["## 1. Ablation", ""]
    lines += _ablation_table(results, base)

    # ---- CIs
    if cis:
        lines += ["## 2. 95% bootstrap CIs", ""]
        rows = [[f"`{r.name}`", *[_ci(cis.get(r.name, {}).get(m)) for m in METRICS]] for r in results]
        lines += _table(["stage", *METRICS], rows)

    # ---- significance (Holm per metric)
    if comparisons:
        lines += ["## 3. Paired significance (Holm-corrected per metric)", ""]
        rows = []
        for metric in METRICS:
            comp = comparisons.get(metric)
            if not comp:
                continue
            pairs = list(comp)
            adj = holm_adjust([comp[p].p_value for p in pairs])
            for (a, b), p_adj in zip(pairs, adj):
                res = comp[(a, b)]
                if p_adj < ALPHA:
                    verdict = "better" if res.mean_difference > 0 else "WORSE"
                else:
                    verdict = "no evidence of difference"
                rows.append([metric, f"`{a}` → `{b}`", f"{res.mean_difference:+.3f}",
                             f"{res.p_value:.4f}", f"{p_adj:.4f}", verdict])
        lines += _table(["metric", "baseline → treatment", "mean Δ", "p", "p (Holm)", "verdict"], rows)

    # ---- failures: questions where best row got zero recall
    miss = [e for e in best.evaluations if e.metrics.recall_at_5 == 0.0]
    lines += [f"## 4. Retrieval misses (`{best.name}`, R@5 = 0): {len(miss)} of {n}", ""]
    if miss:
        lines += _table(["question"], [[e.question_id] for e in sorted(miss, key=lambda e: e.question_id)[:30]])
        if len(miss) > 30:
            lines += [f"... {len(miss) - 30} more.", ""]
    else:
        lines += ["None.", ""]

    # ---- caveats
    cav = []
    if n < MIN_N_OVERALL:
        cav.append(f"n = {n}. Gaps of few points = noise. Trust only Holm-significant ones.")
    cav.append("Custom metrics must not be presented as RAGAS / DeepEval metrics.")
    lines += ["## Caveats", "", *[f"- {c}" for c in cav], ""]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out