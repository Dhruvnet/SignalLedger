# # """
# # Generate a deterministic Markdown report for Batch 11 evaluation results.
# # Restores DESIGN.md §9.4's naive_baseline guard (dropped in an earlier
# # rewrite): the first row must be naive_baseline, or this refuses to render
# # a partial table silently.
# # """

# # from __future__ import annotations

# # from pathlib import Path

# # from findocgpt.eval.ablation_runner import AblationResult
# # from findocgpt.eval.significance import ConfidenceInterval, PairedTestResult


# # def format_ci(ci: ConfidenceInterval) -> str:
# #     return f"{ci.mean:.4f} [{ci.lower:.4f}, {ci.upper:.4f}]"


# # def generate_ablation_report(
# #     results: list[AblationResult],
# #     precision_cis: dict[str, ConfidenceInterval],
# #     comparisons: dict[tuple[str, str], PairedTestResult],
# #     output_path: str | Path,
# # ) -> Path:
# #     if not results or results[0].name != "naive_baseline":
# #         raise ValueError(
# #             "naive_baseline must be the first row -- DESIGN.md §9.4: "
# #             "'non-negotiable, the number everyone asks for first'"
# #         )

# #     output_path = Path(output_path)

# #     lines = [
# #         "# Batch 11 Evaluation Report",
# #         "",
# #         "## Retrieval Ablation Results",
# #         "",
# #         "| System | Precision@5 | Recall@5 | MRR | Precision@5 95% CI |",
# #         "|---|---:|---:|---|---|",
# #     ]

# #     for result in results:
# #         ci = precision_cis[result.name]
# #         lines.append(
# #             f"| {result.name} | {result.mean_precision_at_5:.4f} | "
# #             f"{result.mean_recall_at_5:.4f} | {result.mean_mrr:.4f} | {format_ci(ci)} |"
# #         )

# #     if comparisons:
# #         lines.extend(
# #             [
# #                 "",
# #                 "## Paired Significance Tests",
# #                 "",
# #                 "| Baseline | Treatment | Mean Δ Precision@5 | p-value | Significant |",
# #                 "|---|---|---:|---:|---|",
# #             ]
# #         )
# #         for (baseline, treatment), result in comparisons.items():
# #             lines.append(
# #                 f"| {baseline} | {treatment} | {result.mean_difference:.4f} | "
# #                 f"{result.p_value:.6f} | {'yes' if result.significant else 'no'} |"
# #             )

# #     lines.extend(
# #         [
# #             "",
# #             "## Metric Labels",
# #             "",
# #             "- Retrieval Precision@5, Recall@5 and MRR are deterministic golden-set metrics.",
# #             "- Numeric verifier PRF is reported separately as a custom judge metric.",
# #             "- Citation accuracy is reported separately as a custom judge metric.",
# #             "- Drift detection precision/recall/F1 is reported separately against labeled ground truth.",
# #             "- Custom judge metrics must not be presented as RAGAS or DeepEval metrics.",
# #             "",
# #         ]
# #     )

# #     output_path.parent.mkdir(parents=True, exist_ok=True)
# #     output_path.write_text("\n".join(lines), encoding="utf-8")

# #     return output_path







                      



# # # """
# # # Deterministic Markdown report (no timestamps -> identical inputs give an
# # # identical file, diffable in git).

# # # Sections:
# # #   TL;DR -> retrieval ablation (+ marginal gains, significance, by category)
# # #         -> end-to-end (behavior, correctness, latency) -> failures -> caveats

# # # Inputs
# # #   ablation      list[AblationResult], FIRST must be naive_baseline, already
# # #                 passed through align_results()
# # #   cis           {stage: {metric: ConfidenceInterval}}
# # #   comparisons   {metric: {(baseline, treatment): PairedTestResult}}
# # #   e2e_records   optional list[dict]; keys read with .get (missing = skipped):
# # #                 question_id, query, category, behavior_score,
# # #                 judge {"verdict": correct|partial|incorrect|judge_error},
# # #                 numeric_ok, gold_all_in_evidence, citation_pass_rate, latency_s
# # #   run_meta      optional run_stamp() dict
# # # """

# # # from __future__ import annotations

# # # import json
# # # from collections import defaultdict
# # # from pathlib import Path
# # # from typing import Optional, Sequence

# # # from findocgpt.eval.ablation_runner import AblationResult
# # # from findocgpt.eval.e2e_scoring import latency_summary, slice_rates, wilson_interval
# # # from findocgpt.eval.metrics import METRIC_KEYS
# # # from findocgpt.eval.significance import ConfidenceInterval, PairedTestResult

# # # ALPHA = 0.05
# # # MIN_N_CATEGORY = 10
# # # MIN_N_OVERALL = 100
# # # ANSWERABLE = {"answered", "false_abstain", "gave_up"}
# # # BAD_BEHAVIOR = {"hallucinated_answer", "false_abstain", "gave_up", "error", "failed_reject"}


# # # # ------------------------------------------------------------------ helpers
# # # def holm_adjust(pvals: Sequence[float]) -> list[float]:
# # #     """Holm-Bonferroni. Without it, 10 pairwise tests at 0.05 hand you a
# # #     false 'significant' ~40% of the time."""
# # #     m = len(pvals)
# # #     order = sorted(range(m), key=lambda i: pvals[i])
# # #     adj = [1.0] * m
# # #     running = 0.0
# # #     for rank, i in enumerate(order):
# # #         running = max(running, (m - rank) * pvals[i])
# # #         adj[i] = min(1.0, running)
# # #     return adj


# # # def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
# # #     sep = ["---"] + ["---:"] * (len(headers) - 1)
# # #     out = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
# # #     out += ["| " + " | ".join(r) + " |" for r in rows]
# # #     return out + [""]


# # # def _rate(k: int, n: int) -> str:
# # #     if not n:
# # #         return "n/a"
# # #     lo, hi = wilson_interval(k, n)
# # #     return f"{k / n:.1%} ({k}/{n}) [{lo:.0%}-{hi:.0%}]"


# # # def _ci(ci: Optional[ConfidenceInterval]) -> str:
# # #     return "n/a" if ci is None else f"{ci.mean:.3f} [{ci.lower:.3f}, {ci.upper:.3f}]"


# # # def _clip(text: str, n: int = 80) -> str:
# # #     text = " ".join((text or "").split()).replace("|", "/")
# # #     return text if len(text) <= n else text[: n - 1] + "..."


# # # # ---------------------------------------------------------------- retrieval
# # # def _ablation(results, cis, comparisons) -> list[str]:
# # #     base = results[0]
# # #     n = len(base.evaluations)
# # #     best = {m: max(r.mean(m) for r in results) for m in METRIC_KEYS}

# # #     lines = [f"## 1. Retrieval ablation  (n = {n} answerable questions)", ""]
# # #     lines += ["Parent-level scoring. Each row adds one component to the row above.", ""]

# # #     rows = []
# # #     for r in results:
# # #         cells = [f"`{r.name}`"]
# # #         for m in METRIC_KEYS:
# # #             v = f"{r.mean(m):.3f}"
# # #             cells.append(f"**{v}**" if r.mean(m) == best[m] and len(results) > 1 else v)
# # #         if r is base:
# # #             cells += ["-", "-"]
# # #         else:
# # #             cells += [
# # #                 f"{r.mean('hit@5') - base.mean('hit@5'):+.3f}",
# # #                 f"{r.mean('mrr') - base.mean('mrr'):+.3f}",
# # #             ]
# # #         rows.append(cells)
# # #     lines += _table(
# # #         ["stage", *METRIC_KEYS, "Δhit@5 vs naive", "ΔMRR vs naive"], rows
# # #     )

# # #     if cis:
# # #         lines += ["### 95% confidence intervals (bootstrap)", ""]
# # #         rows = [
# # #             [f"`{r.name}`", _ci(cis.get(r.name, {}).get("hit@5")), _ci(cis.get(r.name, {}).get("mrr"))]
# # #             for r in results
# # #         ]
# # #         lines += _table(["stage", "hit@5", "MRR"], rows)

# # #     if comparisons:
# # #         lines += ["### Paired significance (Holm-corrected)", ""]
# # #         rows = []
# # #         for metric in sorted(comparisons):
# # #             pairs = sorted(comparisons[metric])
# # #             adj = holm_adjust([comparisons[metric][p].p_value for p in pairs])
# # #             for (a, b), p_adj in zip(pairs, adj):
# # #                 res = comparisons[metric][(a, b)]
# # #                 if p_adj < ALPHA:
# # #                     verdict = "better" if res.mean_difference > 0 else "WORSE"
# # #                 else:
# # #                     verdict = "no evidence of difference"
# # #                 rows.append(
# # #                     [metric, f"`{a}` → `{b}`", f"{res.mean_difference:+.3f}",
# # #                      f"{res.p_value:.4f}", f"{p_adj:.4f}", verdict]
# # #                 )
# # #         lines += _table(["metric", "baseline → treatment", "mean Δ", "p", "p (Holm)", "verdict"], rows)

# # #     cats = defaultdict(lambda: defaultdict(list))
# # #     for r in results:
# # #         for e in r.evaluations:
# # #             cats[e.category][r.name].append(e.metrics["hit@5"])
# # #     if len(cats) > 1:
# # #         lines += ["### hit@5 by question category", ""]
# # #         rows = []
# # #         for cat in sorted(cats):
# # #             cn = len(cats[cat][base.name])
# # #             flag = " †" if cn < MIN_N_CATEGORY else ""
# # #             rows.append(
# # #                 [f"{cat}{flag}", str(cn)]
# # #                 + [f"{sum(v := cats[cat][r.name]) / len(v):.3f}" if cats[cat][r.name] else "n/a" for r in results]
# # #             )
# # #         lines += _table(["category", "n", *[f"`{r.name}`" for r in results]], rows)
# # #         lines += [f"† n < {MIN_N_CATEGORY}: anecdote, not evidence.", ""]
# # #     return lines


# # # # --------------------------------------------------------------------- e2e
# # # def _e2e(records: list[dict]) -> tuple[list[str], dict]:
# # #     scored = [r for r in records if r.get("behavior_score")]
# # #     answerable = [r for r in scored if r["behavior_score"] in ANSWERABLE]

# # #     def verdict(r):
# # #         return (r.get("judge") or {}).get("verdict")

# # #     # error rows have no expected-behavior info here; counted separately
# # #     for r in answerable:
# # #         v = verdict(r)
# # #         if r["behavior_score"] != "answered":
# # #             r["_correct"] = False  # gave up / false abstain = failed answerable q
# # #         elif v in ("correct", "partial", "incorrect"):
# # #             r["_correct"] = v == "correct"
# # #         else:
# # #             r["_correct"] = None  # no/failed judge -> excluded
# # #     judged = [r for r in answerable if r["_correct"] is not None]
# # #     k_correct = sum(r["_correct"] for r in judged)
# # #     k_cp = sum(
# # #         verdict(r) in ("correct", "partial") and r["behavior_score"] == "answered"
# # #         for r in judged
# # #     )

# # #     scores = [r["behavior_score"] for r in scored]
# # #     n_unans = scores.count("correct_abstain") + scores.count("hallucinated_answer")
# # #     n_ans = len(answerable)

# # #     def rate_of(key):
# # #         vals = [bool(r[key]) for r in answerable if r.get(key) is not None]
# # #         return _rate(sum(vals), len(vals))

# # #     cit = [r["citation_pass_rate"] for r in answerable if r.get("citation_pass_rate") is not None]
# # #     lat = latency_summary([r["latency_s"] for r in records if r.get("latency_s") is not None])

# # #     lines = ["## 2. End-to-end", ""]
# # #     lines += ["### Headline (rate, count, Wilson 95% CI)", ""]
# # #     rows = [
# # #         ["Correct (judge = correct)", _rate(k_correct, len(judged))],
# # #         ["Correct or partial", _rate(k_cp, len(judged))],
# # #         ["Answered at all", _rate(scores.count("answered"), n_ans)],
# # #         ["Gold evidence fully retrieved", rate_of("gold_all_in_evidence")],
# # #         ["Numeric answer matches gold", rate_of("numeric_ok")],
# # #         ["Hallucinated on unanswerable (lower = better)",
# # #          _rate(scores.count("hallucinated_answer"), n_unans)],
# # #         ["Correct abstention on unanswerable", _rate(scores.count("correct_abstain"), n_unans)],
# # #         ["False abstention on answerable (lower = better)",
# # #          _rate(scores.count("false_abstain"), n_ans)],
# # #         ["Pipeline gave up on answerable (lower = better)",
# # #          _rate(scores.count("gave_up"), n_ans)],
# # #     ]
# # #     if cit:
# # #         rows.append(["Mean citation pass rate", f"{sum(cit) / len(cit):.1%} (n={len(cit)})"])
# # #     lines += _table(["metric", "value"], rows)

# # #     n_err = scores.count("error")
# # #     n_judge_err = sum(verdict(r) == "judge_error" for r in answerable)
# # #     if n_err or n_judge_err:
# # #         lines += [f"Pipeline errors: {n_err}. Judge errors (excluded from correctness): {n_judge_err}.", ""]

# # #     by_cat = slice_rates(
# # #         [{"category": r.get("category"), "_c": r["_correct"]} for r in judged], "category", "_c"
# # #     )
# # #     if by_cat:
# # #         lines += ["### Correctness by category", ""]
# # #         rows = [
# # #             [f"{c}{' †' if s['n'] < MIN_N_CATEGORY else ''}", str(s["n"]),
# # #              f"{s['rate']:.1%}", f"[{s['ci_lo']:.0%}-{s['ci_hi']:.0%}]"]
# # #             for c, s in by_cat.items()
# # #         ]
# # #         lines += _table(["category", "n", "correct", "95% CI"], rows)

# # #     if lat["n"]:
# # #         lines += ["### Latency", ""]
# # #         lines += _table(
# # #             ["n", "p50 s", "p95 s", "max s"],
# # #             [[str(lat["n"]), f"{lat['p50_s']:.1f}", f"{lat['p95_s']:.1f}", f"{lat['max_s']:.1f}"]],
# # #         )

# # #     bad = [
# # #         r for r in scored
# # #         if r["behavior_score"] in BAD_BEHAVIOR
# # #         or (r["behavior_score"] == "answered" and verdict(r) == "incorrect")
# # #     ]
# # #     bad.sort(key=lambda r: str(r.get("question_id")))
# # #     facts = {
# # #         "n_scored": len(scored), "n_answerable": n_ans, "n_judged": len(judged),
# # #         "k_correct": k_correct, "hallucinated": scores.count("hallucinated_answer"),
# # #         "n_unans": n_unans, "bad": bad,
# # #     }
# # #     return lines, facts


# # # # ------------------------------------------------------------------- report
# # # def generate_report(
# # #     ablation: list[AblationResult],
# # #     cis: dict[str, dict[str, ConfidenceInterval]],
# # #     comparisons: dict[str, dict[tuple[str, str], PairedTestResult]],
# # #     output_path: str | Path,
# # #     e2e_records: Optional[list[dict]] = None,
# # #     run_meta: Optional[dict] = None,
# # #     title: str = "RAG Evaluation Report",
# # # ) -> Path:
# # #     if not ablation or ablation[0].name != "naive_baseline":
# # #         raise ValueError("naive_baseline must be the first row (DESIGN.md §9.4)")
# # #     sizes = {len(r.evaluations) for r in ablation}
# # #     if len(sizes) != 1:
# # #         raise ValueError(f"rows have different question counts {sizes}; run align_results() first")

# # #     base, last = ablation[0], ablation[-1]
# # #     lines = [f"# {title}", ""]

# # #     if run_meta:
# # #         lines += ["```json", json.dumps(run_meta, indent=2, sort_keys=True), "```", ""]

# # #     abl = _ablation(ablation, cis, comparisons)
# # #     e2e_lines, facts = _e2e(e2e_records) if e2e_records else ([], None)

# # #     tldr = [
# # #         f"- Retrieval: `{last.name}` hit@5 **{last.mean('hit@5'):.3f}** vs naive "
# # #         f"**{base.mean('hit@5'):.3f}** ({last.mean('hit@5') - base.mean('hit@5'):+.3f}), "
# # #         f"MRR {last.mean('mrr'):.3f} vs {base.mean('mrr'):.3f}."
# # #     ]
# # #     if facts:
# # #         tldr.append(f"- End-to-end correct: {_rate(facts['k_correct'], facts['n_judged'])}.")
# # #         tldr.append(f"- Hallucination on unanswerable: {_rate(facts['hallucinated'], facts['n_unans'])}.")
# # #     lines += ["## TL;DR", "", *tldr, ""]
# # #     lines += abl
# # #     lines += e2e_lines

# # #     lines += ["## 3. Failures", ""]
# # #     worst = [e for e in last.evaluations if e.metrics["hit@5"] == 0.0]
# # #     lines += [f"### Retrieval misses at hit@5 in `{last.name}` ({len(worst)} of {len(last.evaluations)})", ""]
# # #     if worst:
# # #         lines += _table(
# # #             ["question", "category", "query"],
# # #             [[e.question_id, e.category, _clip(e.query)] for e in worst[:25]],
# # #         )
# # #         if len(worst) > 25:
# # #             lines += [f"... {len(worst) - 25} more.", ""]
# # #     else:
# # #         lines += ["None.", ""]
# # #     if facts and facts["bad"]:
# # #         bad = facts["bad"]
# # #         lines += [f"### End-to-end failures ({len(bad)})", ""]
# # #         lines += _table(
# # #             ["question", "category", "outcome", "query"],
# # #             [[str(r.get("question_id")), str(r.get("category")),
# # #               r["behavior_score"] if r["behavior_score"] != "answered" else "incorrect",
# # #               _clip(r.get("query", ""))] for r in bad[:25]],
# # #         )
# # #         if len(bad) > 25:
# # #             lines += [f"... {len(bad) - 25} more.", ""]

# # #     caveats = []
# # #     n = len(base.evaluations)
# # #     if n < MIN_N_OVERALL:
# # #         caveats.append(
# # #             f"n = {n} answerable questions. Differences of a few points are noise at this size; "
# # #             "trust only gaps that survive the Holm-corrected tests."
# # #         )
# # #     skipped = sorted(set().union(*(set(r.skipped) for r in ablation)))
# # #     if skipped:
# # #         caveats.append(f"{len(skipped)} questions errored during retrieval and were dropped: {', '.join(skipped[:10])}.")
# # #     caveats.append("Rows with undefined expected behavior (cross_company / ambiguous_company) are excluded from end-to-end numbers.")
# # #     caveats.append("Judge-based numbers are only as good as the judge; check judge calibration before quoting them.")
# # #     caveats.append("Do not present custom metrics as RAGAS / DeepEval metrics.")
# # #     lines += ["## Caveats", "", *[f"- {c}" for c in caveats], ""]

# # #     out = Path(output_path)
# # #     out.parent.mkdir(parents=True, exist_ok=True)
# # #     out.write_text("\n".join(lines), encoding="utf-8")
# # #     return out





# #  new final draft 
# """
# Deterministic Markdown report for retrieval ablation (no timestamps ->
# identical inputs give identical file, diffable in git).

# Inputs
#   results      list[AblationResult]; FIRST must be naive_baseline
#   cis          {row_name: {metric: ConfidenceInterval}}
#   comparisons  {metric: {(baseline, treatment): PairedTestResult}}
# """

# from __future__ import annotations

# import json
# from pathlib import Path
# from typing import Optional, Sequence

# from findocgpt.eval.ablation_runner import AblationResult
# from findocgpt.eval.significance import ConfidenceInterval, PairedTestResult

# ALPHA = 0.05
# MIN_N_OVERALL = 100

# # metric label -> how to pull per-question values from an AblationResult
# METRICS: dict[str, str] = {
#     "P@5": "precision_at_5",
#     "R@5": "recall_at_5",
#     "MRR": "mrr",
# }


# def values(r: AblationResult, metric: str) -> list[float]:
#     if metric == "P@5":
#         return list(r.precision_at_5_values)
#     attr = METRICS[metric]
#     return [getattr(e.metrics, attr) for e in r.evaluations]


# def mean(r: AblationResult, metric: str) -> float:
#     v = values(r, metric)
#     return sum(v) / len(v) if v else 0.0


# def holm_adjust(pvals: Sequence[float]) -> list[float]:
#     """Holm-Bonferroni. Many pairwise tests at 0.05 -> false 'significant'
#     way too often without this."""
#     m = len(pvals)
#     order = sorted(range(m), key=lambda i: pvals[i])
#     adj = [1.0] * m
#     running = 0.0
#     for rank, i in enumerate(order):
#         running = max(running, (m - rank) * pvals[i])
#         adj[i] = min(1.0, running)
#     return adj


# def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
#     sep = ["---"] + ["---:"] * (len(headers) - 1)
#     out = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
#     out += ["| " + " | ".join(r) + " |" for r in rows]
#     return out + [""]


# def _ci(ci: Optional[ConfidenceInterval]) -> str:
#     return "n/a" if ci is None else f"{ci.mean:.3f} [{ci.lower:.3f}, {ci.upper:.3f}]"


# def _group(results: list[AblationResult], suffix: str) -> list[AblationResult]:
#     return [r for r in results if r.name.endswith(suffix)]


# def _ablation_table(rows_in: list[AblationResult], base: AblationResult | None) -> list[str]:
#     best = {m: max(mean(r, m) for r in rows_in) for m in METRICS}
#     headers = ["stage", *METRICS]
#     if base is not None:
#         headers += ["ΔMRR vs naive", "ΔR@5 vs naive"]
#     rows = []
#     for r in rows_in:
#         cells = [f"`{r.name}`"]
#         for m in METRICS:
#             v = f"{mean(r, m):.3f}"
#             cells.append(f"**{v}**" if mean(r, m) == best[m] and len(rows_in) > 1 else v)
#         if base is not None:
#             if r is base:
#                 cells += ["-", "-"]
#             else:
#                 cells += [f"{mean(r, 'MRR') - mean(base, 'MRR'):+.3f}",
#                           f"{mean(r, 'R@5') - mean(base, 'R@5'):+.3f}"]
#         rows.append(cells)
#     return _table(headers, rows)


# def generate_ablation_report(
#     results: list[AblationResult],
#     cis: dict[str, dict[str, ConfidenceInterval]],
#     comparisons: dict[str, dict[tuple[str, str], PairedTestResult]],
#     output_path: str | Path,
#     run_meta: Optional[dict] = None,
#     title: str = "Retrieval Ablation Report",
# ) -> Path:
#     if not results or results[0].name != "naive_baseline":
#         raise ValueError(
#             "naive_baseline must be the first row -- DESIGN.md §9.4: "
#             "'non-negotiable, the number everyone asks for first'"
#         )
#     sizes = {len(r.evaluations) for r in results}
#     if len(sizes) != 1:
#         raise ValueError(f"rows have different question counts {sizes}")

#     n = sizes.pop()
#     base = results[0]
#     unf = [base] + _group(results, "_unfiltered")
#     ora = _group(results, "_oracle")
#     best_unf = max(unf[1:], key=lambda r: mean(r, "MRR"), default=base)

#     lines = [f"# {title}", ""]
#     if run_meta:
#         lines += ["```json", json.dumps(run_meta, indent=2, sort_keys=True), "```", ""]

#     # ---- TL;DR
#     lines += [
#         "## TL;DR", "",
#         f"- n = {n} questions.",
#         f"- Best honest row by MRR: `{best_unf.name}` "
#         f"MRR **{mean(best_unf, 'MRR'):.3f}** vs naive **{mean(base, 'MRR'):.3f}** "
#         f"({mean(best_unf, 'MRR') - mean(base, 'MRR'):+.3f}); "
#         f"R@5 {mean(best_unf, 'R@5'):.3f} vs {mean(base, 'R@5'):.3f}.",
#         "- Oracle rows scope each query to its gold filing. Upper bound, **not** production performance.",
#         "",
#     ]

#     # ---- ablation tables
#     lines += ["## 1. Unfiltered (honest)", ""]
#     lines += _ablation_table(unf, base)
#     if ora:
#         lines += ["## 2. Oracle-filtered (upper bound)", ""]
#         lines += _ablation_table(ora, None)

#     # ---- CIs
#     if cis:
#         lines += ["## 3. 95% bootstrap CIs", ""]
#         rows = [[f"`{r.name}`", *[_ci(cis.get(r.name, {}).get(m)) for m in METRICS]] for r in results]
#         lines += _table(["stage", *METRICS], rows)

#     # ---- significance (Holm per metric)
#     if comparisons:
#         lines += ["## 4. Paired significance (Holm-corrected per metric)", ""]
#         rows = []
#         for metric in METRICS:
#             comp = comparisons.get(metric)
#             if not comp:
#                 continue
#             pairs = list(comp)
#             adj = holm_adjust([comp[p].p_value for p in pairs])
#             for (a, b), p_adj in zip(pairs, adj):
#                 res = comp[(a, b)]
#                 if p_adj < ALPHA:
#                     verdict = "better" if res.mean_difference > 0 else "WORSE"
#                 else:
#                     verdict = "no evidence of difference"
#                 rows.append([metric, f"`{a}` → `{b}`", f"{res.mean_difference:+.3f}",
#                              f"{res.p_value:.4f}", f"{p_adj:.4f}", verdict])
#         lines += _table(["metric", "baseline → treatment", "mean Δ", "p", "p (Holm)", "verdict"], rows)

#     # ---- failures: questions where best honest row got zero recall
#     miss = [e for e in best_unf.evaluations if e.metrics.recall_at_5 == 0.0]
#     lines += [f"## 5. Retrieval misses (`{best_unf.name}`, R@5 = 0): {len(miss)} of {n}", ""]
#     if miss:
#         lines += _table(["question"], [[e.question_id] for e in sorted(miss, key=lambda e: e.question_id)[:30]])
#         if len(miss) > 30:
#             lines += [f"... {len(miss) - 30} more.", ""]
#     else:
#         lines += ["None.", ""]

#     # ---- caveats
#     cav = []
#     if n < MIN_N_OVERALL:
#         cav.append(f"n = {n}. Gaps of few points = noise. Trust only Holm-significant ones.")
#     cav.append("Oracle rows leak filing from gold chunk. Never quote as real system score.")
#     cav.append("Multi-gold questions scoped via `$in` filter; check Pinecone store support.")
#     cav.append("Custom metrics must not be presented as RAGAS / DeepEval metrics.")
#     lines += ["## Caveats", "", *[f"- {c}" for c in cav], ""]

#     out = Path(output_path)
#     out.parent.mkdir(parents=True, exist_ok=True)
#     out.write_text("\n".join(lines), encoding="utf-8")
#     return out
#
##

#
##
#
#
#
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