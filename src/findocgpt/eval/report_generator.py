"""
Generate a deterministic Markdown report for Batch 11 evaluation results.
Restores DESIGN.md §9.4's naive_baseline guard (dropped in an earlier
rewrite): the first row must be naive_baseline, or this refuses to render
a partial table silently.
"""

from __future__ import annotations

from pathlib import Path

from findocgpt.eval.ablation_runner import AblationResult
from findocgpt.eval.significance import ConfidenceInterval, PairedTestResult


def format_ci(ci: ConfidenceInterval) -> str:
    return f"{ci.mean:.4f} [{ci.lower:.4f}, {ci.upper:.4f}]"


def generate_ablation_report(
    results: list[AblationResult],
    precision_cis: dict[str, ConfidenceInterval],
    comparisons: dict[tuple[str, str], PairedTestResult],
    output_path: str | Path,
) -> Path:
    if not results or results[0].name != "naive_baseline":
        raise ValueError(
            "naive_baseline must be the first row -- DESIGN.md §9.4: "
            "'non-negotiable, the number everyone asks for first'"
        )

    output_path = Path(output_path)

    lines = [
        "# Batch 11 Evaluation Report",
        "",
        "## Retrieval Ablation Results",
        "",
        "| System | Precision@5 | Recall@5 | MRR | Precision@5 95% CI |",
        "|---|---:|---:|---|---|",
    ]

    for result in results:
        ci = precision_cis[result.name]
        lines.append(
            f"| {result.name} | {result.mean_precision_at_5:.4f} | "
            f"{result.mean_recall_at_5:.4f} | {result.mean_mrr:.4f} | {format_ci(ci)} |"
        )

    if comparisons:
        lines.extend(
            [
                "",
                "## Paired Significance Tests",
                "",
                "| Baseline | Treatment | Mean Δ Precision@5 | p-value | Significant |",
                "|---|---|---:|---:|---|",
            ]
        )
        for (baseline, treatment), result in comparisons.items():
            lines.append(
                f"| {baseline} | {treatment} | {result.mean_difference:.4f} | "
                f"{result.p_value:.6f} | {'yes' if result.significant else 'no'} |"
            )

    lines.extend(
        [
            "",
            "## Metric Labels",
            "",
            "- Retrieval Precision@5, Recall@5 and MRR are deterministic golden-set metrics.",
            "- Numeric verifier PRF is reported separately as a custom judge metric.",
            "- Citation accuracy is reported separately as a custom judge metric.",
            "- Drift detection precision/recall/F1 is reported separately against labeled ground truth.",
            "- Custom judge metrics must not be presented as RAGAS or DeepEval metrics.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

    return output_path