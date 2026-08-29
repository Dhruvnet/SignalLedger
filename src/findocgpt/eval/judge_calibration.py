"""
DESIGN.md §9.3 — validate LLM-judge against human-labeled subsample.
Report Cohen's kappa, not raw agreement (kappa corrects for chance).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    percent_agreement: float
    cohens_kappa: float
    confusion: dict[tuple[str, str], int]  # (human_label, judge_label) -> count
    label_set: tuple[str, ...]


def cohens_kappa(human_labels: Sequence[str], judge_labels: Sequence[str]) -> float:
    if len(human_labels) != len(judge_labels):
        raise ValueError("cohens_kappa: length mismatch")
    n = len(human_labels)
    if n == 0:
        raise ValueError("cohens_kappa: empty input")

    labels = sorted(set(human_labels) | set(judge_labels))
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)

    confusion = [[0] * k for _ in range(k)]
    for h, j in zip(human_labels, judge_labels):
        confusion[idx[h]][idx[j]] += 1

    po = sum(confusion[i][i] for i in range(k)) / n

    row_totals = [sum(confusion[i]) for i in range(k)]
    col_totals = [sum(confusion[i][j] for i in range(k)) for j in range(k)]
    pe = sum((row_totals[i] / n) * (col_totals[i] / n) for i in range(k))

    if pe == 1.0:
        return 1.0  # no variance, perfect trivial agreement
    return (po - pe) / (1 - pe)


def calibration_report(
    human_labels: Sequence[str], judge_labels: Sequence[str]
) -> CalibrationReport:
    if len(human_labels) != len(judge_labels):
        raise ValueError("calibration_report: length mismatch")
    n = len(human_labels)
    agree = sum(1 for h, j in zip(human_labels, judge_labels) if h == j)

    confusion: Counter[tuple[str, str]] = Counter(zip(human_labels, judge_labels))
    label_set = tuple(sorted(set(human_labels) | set(judge_labels)))

    return CalibrationReport(
        n=n,
        percent_agreement=agree / n,
        cohens_kappa=cohens_kappa(human_labels, judge_labels),
        confusion=dict(confusion),
        label_set=label_set,
    )