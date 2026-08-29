"""
Bootstrap confidence intervals and paired significance testing for
per-question evaluation metrics. Paired permutation over t-test, per
DESIGN.md §9.4: don't assume normality without checking.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import mean
from typing import Sequence


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float
    confidence_level: float
    bootstrap_samples: int


@dataclass(frozen=True)
class PairedTestResult:
    mean_difference: float
    p_value: float
    confidence_interval: ConfidenceInterval
    significant: bool


def bootstrap_confidence_interval(
    values: Sequence[float],
    confidence_level: float = 0.95,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> ConfidenceInterval:
    if not values:
        raise ValueError("bootstrap_confidence_interval requires at least one value")

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be > 0")

    rng = random.Random(seed)
    n = len(values)

    bootstrap_means = sorted(
        mean([values[rng.randrange(n)] for _ in range(n)])
        for _ in range(bootstrap_samples)
    )

    alpha = 1.0 - confidence_level

    lower_index = max(0, math.floor((alpha / 2.0) * bootstrap_samples))
    upper_index = min(
        bootstrap_samples - 1,
        math.ceil((1.0 - alpha / 2.0) * bootstrap_samples) - 1,
    )

    return ConfidenceInterval(
        mean=mean(values),
        lower=bootstrap_means[lower_index],
        upper=bootstrap_means[upper_index],
        confidence_level=confidence_level,
        bootstrap_samples=bootstrap_samples,
    )


def paired_permutation_test(
    baseline: Sequence[float],
    treatment: Sequence[float],
    permutations: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedTestResult:
    """
    Two-sided paired permutation test. baseline[i]/treatment[i] must be the
    SAME question, different pipeline stage. Under the null, the sign of
    each paired difference is exchangeable.
    """
    if len(baseline) != len(treatment):
        raise ValueError("baseline and treatment must have the same length")

    if not baseline:
        raise ValueError("paired_permutation_test requires at least one pair")

    if permutations <= 0:
        raise ValueError("permutations must be > 0")

    differences = [
        treatment_value - baseline_value
        for baseline_value, treatment_value in zip(baseline, treatment)
    ]

    observed = mean(differences)
    observed_abs = abs(observed)

    rng = random.Random(seed)
    extreme = 0

    for _ in range(permutations):
        permuted = mean(
            difference if rng.random() < 0.5 else -difference
            for difference in differences
        )
        if abs(permuted) >= observed_abs:
            extreme += 1

    p_value = (extreme + 1) / (permutations + 1)

    ci = bootstrap_confidence_interval(
        differences,
        confidence_level=1.0 - alpha,
        bootstrap_samples=permutations,
        seed=seed + 1,
    )

    return PairedTestResult(
        mean_difference=observed,
        p_value=p_value,
        confidence_interval=ci,
        significant=p_value < alpha,
    )