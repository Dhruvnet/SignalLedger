from findocgpt.eval.significance import bootstrap_confidence_interval, paired_permutation_test


def test_bootstrap_ci_contains_mean():
    values = [0.8, 0.85, 0.9, 0.75, 0.82, 0.88, 0.79, 0.91]
    result = bootstrap_confidence_interval(values, bootstrap_samples=500, seed=42)
    assert result.lower <= result.mean <= result.upper


def test_permutation_significant_when_treatment_clearly_better():
    baseline = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    treatment = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    result = paired_permutation_test(baseline, treatment, permutations=500, seed=1)
    assert result.p_value < 0.05
    assert result.significant


def test_permutation_not_significant_when_no_real_diff():
    baseline = [0.5, 0.6, 0.4, 0.55, 0.45, 0.5]
    treatment = [0.51, 0.59, 0.41, 0.54, 0.46, 0.5]
    result = paired_permutation_test(baseline, treatment, permutations=500, seed=1)
    assert result.p_value > 0.05
    assert not result.significant