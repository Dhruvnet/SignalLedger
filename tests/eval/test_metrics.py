from findocgpt.eval.metrics import (
    numeric_verifier_prf,
    citation_accuracy,
    drift_detection_precision,
)


def test_numeric_verifier_prf_perfect():
    labels = ["VERIFIED", "CONFLICTING_EVIDENCE", "UNVERIFIED"]
    report = numeric_verifier_prf(labels, labels)
    assert report.macro_f1 == 1.0


def test_citation_accuracy_basic():
    report = citation_accuracy(["entail", "entail", "contradict", "neutral"])
    assert report.total_claims == 4
    assert report.citation_accuracy == 0.5


def test_drift_detection_precision_partial_overlap():
    report = drift_detection_precision(["f1", "f2", "f3"], ["f1", "f2", "f4"])
    assert report.true_positives == 2
    assert report.false_positives == 1
    assert report.false_negatives == 1