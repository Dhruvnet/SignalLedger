from findocgpt.eval.judge_calibration import cohens_kappa, calibration_report


def test_kappa_perfect_agreement():
    labels = ["entail", "contradict", "neutral", "entail"]
    assert cohens_kappa(labels, labels) == 1.0


def test_kappa_below_one_on_disagreement():
    human = ["entail", "entail", "contradict", "neutral"]
    judge = ["entail", "contradict", "contradict", "neutral"]
    kappa = cohens_kappa(human, judge)
    assert 0.0 < kappa < 1.0


def test_calibration_report_shape():
    human = ["entail", "contradict"]
    judge = ["entail", "entail"]
    report = calibration_report(human, judge)
    assert report.n == 2
    assert report.percent_agreement == 0.5
    assert report.confusion[("contradict", "entail")] == 1