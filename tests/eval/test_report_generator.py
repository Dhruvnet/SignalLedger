import pytest

from findocgpt.eval.ablation_runner import AblationResult, QuestionEvaluation
from findocgpt.eval.metrics import RetrievalMetricReport
from findocgpt.eval.report_generator import generate_ablation_report
from findocgpt.eval.significance import bootstrap_confidence_interval


def test_raises_if_first_row_not_naive_baseline(tmp_path):
    """DESIGN.md §9.4: naive_baseline is non-negotiable as the first row.
    This is the guard we re-added after the v2 rewrite dropped it silently
    -- untested, it's dead code and the drop could happen again unnoticed."""
    dense_row = AblationResult(name="dense", evaluations=[])

    with pytest.raises(ValueError, match="naive_baseline"):
        generate_ablation_report(
            [dense_row],
            precision_cis={},
            comparisons={},
            output_path=tmp_path / "report.md",
        )


def test_raises_on_empty_results(tmp_path):
    with pytest.raises(ValueError, match="naive_baseline"):
        generate_ablation_report(
            [],
            precision_cis={},
            comparisons={},
            output_path=tmp_path / "report.md",
        )


def test_succeeds_when_naive_baseline_is_first(tmp_path):
    evaluation = QuestionEvaluation(
        question_id="q1",
        retrieved_chunk_ids=("c1",),
        metrics=RetrievalMetricReport(precision_at_5=1.0, recall_at_5=1.0, mrr=1.0),
    )
    baseline_row = AblationResult(name="naive_baseline", evaluations=[evaluation])
    ci = bootstrap_confidence_interval([1.0], bootstrap_samples=10, seed=1)

    out_path = generate_ablation_report(
        [baseline_row],
        precision_cis={"naive_baseline": ci},
        comparisons={},
        output_path=tmp_path / "report.md",
    )

    assert out_path.exists()
    content = out_path.read_text()
    assert "naive_baseline" in content
    assert "Batch 11 Evaluation Report" in content
