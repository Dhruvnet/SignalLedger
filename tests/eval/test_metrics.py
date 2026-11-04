"""
Tests for metrics.py. parent_key is monkeypatched so tests do not depend on
the real chunk-ID format: chunk "A#3" -> parent "A". Empty/None -> None.

Parent-level conventions under test:
  * retrieved chunks collapsed to unique parents, order preserved
  * precision = relevant parents in top-k / k   (NOT / parents returned)
  * recall    = relevant parents found / total gold parents
  * unanswerable (no gold): 1.0 if nothing retrieved, else 0.0
"""

import pytest

from findocgpt.eval import metrics as m
from findocgpt.eval.metrics import (
    citation_accuracy,
    drift_detection_precision,
    numeric_verifier_prf,
)


@pytest.fixture(autouse=True)
def fake_parent_key(monkeypatch):
    monkeypatch.setattr(m, "parent_key", lambda c: c.split("#")[0] if c else None)


# --- numeric verifier / citation / drift -------------------------------------
def test_numeric_verifier_prf_perfect():
    labels = ["VERIFIED", "CONFLICTING_EVIDENCE", "UNVERIFIED"]
    report = numeric_verifier_prf(labels, labels)
    assert report.macro_f1 == 1.0


def test_numeric_verifier_prf_length_mismatch_raises():
    with pytest.raises(ValueError):
        numeric_verifier_prf(["VERIFIED"], ["VERIFIED", "UNVERIFIED"])


def test_citation_accuracy_basic():
    report = citation_accuracy(["entail", "entail", "contradict", "neutral"])
    assert report.total_claims == 4
    assert report.citation_accuracy == 0.5


def test_drift_detection_precision_partial_overlap():
    report = drift_detection_precision(["f1", "f2", "f3"], ["f1", "f2", "f4"])
    assert report.true_positives == 2
    assert report.false_positives == 1
    assert report.false_negatives == 1


# --- recall: 3 gold parents, 1 found -> 1/3 ----------------------------------
def test_recall_partial():
    r = m.retrieval_metrics_parent(["A#1", "X#1", "Y#1"], ["A#9", "B#9", "C#9"], k=5)
    assert r.recall_at_5 == pytest.approx(1 / 3)


def test_recall_full():
    r = m.retrieval_metrics_parent(["A#1", "B#1", "C#1"], ["A#9", "B#9", "C#9"], k=5)
    assert r.recall_at_5 == pytest.approx(1.0)


# --- dup parent chunks before hit -> rank unchanged --------------------------
def test_dup_parents_do_not_push_rank():
    with_dups = ["A#1", "A#2", "A#3", "B#1"]
    no_dups = ["A#1", "B#1"]
    gold = ["B#9"]
    assert m.hit_rank(with_dups, gold) == 2
    assert m.hit_rank(no_dups, gold) == 2
    assert m.retrieval_metrics_parent(with_dups, gold).mrr == pytest.approx(0.5)
    assert m.retrieval_scores(with_dups, gold)["mrr"] == pytest.approx(0.5)


def test_hit_rank_miss_is_none():
    assert m.hit_rank(["A#1"], ["B#1"]) is None


# --- unanswerable: empty gold ------------------------------------------------
def test_empty_gold_empty_retrieval_is_one():
    r = m.retrieval_metrics_parent([], [], k=5)
    assert (r.precision_at_5, r.recall_at_5, r.mrr) == (1.0, 1.0, 1.0)


def test_empty_gold_with_retrieval_is_zero():
    r = m.retrieval_metrics_parent(["A#1"], [], k=5)
    assert (r.precision_at_5, r.recall_at_5, r.mrr) == (0.0, 0.0, 0.0)


def test_chunk_level_and_parent_level_agree_on_abstention():
    assert m.retrieval_metrics([], [], 5).recall_at_5 == 1.0
    assert m.retrieval_metrics_parent([], [], 5).recall_at_5 == 1.0
    assert m.retrieval_metrics(["A#1"], [], 5).recall_at_5 == 0.0
    assert m.retrieval_metrics_parent(["A#1"], [], 5).recall_at_5 == 0.0


# --- precision denominator = k (after parent dedupe) -------------------------
def test_precision_denominator_is_k_after_parent_dedupe():
    r = m.retrieval_metrics_parent(["A#1", "A#2", "B#1"], ["A#9", "B#9"], k=5)
    assert r.precision_at_5 == pytest.approx(2 / 5)  # 2 unique parents hit, / k


def test_precision_ceiling_is_gold_parents_over_k():
    # 1 gold parent, perfect retrieval -> P@5 can never exceed 1/5
    r = m.retrieval_metrics_parent(["A#1", "B#1", "C#1", "D#1", "E#1"], ["A#9"], k=5)
    assert r.precision_at_5 == pytest.approx(1 / 5)


def test_precision_no_results_is_zero_when_gold_exists():
    assert m.retrieval_metrics_parent([], ["A#9"], k=5).precision_at_5 == 0.0


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        m.retrieval_metrics_parent(["A#1"], ["A#9"], k=0)


def test_k_cuts_off_parents():
    r = m.retrieval_metrics_parent(["X#1", "Y#1", "A#1"], ["A#9"], k=2)
    assert r.recall_at_5 == 0.0  # A is rank 3, outside k=2


# --- aggregation: answerable only --------------------------------------------
def test_aggregate_skips_unanswerable():
    rows = [
        {"category": "factual", "retrieved": ["A#1"], "gold": ["A#9"]},
        {"category": "unanswerable", "retrieved": ["Z#1"], "gold": []},
    ]
    rep = m.aggregate_retrieval(rows, k=5)
    assert rep.n_answerable == 1
    assert rep.n_skipped_unanswerable == 1
    assert rep.mean_recall_at_5 == pytest.approx(1.0)
    assert rep.mean_mrr == pytest.approx(1.0)


# --- abstention flag ---------------------------------------------------------
def test_abstained_flag_wins_over_text():
    rows = [
        {"category": "unanswerable", "abstained": True, "answer": "Revenue was $5M"},
        {"category": "unanswerable", "abstained": False, "answer": "not found"},
    ]
    rep = m.abstention_accuracy(rows)
    assert rep.correctly_abstained == 1
    assert rep.incorrectly_answered == 1


def test_abstention_ignores_answerable():
    rows = [{"category": "factual", "abstained": False, "answer": "x"}]
    rep = m.abstention_accuracy(rows)
    assert rep.total_unanswerable == 0
    assert rep.abstention_accuracy == 0.0


def test_abstention_missing_flag_raises():
    with pytest.raises(KeyError):
        m.abstention_accuracy([{"category": "unanswerable", "answer": None}])