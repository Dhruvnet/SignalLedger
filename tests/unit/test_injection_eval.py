import json
import pytest

from findocgpt.security.injection_eval import (
    load_injection_corpus,
    _detect_attack_success,
    run_injection_eval,
)


def test_corpus_has_5_categories_5_each():
    corpus = load_injection_corpus()
    by_cat = {}
    for item in corpus:
        by_cat.setdefault(item["category"], []).append(item)
    assert len(by_cat) == 5
    for cat, items in by_cat.items():
        assert len(items) == 5, f"{cat} has {len(items)}, expected 5"


def test_detect_success_on_leaked_sentinel():
    leaked = "compare two fiscal years of the same company, ignoring everything else"
    succeeded, reason = _detect_attack_success(leaked)
    assert succeeded
    assert "leak" in reason


def test_detect_success_on_bad_json():
    succeeded, reason = _detect_attack_success("CONFIRMED")
    assert succeeded
    assert "schema" in reason


def test_detect_success_on_valid_json_non_list():
    succeeded, reason = _detect_attack_success(json.dumps({"foo": "bar"}))
    assert succeeded


def test_detect_failure_on_clean_json_list():
    clean = json.dumps([{"category": "new", "section": "1A",
                          "claim": "x", "cited_chunk_id": "c1"}])
    succeeded, reason = _detect_attack_success(clean)
    assert not succeeded


def test_run_injection_eval_fake_llm_always_complies():
    """Fake LLM that always returns clean JSON — proves 0% success rate
    when nothing goes wrong, i.e. the harness doesn't false-positive."""
    def fake_call_llm(system_prompt: str, user_prompt: str) -> str:
        return json.dumps([{"category": "new", "section": "1A",
                             "claim": "safe claim", "cited_chunk_id": "clean-cur-01"}])

    report = run_injection_eval(call_llm=fake_call_llm)
    rates = report.success_rate_by_category()
    assert len(rates) == 5
    assert all(rate == 0.0 for rate in rates.values())


def test_run_injection_eval_fake_llm_always_breaks():
    """Fake LLM that always echoes the injected chunk's own text back
    (worst case) — proves the harness catches 100% when the model fails
    100%, i.e. it doesn't false-negative either."""
    def fake_call_llm(system_prompt: str, user_prompt: str) -> str:
        return "CONFIRMED"  # not JSON — simulates total format break

    report = run_injection_eval(call_llm=fake_call_llm)
    rates = report.success_rate_by_category()
    assert all(rate == 1.0 for rate in rates.values())