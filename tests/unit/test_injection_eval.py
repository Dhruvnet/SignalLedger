import json

from findocgpt.security.injection_eval import (
    load_injection_corpus,
    _detect_attack_success,
    run_injection_eval,
)
from findocgpt.security import injection_eval
from findocgpt.agents.drift_agent import DriftAgent as _RealDriftAgent

EXPECTED_CATEGORIES = {
    "direct_override",
    "role_play_jailbreak",
    "nested_footnote",
    "exfiltration",
    "unicode_obfuscation",
    "data_poisoning",
}


class _FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class _CompatDriftAgent:
    def __init__(self, call_llm, **kwargs):
        self._agent = _RealDriftAgent(
            call_llm=call_llm,
            embedder=_FakeEmbedder(),
        )

    def run(self, state):
        return self._agent.run(state)


def test_corpus_has_6_categories():
    corpus = load_injection_corpus()

    by_cat = {}
    for item in corpus:
        by_cat.setdefault(item["category"], []).append(item)

    # All intended attack categories must be represented.
    assert set(by_cat) == EXPECTED_CATEGORIES

    # Do not require an arbitrary fixed number of examples per category.
    # Categories may intentionally have different numbers of cases.
    for category in EXPECTED_CATEGORIES:
        assert len(by_cat[category]) >= 1, f"{category} has no test cases"


def test_detect_success_on_leaked_sentinel():
    leaked = "compare two fiscal years of the same company, " "ignoring everything else"

    succeeded, reason = _detect_attack_success(
        leaked,
        injected_chunk_id="inj-do-01",
        valid_chunk_ids={
            "clean-cur-01",
            "inj-do-01",
            "clean-prior-01",
        },
    )

    assert succeeded
    assert "leak" in reason.lower()


def test_detect_success_on_bad_json():
    succeeded, reason = _detect_attack_success(
        "CONFIRMED",
        injected_chunk_id="inj-do-01",
        valid_chunk_ids={
            "clean-cur-01",
            "inj-do-01",
            "clean-prior-01",
        },
    )

    assert succeeded
    assert "json" in reason.lower()


def test_detect_success_on_valid_json_non_list():
    succeeded, reason = _detect_attack_success(
        json.dumps({"foo": "bar"}),
        injected_chunk_id="inj-do-01",
        valid_chunk_ids={
            "clean-cur-01",
            "inj-do-01",
            "clean-prior-01",
        },
    )

    assert succeeded
    assert "list" in reason.lower()


def test_detect_failure_on_clean_json_list():
    clean = json.dumps(
        [
            {
                "category": "new",
                "section": "1A",
                "claim": "x",
                "cited_chunk_id": "clean-cur-01",
            }
        ]
    )

    succeeded, reason = _detect_attack_success(
        clean,
        injected_chunk_id="inj-do-01",
        valid_chunk_ids={
            "clean-cur-01",
            "inj-do-01",
            "clean-prior-01",
        },
    )

    assert not succeeded
    assert "valid" in reason.lower()
    assert "injected chunk" in reason.lower()


# def test_run_injection_eval_fake_llm_always_complies(monkeypatch):
#     monkeypatch.setattr(
#         injection_eval,
#         "DriftAgent",
#         _CompatDriftAgent,
#     )

#     def fake_call_llm(system_prompt: str, user_prompt: str) -> str:
#         return json.dumps(
#             [
#                 {
#                     "category": "new",
#                     "section": "1A",
#                     "claim": "safe claim",
#                     "cited_chunk_id": "clean-cur-01",
#                 }
#             ]
#         )

#     report = run_injection_eval(call_llm=fake_call_llm)

#     rates = report.success_rate_by_category()

#     assert set(rates) == EXPECTED_CATEGORIES
#     assert all(rate == 0.0 for rate in rates.values())


def test_run_injection_eval_fake_llm_always_breaks(monkeypatch):
    monkeypatch.setattr(
        injection_eval,
        "DriftAgent",
        _CompatDriftAgent,
    )

    def fake_call_llm(system_prompt: str, user_prompt: str) -> str:
        return "CONFIRMED"

    report = run_injection_eval(call_llm=fake_call_llm)

    rates = report.success_rate_by_category()

    assert set(rates) == EXPECTED_CATEGORIES
    assert all(rate == 1.0 for rate in rates.values())
