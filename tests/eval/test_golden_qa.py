import pytest

from findocgpt.eval.golden_qa import (
    GoldenQAError,
    GoldenQuestion,
    load_golden_qa,
    validate_gold_chunk_ids,
)

_VALID_LINE = (
    '{"question_id": "q1", "query": "What was revenue?", '
    '"gold_chunk_ids": ["c1"], "category": "financial"}'
)


def _write(tmp_path, content: str, name: str = "golden_qa.jsonl"):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_load_valid_file_returns_questions(tmp_path):
    path = _write(tmp_path, _VALID_LINE + "\n")
    questions = load_golden_qa(path)

    assert len(questions) == 1
    assert questions[0] == GoldenQuestion(
        question_id="q1",
        query="What was revenue?",
        gold_chunk_ids=("c1",),
        category="financial",
        ticker=None,
    )


def test_missing_file_raises_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_golden_qa(tmp_path / "does_not_exist.jsonl")


def test_missing_required_field_raises(tmp_path):
    line = '{"question_id": "q1", "query": "What was revenue?", "category": "financial"}'
    path = _write(tmp_path, line + "\n")

    with pytest.raises(GoldenQAError, match="gold_chunk_ids"):
        load_golden_qa(path)


def test_empty_gold_chunk_ids_raises(tmp_path):
    line = (
        '{"question_id": "q1", "query": "What was revenue?", '
        '"gold_chunk_ids": [], "category": "financial"}'
    )
    path = _write(tmp_path, line + "\n")

    with pytest.raises(GoldenQAError, match="gold_chunk_ids"):
        load_golden_qa(path)


def test_blank_query_raises(tmp_path):
    line = (
        '{"question_id": "q1", "query": "   ", '
        '"gold_chunk_ids": ["c1"], "category": "financial"}'
    )
    path = _write(tmp_path, line + "\n")

    with pytest.raises(GoldenQAError, match="query"):
        load_golden_qa(path)


def test_duplicate_question_id_raises(tmp_path):
    path = _write(tmp_path, _VALID_LINE + "\n" + _VALID_LINE + "\n")

    with pytest.raises(GoldenQAError, match="Duplicate question_id"):
        load_golden_qa(path)


def test_invalid_json_line_raises(tmp_path):
    path = _write(tmp_path, "{not valid json\n")

    with pytest.raises(GoldenQAError, match="Invalid JSON"):
        load_golden_qa(path)


def test_empty_file_raises(tmp_path):
    path = _write(tmp_path, "")

    with pytest.raises(GoldenQAError, match="No questions found"):
        load_golden_qa(path)


def test_blank_lines_are_skipped(tmp_path):
    path = _write(tmp_path, "\n\n" + _VALID_LINE + "\n\n")
    questions = load_golden_qa(path)
    assert len(questions) == 1


def test_validate_gold_chunk_ids_passes_when_all_known():
    questions = [
        GoldenQuestion(
            question_id="q1", query="q", gold_chunk_ids=("c1", "c2"), category="financial"
        )
    ]
    validate_gold_chunk_ids(questions, known_chunk_ids={"c1", "c2", "c3"})  # no raise


def test_validate_gold_chunk_ids_raises_on_unknown_id():
    questions = [
        GoldenQuestion(
            question_id="q1", query="q", gold_chunk_ids=("c1", "fake_id"), category="financial"
        )
    ]
    with pytest.raises(GoldenQAError, match="fake_id"):
        validate_gold_chunk_ids(questions, known_chunk_ids={"c1", "c2"})
