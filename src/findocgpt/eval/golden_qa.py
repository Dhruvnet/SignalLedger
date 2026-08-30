"""
Golden QA dataset loader.

Each JSONL line represents one manually labeled evaluation question:

{
  "question_id": "aapl_revenue_001",
  "query": "What was Apple's total net sales in fiscal 2024?",
  "gold_chunk_ids": ["REAL_CHUNK_ID"],
  "category": "financial",
  "ticker": "AAPL",
  "concept": "revenue",              # required for numeric_clean/numeric_conflicting
  "gold_status": "VERIFIED"          # required for numeric_clean/numeric_conflicting,
                                      # hand-labeled from real verifier output --
                                      # see scripts/run_eval.py docstring
}

gold_chunk_ids must contain REAL chunk IDs from the ingested corpus. This
module deliberately rejects placeholder/empty labels so fake IDs don't
silently become evaluation data.

concept/gold_status are NOT guessed by this loader or by run_eval.py --
numeric_verifier.py only supports a fixed concept set (see
verification/numeric_verifier.py's _XBRL_FETCHERS). A numeric_* question
whose fact isn't revenue/net_income has no XBRL path and can't be scored
against the verifier; such rows should set concept="unsupported" and are
excluded from numeric_verifier_prf, not force-labeled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Must match verification.numeric_verifier.VerificationStatus values exactly.
_VALID_GOLD_STATUSES = (
    "VERIFIED",
    "CONFLICTING_EVIDENCE",
    "UNVERIFIED",
    "INSUFFICIENT_EVIDENCE",
)

_NUMERIC_CATEGORIES = ("numeric_clean", "numeric_conflicting")


@dataclass(frozen=True)
class GoldenQuestion:
    question_id: str
    query: str
    gold_chunk_ids: tuple[str, ...]
    category: str
    ticker: str | None = None
    concept: str | None = None
    gold_status: str | None = None
    gold_numeric_value: float | None = None
    gold_numeric_tolerance_pct: float | None = None


class GoldenQAError(ValueError):
    pass


def _parse_record(raw: dict, line_number: int) -> GoldenQuestion:
    required = ("question_id", "query", "gold_chunk_ids", "category")
    missing = [field for field in required if field not in raw]

    if missing:
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: missing required fields: {', '.join(missing)}"
        )

    question_id = raw["question_id"]
    query = raw["query"]
    gold_chunk_ids = raw["gold_chunk_ids"]
    category = raw["category"]
    ticker = raw.get("ticker")
    concept = raw.get("concept")
    gold_status = raw.get("gold_status")
    gold_numeric_value = raw.get("gold_numeric_value")
    gold_numeric_tolerance_pct = raw.get("gold_numeric_tolerance_pct")

    if not isinstance(question_id, str) or not question_id.strip():
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: question_id must be a non-empty string"
        )

    if not isinstance(query, str) or not query.strip():
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: query must be a non-empty string"
        )

    is_unanswerable = category.strip() == "unanswerable"

    if (
        not isinstance(gold_chunk_ids, list)
        or (not gold_chunk_ids and not is_unanswerable)
        or not all(isinstance(cid, str) and cid.strip() for cid in gold_chunk_ids)
    ):
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: gold_chunk_ids must be a list of strings "
            f"(non-empty unless category='unanswerable')"
        )

    if not isinstance(category, str) or not category.strip():
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: category must be a non-empty string"
        )

    if ticker is not None and (not isinstance(ticker, str) or not ticker.strip()):
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: ticker must be null or a non-empty string"
        )

    if concept is not None and (not isinstance(concept, str) or not concept.strip()):
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: concept must be null or a non-empty string"
        )

    if gold_status is not None and gold_status not in _VALID_GOLD_STATUSES:
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: gold_status must be one of "
            f"{_VALID_GOLD_STATUSES}, got {gold_status!r}"
        )

    # numeric_* rows must declare a concept so run_eval.py never has to guess
    # one from query text -- guessing is what produced the net_income
    # mismatch bug (401k/commercial-paper questions scored against the
    # wrong XBRL concept). gold_status is NOT required here -- it's filled
    # in later by hand, from real verifier output, per this module's
    # docstring -- so a numeric row without gold_status yet is valid, just
    # excluded from PRF until labeled.
    if category.strip() in _NUMERIC_CATEGORIES and not concept:
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: category={category!r} requires an "
            f"explicit 'concept' field (e.g. 'revenue', 'net_income', or "
            f"'unsupported' if no XBRL path exists for this fact) -- "
            f"run_eval.py no longer guesses this from query text"
        )

    if gold_numeric_value is not None and not isinstance(
        gold_numeric_value, (int, float)
    ):
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: gold_numeric_value must be null or a number"
        )

    if gold_numeric_tolerance_pct is not None and not isinstance(
        gold_numeric_tolerance_pct, (int, float)
    ):
        raise GoldenQAError(
            f"golden_qa.jsonl line {line_number}: gold_numeric_tolerance_pct must be null or a number"
        )

    return GoldenQuestion(
        question_id=question_id.strip(),
        query=query.strip(),
        gold_chunk_ids=tuple(cid.strip() for cid in gold_chunk_ids),
        category=category.strip(),
        ticker=ticker.strip() if ticker else None,
        concept=concept.strip() if concept else None,
        gold_status=gold_status,
        gold_numeric_value=(
            float(gold_numeric_value) if gold_numeric_value is not None else None
        ),
        gold_numeric_tolerance_pct=(
            float(gold_numeric_tolerance_pct)
            if gold_numeric_tolerance_pct is not None
            else None
        ),
    )


def load_golden_qa(path: str | Path) -> list[GoldenQuestion]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Golden QA dataset not found: {path}")

    questions: list[GoldenQuestion] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise GoldenQAError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if not isinstance(raw, dict):
                raise GoldenQAError(
                    f"golden_qa.jsonl line {line_number}: each line must be a JSON object"
                )

            question = _parse_record(raw, line_number)

            if question.question_id in seen_ids:
                raise GoldenQAError(f"Duplicate question_id: {question.question_id}")

            seen_ids.add(question.question_id)
            questions.append(question)

    if not questions:
        raise GoldenQAError(f"No questions found in {path}")

    return questions


def validate_gold_chunk_ids(
    questions: list[GoldenQuestion],
    known_chunk_ids: set[str],
) -> None:
    """Fails before evaluation if the dataset references IDs not present in
    the real corpus -- prevents running eval against fake/stale labels."""
    missing: list[str] = []

    for question in questions:
        for chunk_id in question.gold_chunk_ids:
            if chunk_id not in known_chunk_ids:
                missing.append(f"{question.question_id}: {chunk_id}")

    if missing:
        preview = "\n".join(missing[:20])
        suffix = "" if len(missing) <= 20 else f"\n... and {len(missing) - 20} more"
        raise GoldenQAError(
            f"Golden QA references chunk IDs not present in the current corpus:\n{preview}{suffix}"
        )
