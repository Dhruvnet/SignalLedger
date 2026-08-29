"""
DESIGN.md §9.1 — custom judge, domain-specific metrics RAGAS/DeepEval don't cover.
RAGAS/DeepEval stay off-the-shelf (imported lazily, optional) — this module owns
citation accuracy (reuses citation_checker, doesn't reimplement) and numeric-
verifier classification quality. Labeled "custom judge" explicitly per §9.1 —
never silently merged into a RAGAS number in the same report field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from findocgpt.eval.metrics import PRFReport, numeric_verifier_prf
from findocgpt.verification.citation_checker import (
    CitationCheckResult,
    EntailmentChecker,
    ProseClaim,
    check_citations_batch,
)


@dataclass(frozen=True)
class CustomJudgeResult:
    query_id: str
    citation_accuracy: float
    citation_results: list[CitationCheckResult]
    source: str = "custom_judge"  # never mix with "ragas" numbers unlabeled


class CustomJudge:
    """Re-runs (or re-scores) drift-agent findings through the real
    citation_checker — same checker instance the drift agent used, not a
    reimplementation, so eval numbers match production behavior exactly."""

    def __init__(self, entailment_checker: EntailmentChecker):
        self._checker = entailment_checker

    def judge_drift_report(
        self,
        query_id: str,
        report: dict,
        get_chunk_text: Callable[[str], Optional[str]],
        re_check: bool = False,
    ) -> CustomJudgeResult:
        """
        re_check=False (default): trust drift_agent's own citation_passed/
        citation_label already stored in the report — cheap, no extra LLM
        calls. re_check=True: re-run citation_checker fresh against
        get_chunk_text — use when auditing whether the ORIGINAL check was
        itself correct (judge_calibration.py's human-vs-judge comparison).
        """
        all_findings = report.get("findings_passed", []) + report.get("findings_flagged", [])

        if not re_check:
            passed = sum(1 for f in all_findings if f.get("citation_passed"))
            total = len(all_findings) or 1
            from findocgpt.verification.citation_checker import EntailmentLabel

            results = [
                CitationCheckResult(
                    claim_id=f"finding-{i}",
                    cited_chunk_id=f["cited_chunk_id"],
                    label=EntailmentLabel(f["citation_label"]),
                    passed=f["citation_passed"],
                    confidence=1.0,
                    rationale="from stored drift_agent report, not re-checked",
                )
                for i, f in enumerate(all_findings)
            ]
            return CustomJudgeResult(query_id, passed / total, results)

        claims = [
            ProseClaim(f"finding-{i}", f["claim"], f["cited_chunk_id"])
            for i, f in enumerate(all_findings)
        ]
        results = check_citations_batch(claims, get_chunk_text, self._checker)
        acc = sum(1 for r in results if r.passed) / (len(results) or 1)
        return CustomJudgeResult(query_id, acc, results)

    def numeric_verifier_quality(
        self, predicted: Sequence[str], gold: Sequence[str]
    ) -> PRFReport:
        return numeric_verifier_prf(predicted, gold)


def try_ragas_metrics(questions: list[dict]) -> Optional[dict]:
    """
    Off-the-shelf RAGAS metrics — DESIGN.md §9.1 says use the library, don't
    rebuild. Lazy-imported: this repo hasn't confirmed ragas is in
    pyproject.toml yet. Returns None (not a fake 0.0) if unavailable —
    caller must not report a silent zero as if it were a real RAGAS score.
    """
    try:
        import ragas  # noqa: F401
    except ImportError:
        return None
    raise NotImplementedError(
        "ragas installed but dataset wiring not yet implemented — "
        "confirm ragas version + EvaluationDataset shape first"
    )