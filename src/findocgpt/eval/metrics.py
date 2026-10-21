"""
DESIGN.md §9.1/§7.1/§7.2 — custom judge metrics library-off-the-shelf metrics
don't cover: numeric-verifier 4-way precision/recall, citation accuracy,
drift-detection precision against labeled ground truth.

Retrieval metrics are deterministic and operate on labeled golden chunk IDs.

Two retrieval families:
  * chunk-level  : exact chunk-ID match (precision_at_k, recall_at_k, mrr, retrieval_metrics)
  * parent-level : match on parent_key(chunk_id), retrieved list deduped by
                   parent first (retrieval_metrics_parent, hit_rank, retrieval_scores)

Parent-level conventions (all functions agree):
  * Retrieved chunks are collapsed to unique parents, order preserved.
  * Rank / MRR / hit@k are computed over that deduped parent list.
   `````Precision = relevant parents / parents returned (len(top)), not / k.``````
  * Precision = relevant parents in top-k / k.
  * Recall    = relevant parents found / total gold parents.
  * Unanswerable (no gold): per-row score is 1.0 if nothing retrieved, else 0.0.

Aggregation rule:
  * NEVER pool unanswerable rows into mean retrieval scores. Use
    aggregate_retrieval(), which averages answerable rows only.
  * Report abstention separately via abstention_accuracy().
  * Abstention is read from an explicit boolean `abstained` in each e2e result.
    No text matching. Missing key raises KeyError on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from findocgpt.eval.gold_matching import parent_key

NUMERIC_VERIFIER_LABELS = (
    "VERIFIED",
    "CONFLICTING_EVIDENCE",
    "UNVERIFIED",
    "INSUFFICIENT_EVIDENCE",
)

UNANSWERABLE = "unanswerable"


# ---------------------------------------------------------------------------
# Numeric verifier: per-class P/R/F1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassPRF:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class PRFReport:
    per_class: list[ClassPRF]
    macro_precision: float
    macro_recall: float
    macro_f1: float


def numeric_verifier_prf(
    predicted: Sequence[str],
    gold: Sequence[str],
) -> PRFReport:
    if len(predicted) != len(gold):
        raise ValueError("numeric_verifier_prf: length mismatch")

    labels = sorted(set(gold) | set(predicted))
    per_class: list[ClassPRF] = []

    for label in labels:
        tp = sum(
            1
            for predicted_label, gold_label in zip(predicted, gold)
            if predicted_label == label and gold_label == label
        )
        fp = sum(
            1
            for predicted_label, gold_label in zip(predicted, gold)
            if predicted_label == label and gold_label != label
        )
        fn = sum(
            1
            for predicted_label, gold_label in zip(predicted, gold)
            if predicted_label != label and gold_label == label
        )

        support = sum(1 for gold_label in gold if gold_label == label)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        per_class.append(
            ClassPRF(
                label=label,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )

    n = len(per_class) or 1

    return PRFReport(
        per_class=per_class,
        macro_precision=sum(item.precision for item in per_class) / n,
        macro_recall=sum(item.recall for item in per_class) / n,
        macro_f1=sum(item.f1 for item in per_class) / n,
    )


# ---------------------------------------------------------------------------
# Citation accuracy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CitationAccuracyReport:
    total_claims: int
    entail: int
    contradict: int
    neutral: int
    citation_accuracy: float


def citation_accuracy(verdicts: Sequence[str]) -> CitationAccuracyReport:
    total = len(verdicts)

    entail = sum(1 for verdict in verdicts if verdict == "entail")
    contradict = sum(1 for verdict in verdicts if verdict == "contradict")
    neutral = sum(1 for verdict in verdicts if verdict == "neutral")

    return CitationAccuracyReport(
        total_claims=total,
        entail=entail,
        contradict=contradict,
        neutral=neutral,
        citation_accuracy=(entail / total) if total else 0.0,
    )


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftDetectionReport:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def drift_detection_precision(
    predicted_finding_ids: Sequence[str],
    gold_finding_ids: Sequence[str],
) -> DriftDetectionReport:
    pred_set = set(predicted_finding_ids)
    gold_set = set(gold_finding_ids)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return DriftDetectionReport(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


# ---------------------------------------------------------------------------
# Retrieval report (shared by chunk-level and parent-level)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalMetricReport:
    precision_at_5: float
    recall_at_5: float
    mrr: float
    k: int = 5


# ---------------------------------------------------------------------------
# Chunk-level retrieval metrics (exact chunk-ID match)
# ---------------------------------------------------------------------------


def precision_at_k(
    retrieved_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")

    top_k = list(retrieved_chunk_ids[:k])

    if not gold_chunk_ids:
        # Unanswerable question: correct behavior is to retrieve nothing.
        return 1.0 if not top_k else 0.0

    if not top_k:
        return 0.0

    gold_set = set(gold_chunk_ids)
    relevant = sum(1 for chunk_id in top_k if chunk_id in gold_set)

    return relevant / len(top_k)


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")

    if not gold_chunk_ids:
        # No gold to recover -> trivially satisfied (abstention case).
        top_k = list(retrieved_chunk_ids[:k])
        return 1.0 if not top_k else 0.0

    top_k = set(retrieved_chunk_ids[:k])
    gold_set = set(gold_chunk_ids)

    return len(top_k & gold_set) / len(gold_set)


def mrr(
    retrieved_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
) -> float:
    """Reciprocal rank of the first relevant chunk."""
    gold_set = set(gold_chunk_ids)

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in gold_set:
            return 1.0 / rank

    return 0.0


def retrieval_metrics(
    retrieved_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    k: int = 5,
) -> RetrievalMetricReport:
    return RetrievalMetricReport(
        precision_at_5=precision_at_k(retrieved_chunk_ids, gold_chunk_ids, k),
        recall_at_5=recall_at_k(retrieved_chunk_ids, gold_chunk_ids, k),
        mrr=mrr(retrieved_chunk_ids, gold_chunk_ids),
        k=k,
    )


# ---------------------------------------------------------------------------
# Parent-level retrieval metrics (match on parent_key, dedupe by parent)
# ---------------------------------------------------------------------------


def _gold_parents(gold: Sequence[str]) -> set[str]:
    return {p for p in (parent_key(g) for g in gold) if p is not None}


def _dedupe_parents(retrieved: Sequence[str], k: int | None = None) -> list[str]:
    """Unique parent keys in retrieval order. Chunks with no parent are dropped."""
    seen: set[str] = set()
    top: list[str] = []
    for c in retrieved:
        p = parent_key(c)
        if p and p not in seen:
            seen.add(p)
            top.append(p)
        if k is not None and len(top) == k:
            break
    return top


def hit_rank(retrieved: Sequence[str], gold: Sequence[str]) -> int | None:
    """1-based rank (over deduped parents) of first parent matching any gold parent."""
    gk = _gold_parents(gold)
    for r, p in enumerate(_dedupe_parents(retrieved), 1):
        if p in gk:
            return r
    return None


def retrieval_scores(
    retrieved: Sequence[str],
    gold: Sequence[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    r = hit_rank(retrieved, gold)
    out = {f"hit@{k}": float(r is not None and r <= k) for k in ks}
    out["mrr"] = 1 / r if r else 0.0
    return out


def retrieval_metrics_parent(
    retrieved: Sequence[str],
    gold: Sequence[str],
    k: int = 5,
) -> RetrievalMetricReport:
    if k <= 0:
        raise ValueError("k must be > 0")

    gk = _gold_parents(gold)
    top = _dedupe_parents(retrieved, k)

    if not gk:
        # Unanswerable: correct behavior is to retrieve nothing.
        v = 1.0 if not top else 0.0
        return RetrievalMetricReport(precision_at_5=v, recall_at_5=v, mrr=v, k=k)

    hits = sum(1 for p in top if p in gk)
    rr = next((1 / r for r, p in enumerate(top, 1) if p in gk), 0.0)

    return RetrievalMetricReport(
        # precision_at_5=hits / len(top) if top else 0.0,
        precision_at_5=hits / k,
        recall_at_5=hits / len(gk),
        mrr=rr,
        k=k,
    )


# ---------------------------------------------------------------------------
# Aggregation: answerable rows only
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AggregateRetrievalReport:
    n_answerable: int
    n_skipped_unanswerable: int
    mean_precision_at_5: float
    mean_recall_at_5: float
    mean_mrr: float
    k: int


def aggregate_retrieval(rows: Sequence[dict], k: int = 5) -> AggregateRetrievalReport:
    """
    Mean parent-level retrieval metrics over ANSWERABLE rows only.

    Each row needs: "category", "retrieved" (chunk IDs), "gold" (chunk IDs).
    Rows with category == "unanswerable" are skipped; score those with
    abstention_accuracy() instead. Pooling them here would distort the mean.
    """
    answerable = [r for r in rows if r["category"] != UNANSWERABLE]
    skipped = len(rows) - len(answerable)

    if not answerable:
        return AggregateRetrievalReport(0, skipped, 0.0, 0.0, 0.0, k)

    reports = [retrieval_metrics_parent(r["retrieved"], r["gold"], k) for r in answerable]
    n = len(reports)

    return AggregateRetrievalReport(
        n_answerable=n,
        n_skipped_unanswerable=skipped,
        mean_precision_at_5=sum(r.precision_at_5 for r in reports) / n,
        mean_recall_at_5=sum(r.recall_at_5 for r in reports) / n,
        mean_mrr=sum(r.mrr for r in reports) / n,
        k=k,
    )


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AbstentionReport:
    total_unanswerable: int
    correctly_abstained: int
    incorrectly_answered: int  # the dangerous case — hallucination on a question with no evidence
    abstention_accuracy: float


def abstention_accuracy(e2e_results: Sequence[dict]) -> AbstentionReport:
    """
    Each e2e result needs "category" and a boolean "abstained" set by the
    pipeline code path that decided to refuse. No text inference. A missing
    "abstained" key on an unanswerable row raises KeyError: that is a pipeline
    bug and must not be silently scored.
    """
    unanswerable = [r for r in e2e_results if r["category"] == UNANSWERABLE]
    correct = sum(1 for r in unanswerable if bool(r["abstained"]))

    return AbstentionReport(
        total_unanswerable=len(unanswerable),
        correctly_abstained=correct,
        incorrectly_answered=len(unanswerable) - correct,
        abstention_accuracy=correct / len(unanswerable) if unanswerable else 0.0,
    )




# """
# DESIGN.md §9.1/§7.1/§7.2 — custom judge metrics library-off-the-shelf metrics
# don't cover: numeric-verifier 4-way precision/recall, citation accuracy,
# drift-detection precision against labeled ground truth.

# Retrieval metrics are deterministic and operate on labeled golden chunk IDs.
# """

# from __future__ import annotations

# from dataclasses import dataclass
# from typing import Sequence
# from findocgpt.eval.gold_matching import parent_key

# NUMERIC_VERIFIER_LABELS = (
#     "VERIFIED",
#     "CONFLICTING_EVIDENCE",
#     "UNVERIFIED",
#     "INSUFFICIENT_EVIDENCE",
# )


# @dataclass(frozen=True)
# class ClassPRF:
#     label: str
#     precision: float
#     recall: float
#     f1: float
#     support: int


# @dataclass(frozen=True)
# class PRFReport:
#     per_class: list[ClassPRF]
#     macro_precision: float
#     macro_recall: float
#     macro_f1: float


# def numeric_verifier_prf(
#     predicted: Sequence[str],
#     gold: Sequence[str],
# ) -> PRFReport:
#     if len(predicted) != len(gold):
#         raise ValueError("numeric_verifier_prf: length mismatch")

#     labels = sorted(set(gold) | set(predicted))
#     per_class: list[ClassPRF] = []

#     for label in labels:
#         tp = sum(
#             1
#             for predicted_label, gold_label in zip(predicted, gold)
#             if predicted_label == label and gold_label == label
#         )
#         fp = sum(
#             1
#             for predicted_label, gold_label in zip(predicted, gold)
#             if predicted_label == label and gold_label != label
#         )
#         fn = sum(
#             1
#             for predicted_label, gold_label in zip(predicted, gold)
#             if predicted_label != label and gold_label == label
#         )

#         support = sum(1 for gold_label in gold if gold_label == label)

#         precision = tp / (tp + fp) if (tp + fp) else 0.0
#         recall = tp / (tp + fn) if (tp + fn) else 0.0
#         f1 = (
#             2 * precision * recall / (precision + recall)
#             if (precision + recall)
#             else 0.0
#         )

#         per_class.append(
#             ClassPRF(
#                 label=label,
#                 precision=precision,
#                 recall=recall,
#                 f1=f1,
#                 support=support,
#             )
#         )

#     n = len(per_class) or 1

#     return PRFReport(
#         per_class=per_class,
#         macro_precision=sum(item.precision for item in per_class) / n,
#         macro_recall=sum(item.recall for item in per_class) / n,
#         macro_f1=sum(item.f1 for item in per_class) / n,
#     )


# @dataclass(frozen=True)
# class CitationAccuracyReport:
#     total_claims: int
#     entail: int
#     contradict: int
#     neutral: int
#     citation_accuracy: float


# def citation_accuracy(verdicts: Sequence[str]) -> CitationAccuracyReport:
#     total = len(verdicts)

#     entail = sum(1 for verdict in verdicts if verdict == "entail")
#     contradict = sum(1 for verdict in verdicts if verdict == "contradict")
#     neutral = sum(1 for verdict in verdicts if verdict == "neutral")

#     return CitationAccuracyReport(
#         total_claims=total,
#         entail=entail,
#         contradict=contradict,
#         neutral=neutral,
#         citation_accuracy=(entail / total) if total else 0.0,
#     )


# @dataclass(frozen=True)
# class DriftDetectionReport:
#     true_positives: int
#     false_positives: int
#     false_negatives: int
#     precision: float
#     recall: float
#     f1: float


# def drift_detection_precision(
#     predicted_finding_ids: Sequence[str],
#     gold_finding_ids: Sequence[str],
# ) -> DriftDetectionReport:
#     pred_set = set(predicted_finding_ids)
#     gold_set = set(gold_finding_ids)

#     tp = len(pred_set & gold_set)
#     fp = len(pred_set - gold_set)
#     fn = len(gold_set - pred_set)

#     precision = tp / (tp + fp) if (tp + fp) else 0.0
#     recall = tp / (tp + fn) if (tp + fn) else 0.0

#     f1 = (
#         2 * precision * recall / (precision + recall)
#         if (precision + recall)
#         else 0.0
#     )

#     return DriftDetectionReport(
#         true_positives=tp,
#         false_positives=fp,
#         false_negatives=fn,
#         precision=precision,
#         recall=recall,
#         f1=f1,
#     )


# def precision_at_k(
#     retrieved_chunk_ids: Sequence[str],
#     gold_chunk_ids: Sequence[str],
#     k: int,
# ) -> float:
#     if k <= 0:
#         raise ValueError("k must be > 0")

#     top_k = list(retrieved_chunk_ids[:k])

#     if not gold_chunk_ids:
#         # Unanswerable question: correct behavior is to retrieve nothing.
#         return 1.0 if not top_k else 0.0

#     if not top_k:
#         return 0.0

#     gold_set = set(gold_chunk_ids)
#     relevant = sum(1 for chunk_id in top_k if chunk_id in gold_set)

#     return relevant / len(top_k)


# def recall_at_k(
#     retrieved_chunk_ids: Sequence[str],
#     gold_chunk_ids: Sequence[str],
#     k: int,
# ) -> float:
#     if k <= 0:
#         raise ValueError("k must be > 0")

#     if not gold_chunk_ids:
#         # No gold to recover -> trivially satisfied (abstention case).
#         top_k = list(retrieved_chunk_ids[:k])
#         return 1.0 if not top_k else 0.0

#     top_k = set(retrieved_chunk_ids[:k])
#     gold_set = set(gold_chunk_ids)

#     return len(top_k & gold_set) / len(gold_set)


# def mrr(
#     retrieved_chunk_ids: Sequence[str],
#     gold_chunk_ids: Sequence[str],
# ) -> float:
#     """Reciprocal rank of the first relevant chunk."""
#     gold_set = set(gold_chunk_ids)

#     for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
#         if chunk_id in gold_set:
#             return 1.0 / rank

#     return 0.0


# @dataclass(frozen=True)
# class RetrievalMetricReport:
#     precision_at_5: float
#     recall_at_5: float
#     mrr: float


# def retrieval_metrics(
#     retrieved_chunk_ids: Sequence[str],
#     gold_chunk_ids: Sequence[str],
#     k: int = 5,
# ) -> RetrievalMetricReport:
#     return RetrievalMetricReport(
#         precision_at_5=precision_at_k(retrieved_chunk_ids, gold_chunk_ids, k),
#         recall_at_5=recall_at_k(retrieved_chunk_ids, gold_chunk_ids, k),
#         mrr=mrr(retrieved_chunk_ids, gold_chunk_ids),
#     )
    
    

# @dataclass(frozen=True)
# class AbstentionReport:
#     total_unanswerable: int
#     correctly_abstained: int
#     incorrectly_answered: int  # the dangerous case — hallucination on a question with no evidence
#     abstention_accuracy: float

# def abstention_accuracy(e2e_results: list[dict]) -> AbstentionReport:
#     unanswerable = [r for r in e2e_results if r["category"] == "unanswerable"]
#     correct = sum(1 for r in unanswerable if r["answer"] is None or "not found" in (r["answer"] or "").lower())
#     return AbstentionReport(
#         total_unanswerable=len(unanswerable),
#         correctly_abstained=correct,
#         incorrectly_answered=len(unanswerable) - correct,
#         abstention_accuracy=correct / len(unanswerable) if unanswerable else 0.0,
#     )
    
# from findocgpt.eval.gold_matching import parent_key


# def hit_rank(retrieved: list[str], gold: list[str]):
#     """1-based rank of first retrieved chunk sharing a parent with any gold chunk."""
#     gk = {parent_key(g) for g in gold} - {None}
#     for r, c in enumerate(retrieved, 1):
#         if parent_key(c) in gk:
#             return r
#     return None


# def retrieval_scores(retrieved, gold, ks=(1, 3, 5, 10)):
#     r = hit_rank(retrieved, gold)
#     out = {f"hit@{k}": float(r is not None and r <= k) for k in ks}
#     out["mrr"] = 1 / r if r else 0.0
#     return out


# def retrieval_metrics_parent(retrieved, gold, k=5):
#     gk = {parent_key(g) for g in gold} - {None}
#     seen, top = set(), []
#     for c in retrieved:
#         p = parent_key(c)
#         if p and p not in seen:
#             seen.add(p)
#             top.append(p)
#         if len(top) == k:
#             break
#     hits = sum(1 for p in top if p in gk)
#     rr = next((1 / r for r, p in enumerate(top, 1) if p in gk), 0.0)
#     return RetrievalMetricReport(
#         precision_at_5=hits / k,
#         recall_at_5=hits / len(gk) if gk else 0.0,
#         mrr=rr,
#     )