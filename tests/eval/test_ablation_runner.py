from unittest.mock import MagicMock, patch

import findocgpt.eval.ablation_runner as ablation_runner_module
from findocgpt.eval.golden_qa import GoldenQuestion
from findocgpt.eval.ablation_runner import run_hybrid_rrf_ablation
from findocgpt.retrieval.retriever import RetrievalConfig


def _question() -> GoldenQuestion:
    return GoldenQuestion(
        question_id="q1",
        query="test query",
        gold_chunk_ids=("c1",),
        category="exact_lexical",
    )


def test_row_named_hybrid_rrf_when_no_filters():
    config = RetrievalConfig()

    with patch.object(ablation_runner_module, "dense_search", return_value=[]) as mock_dense, \
         patch.object(ablation_runner_module, "sparse_search", return_value=[]), \
         patch.object(ablation_runner_module, "rrf_fuse", return_value=[]):
        result = run_hybrid_rrf_ablation(
            [_question()],
            embedder=MagicMock(),
            pc=MagicMock(),
            bm25=MagicMock(),
            config=config,
        )

    assert result.name == "hybrid_rrf"
    # no filters supplied -> dense_search called with filters=None
    assert mock_dense.call_args.kwargs["filters"] is None


def test_row_renamed_metadata_filtered_when_filters_supplied():
    config = RetrievalConfig()
    filters_by_question_id = {"q1": {"filing_id": {"$eq": 1}}}

    with patch.object(ablation_runner_module, "dense_search", return_value=[]) as mock_dense, \
         patch.object(ablation_runner_module, "sparse_search", return_value=[]), \
         patch.object(ablation_runner_module, "rrf_fuse", return_value=[]):
        result = run_hybrid_rrf_ablation(
            [_question()],
            embedder=MagicMock(),
            pc=MagicMock(),
            bm25=MagicMock(),
            config=config,
            filters_by_question_id=filters_by_question_id,
        )

    assert result.name == "metadata_filtered"
    # the per-question filter must actually reach dense_search, not just
    # rename the row without applying it
    assert mock_dense.call_args.kwargs["filters"] == {"filing_id": {"$eq": 1}}


def test_question_without_a_filter_entry_falls_back_to_none():
    """A question_id missing from filters_by_question_id shouldn't crash --
    should just search unfiltered for that one question."""
    config = RetrievalConfig()

    with patch.object(ablation_runner_module, "dense_search", return_value=[]) as mock_dense, \
         patch.object(ablation_runner_module, "sparse_search", return_value=[]), \
         patch.object(ablation_runner_module, "rrf_fuse", return_value=[]):
        result = run_hybrid_rrf_ablation(
            [_question()],
            embedder=MagicMock(),
            pc=MagicMock(),
            bm25=MagicMock(),
            config=config,
            filters_by_question_id={"some_other_question": {"filing_id": {"$eq": 99}}},
        )

    # row is still named metadata_filtered (dict was non-empty), but this
    # question's own filter lookup falls back to None
    assert result.name == "metadata_filtered"
    assert mock_dense.call_args.kwargs["filters"] is None
