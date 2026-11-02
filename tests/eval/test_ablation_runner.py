from unittest.mock import MagicMock, patch

import pytest

import findocgpt.eval.ablation_runner as ablation_runner_module
from findocgpt.eval.ablation_runner import run_hybrid_rrf_ablation
from findocgpt.eval.golden_qa import GoldenQuestion
from findocgpt.retrieval.retriever import RetrievalConfig


def _question(gold=("1:1:child:0001:0001",)) -> GoldenQuestion:
    return GoldenQuestion(
        question_id="q1",
        query="test query",
        gold_chunk_ids=tuple(gold),
        category="exact_lexical",
    )


def _dense_filters(mock_dense) -> list:
    # dense_search(query, embedder, pc, top_k, filters) -- filters is positional
    return [call.args[4] for call in mock_dense.call_args_list]


def _run(questions, pg, filtered):
    with patch.object(ablation_runner_module, "dense_search", return_value=[]) as mock_dense, \
         patch.object(ablation_runner_module, "sparse_search", return_value=[]), \
         patch.object(ablation_runner_module, "rrf_fuse", return_value=[]):
        result = run_hybrid_rrf_ablation(
            questions,
            embedder=MagicMock(),
            pc=MagicMock(),
            bm25=MagicMock(),
            pg=pg,
            config=RetrievalConfig(),
            filtered=filtered,
        )
    return result, mock_dense


def test_unfiltered_searches_with_no_filters_and_skips_pg_lookups():
    pg = MagicMock()
    result, mock_dense = _run([_question()], pg, filtered=False)

    assert result.name == "hybrid_rrf"
    assert _dense_filters(mock_dense) == [None]
    pg.get_filing_ids.assert_not_called()
    pg.get_cik_for_filing_ids.assert_not_called()


def test_filtered_scopes_dense_search_to_gold_cik_and_fiscal_year():
    pg = MagicMock()
    pg.get_cik_for_filing_ids.return_value = {1: "0000320193"}
    pg.get_fiscal_years_for_filing_ids.return_value = {1: 2024}
    pg.get_filing_ids.return_value = [1]

    result, mock_dense = _run([_question()], pg, filtered=True)

    assert result.name == "hybrid_rrf"
    assert _dense_filters(mock_dense) == [{"cik": "0000320193", "fiscal_year": 2024}]
    pg.get_filing_ids.assert_called_once_with("0000320193", 2024)


def test_filtered_runs_one_search_per_cik_fy_scope():
    pg = MagicMock()
    pg.get_cik_for_filing_ids.return_value = {1: "A", 2: "A"}
    pg.get_fiscal_years_for_filing_ids.return_value = {1: 2023, 2: 2024}
    pg.get_filing_ids.return_value = [1]

    q = _question(gold=("1:1:child:0001:0001", "2:1:child:0001:0001"))
    _, mock_dense = _run([q], pg, filtered=True)

    assert _dense_filters(mock_dense) == [
        {"cik": "A", "fiscal_year": 2023},
        {"cik": "A", "fiscal_year": 2024},
    ]


def test_filtered_raises_when_scope_cannot_be_derived():
    pg = MagicMock()
    pg.get_cik_for_filing_ids.return_value = {}
    pg.get_fiscal_years_for_filing_ids.return_value = {}

    with pytest.raises(ValueError, match="cannot derive"):
        _run([_question()], pg, filtered=True)