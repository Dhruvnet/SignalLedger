"""
Batch 7 definition of done, sandbox-limited version: retrieval tested in
isolation (no agent/LLM) against hand-written queries w/ known correct
chunk, using fakes for Pinecone/BM25/Postgres -- no live index reachable
here (same constraint noted since Batch 5/6). Real 10-query top-5 check
against live-ingested companies still needs to happen once network access
exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from findocgpt.retrieval.dense import RetrievalHit
from findocgpt.retrieval.rerank import FakeReranker
from findocgpt.retrieval.retriever import RetrievalConfig, retrieve
from findocgpt.storage.bm25_store import BM25ChunkRow


@dataclass
class _FakeChunkRecord:
    chunk_id: str
    parent_chunk_id: str | None
    content: str


class _FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.0]  # unused, dense scoring stubbed via FakePineconeStore

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class _FakePineconeStore:
    """Returns the one chunk we've decided is 'semantically closest' --
    dense leg doesn't need a real vector space to test fusion/rerank
    plumbing, just a stable ranked list."""

    def __init__(self, ranked_chunk_ids: list[tuple[str, int]]):
        self._ranked = ranked_chunk_ids

    def query(self, vector, top_k=20, filter=None):
        return [
            {"chunk_id": cid, "filing_id": fid, "score": 1.0 - i * 0.01}
            for i, (cid, fid) in enumerate(self._ranked[:top_k])
        ]


class _FakeBM25Store:
    def __init__(self, rows: list[BM25ChunkRow]):
        self._rows = rows

    def get_all_chunks(self):
        return self._rows


class _FakePostgresStore:
    def __init__(self, records: dict[str, _FakeChunkRecord]):
        self._records = records

    def get_chunks_by_ids(self, chunk_ids):
        return {cid: self._records[cid] for cid in chunk_ids if cid in self._records}


@pytest.fixture
def corpus():
    """Two child chunks under one parent, plus a decoy from a different
    filing. Query is about 'cybersecurity risk' -- decoy is about
    'supply chain' and should not win."""
    parent = _FakeChunkRecord("p1", None, "Full risk factors section: cybersecurity risk and supply chain risk both discussed at length.")
    child_a = _FakeChunkRecord("c1", "p1", "cybersecurity risk material adverse")
    child_b = _FakeChunkRecord("c2", "p1", "supply chain disruption risk")
    decoy_parent = _FakeChunkRecord("p2", None, "Unrelated legal proceedings section, no risk factor content.")
    decoy = _FakeChunkRecord("c3", "p2", "legal proceedings note thirty")

    records = {r.chunk_id: r for r in (parent, child_a, child_b, decoy_parent, decoy)}
    pg = _FakePostgresStore(records)

    bm25_rows = [
        BM25ChunkRow("c1", 1, "cybersecurity risk material adverse".split()),
        BM25ChunkRow("c2", 1, "supply chain disruption risk".split()),
        BM25ChunkRow("c3", 2, "legal proceedings note thirty".split()),
    ]
    bm25 = _FakeBM25Store(bm25_rows)

    pc = _FakePineconeStore([("c1", 1), ("c2", 1), ("c3", 2)])

    return pg, pc, bm25


def test_correct_chunk_wins_top5(corpus):
    pg, pc, bm25 = corpus
    embedder = _FakeEmbedder()
    reranker = FakeReranker()
    config = RetrievalConfig(rrf_k=60, dense_top_k=5, sparse_top_k=5, fusion_candidate_n=5, final_top_k=5)

    results = retrieve("cybersecurity risk", embedder, pg, pc, bm25, reranker, config=config)

    assert results, "expected non-empty evidence set"
    assert results[0].chunk_id == "c1"


def test_parent_expansion_returns_parent_text_not_child(corpus):
    pg, pc, bm25 = corpus
    embedder = _FakeEmbedder()
    reranker = FakeReranker()

    results = retrieve("cybersecurity risk", embedder, pg, pc, bm25, reranker)

    top = next(r for r in results if r.chunk_id == "c1")
    assert "supply chain" in top.parent_text  # parent text, not the narrow child text
    assert top.parent_text == "Full risk factors section: cybersecurity risk and supply chain risk both discussed at length."


def test_decoy_from_different_filing_ranks_lower(corpus):
    pg, pc, bm25 = corpus
    embedder = _FakeEmbedder()
    reranker = FakeReranker()

    results = retrieve("cybersecurity risk", embedder, pg, pc, bm25, reranker)
    ids_in_order = [r.chunk_id for r in results]

    assert ids_in_order.index("c1") < ids_in_order.index("c3")


def test_empty_index_returns_empty_evidence_set(corpus):
    pg, pc, bm25 = corpus
    embedder = _FakeEmbedder()
    reranker = FakeReranker()
    empty_pc = _FakePineconeStore([])
    empty_bm25 = _FakeBM25Store([])

    results = retrieve("anything", embedder, pg, empty_pc, empty_bm25, reranker)
    assert results == []