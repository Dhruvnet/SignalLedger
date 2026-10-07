"""
src/findocgpt/retrieval/sparse.py

Sparse (BM25) leg. BM25Store only persists tokenized text (Batch 5
docstring) -- actual rank_bm25.BM25Okapi index built here, in memory.

Requires BM25Store.get_all_chunks() -> list[row] w/ .chunk_id, .filing_id,
.tokens (list[str]).

Index cached, rebuilt only when store's row count changes. Fine at
portfolio scale; flag before real corpus growth.

filing_ids filter added: previously this leg ignored company/year scoping
entirely while dense_search respected it, so RRF fusion could pull in
sparse hits from any company/year in the corpus regardless of what was
asked. Filtering is applied post-score (not by rebuilding a scoped index
per query) so the cached BM25Okapi index stays intact and latency doesn't
regress.
"""

from __future__ import annotations

from typing import Optional

from rank_bm25 import BM25Okapi

from findocgpt.retrieval.dense import RetrievalHit
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.postgres_store import PostgresStore

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Must match BM25Store's tokenizer exactly (storage/bm25_store.py) --
    was text.lower().split(), diverged from indexer's regex tokenizer,
    silently broke matching on any punctuation-adjacent term. Fixed to
    reuse the same regex."""
    return _TOKEN_RE.findall(text.lower())


def concept_search(
    concept: str,
    pg,
    filing_ids: set[int],
    preferred_sections: list[str] | None = None,
):
    """
    ILIKE search for concept keywords in child chunks.
    Numeric queries MUST find the sentence even if embeddings fail.
    """
    kw_map = {
        "interest_capitalized": ["capitalized interest"],
        "interest_income": ["interest income", "investment income"],
        "interest_expense": ["interest expense", "interest paid"],
        "revenue": ["revenue", "net sales", "total revenue"],
        "net_income": ["net income", "net earnings"],
        "total_assets": ["total assets"],
        "total_liabilities": ["total liabilities"],
        "stockholders_equity": ["stockholders' equity", "shareholders' equity"],
        "cash_equivalents": ["cash and cash equivalents"],
        "operating_cash_flow": ["operating activities", "cash from operations"],
        "shares_outstanding": ["shares outstanding", "common stock outstanding"],
    }
    keywords = kw_map.get(concept, [])
    if not keywords or not filing_ids:
        return []
    
    import os
    import psycopg
    from psycopg import sql
    from dotenv import load_dotenv
    load_dotenv()
    
    # Use sql.SQL with sql.Literal to avoid % interpretation
    conditions = []
    for kw in keywords:
        pattern = f"%{kw}%"
        conditions.append(
            sql.SQL("LOWER(c.content) LIKE LOWER({})").format(sql.Literal(pattern))
        )
    
    conditions_clause = sql.SQL(" OR ").join(conditions)
    
    if preferred_sections:
        order_clause = sql.SQL(
            "ORDER BY CASE WHEN c.item_key = ANY({preferred}) THEN 0 ELSE 1 END, c.chunk_id LIMIT 5"
        ).format(preferred=sql.Literal(preferred_sections))
    else:
        order_clause = sql.SQL("ORDER BY c.chunk_id LIMIT 20")

    query = sql.SQL("""
        SELECT c.chunk_id, c.filing_id, c.content
        FROM chunks c
        WHERE c.chunk_type = 'child'
          AND c.filing_id = ANY({filing_ids})
          AND ({conditions})
        {order_clause}
    """).format(
        filing_ids=sql.Literal(list(filing_ids)),
        conditions=conditions_clause,
        order_clause=order_clause,
    )

    with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
        rows = conn.execute(query).fetchall()
    
    return [RetrievalHit(chunk_id=r[0], filing_id=r[1], score=10.0, source="concept") for r in rows]
class BM25Index:
    def __init__(self, bm25: BM25Okapi, chunk_ids: list[str], filing_ids: list[int]):
        self._bm25 = bm25
        self._chunk_ids = chunk_ids
        self._filing_ids = filing_ids

    def search(
        self,
        query: str,
        top_k: int,
        filing_ids: Optional[set[int]] = None,
    ) -> list[RetrievalHit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        hits: list[RetrievalHit] = []
        for i in ranked:
            if scores[i] <= 0:
                # scores are sorted descending -- once we hit a non-positive
                # score nothing further in `ranked` can qualify either
                break
            if filing_ids is not None and self._filing_ids[i] not in filing_ids:
                continue
            hits.append(
                RetrievalHit(self._chunk_ids[i], self._filing_ids[i], float(scores[i]), "sparse")
            )
            if len(hits) >= top_k:
                break
        return hits


_cached_index: Optional[BM25Index] = None
_cached_row_count: int = -1


def build_bm25_index(bm25: BM25Store, force_rebuild: bool = False) -> BM25Index:
    global _cached_index, _cached_row_count
    rows = bm25.get_all_chunks()
    if not force_rebuild and _cached_index is not None and _cached_row_count == len(rows):
        return _cached_index

    corpus = [row.tokens for row in rows]
    chunk_ids = [row.chunk_id for row in rows]
    filing_ids = [row.filing_id for row in rows]

    if not corpus:
        _cached_index = BM25Index(None, [], [])
    else:
        _cached_index = BM25Index(BM25Okapi(corpus), chunk_ids, filing_ids)
    _cached_row_count = len(rows)
    return _cached_index

def sparse_search(
    query: str,
    bm25: BM25Store,
    top_k: int = 20,
    filing_ids: Optional[set[int]] = None,
) -> list[RetrievalHit]:
    return build_bm25_index(bm25).search(query, top_k, filing_ids=filing_ids)