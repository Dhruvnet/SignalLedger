"""
src/findocgpt/retrieval/retriever.py

Top-level: dense + sparse -> RRF fuse -> top-N candidates -> parent
expansion -> rerank -> top-K Evidence Set.

Requires PostgresStore.get_chunks_by_ids(chunk_ids) -> dict[str, ChunkRecord]
w/ .parent_chunk_id, .content. Does not exist yet -- add it (patch below).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from findocgpt.ingestion.embedder import Embedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import RerankCandidate, Reranker, RerankedHit
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

_DEFAULT_CONFIG_PATH = Path("configs/retrieval.yaml")


@dataclass(frozen=True)
class RetrievalConfig:
    rrf_k: int = 60
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_candidate_n: int = 20
    final_top_k: int = 5
    final_top_k_by_query_type: dict = None


def load_retrieval_config(path: Path = _DEFAULT_CONFIG_PATH) -> RetrievalConfig:
    if not path.exists():
        return RetrievalConfig()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    retrieval = raw.get("retrieval", {})
    fusion = raw.get("fusion", {})
    rerank = raw.get("rerank", {})
    return RetrievalConfig(
        rrf_k=fusion.get("rrf_k", 60),
        dense_top_k=retrieval.get("dense_top_k", 20),
        sparse_top_k=retrieval.get("sparse_top_k", 20),
        fusion_candidate_n=fusion.get("post_fusion_top_n", 20),
        final_top_k=rerank.get("final_top_k", 5),
        final_top_k_by_query_type=raw.get("rerank_by_query_type", {}),
    )

def _windowed_context(child_content: str, parent_content: str, max_chars: int = 1800) -> str:
    if len(parent_content) <= max_chars:
        return parent_content
    idx = parent_content.find(child_content[:60])  # anchor on start of child text
    if idx == -1:
        return child_content[:max_chars]  # fallback: just the child, no parent context
    start = max(0, idx - 300)
    end = min(len(parent_content), idx + len(child_content) + 300)
    return parent_content[start:end]

def retrieve(
    query: str,
    embedder: Embedder,
    pg: PostgresStore,
    pc: PineconeStore,
    bm25: BM25Store,
    reranker: Reranker,
    config: Optional[RetrievalConfig] = None,
    filters: Optional[dict] = None,
) -> list[RerankedHit]:
    config = config or RetrievalConfig()

    allowed_filing_ids: Optional[set[int]] = None
    if filters and filters.get("cik") and filters.get("fiscal_year"):
        ids = pg.get_filing_ids(filters["cik"], filters["fiscal_year"])
        allowed_filing_ids = set(ids)
        if not allowed_filing_ids:
            return []  # no ingested filing matches this cik/year at all
    elif filters and "filing_id" in filters:
        raw = filters["filing_id"]
        fid = raw["$eq"] if isinstance(raw, dict) else raw
        allowed_filing_ids = {fid}

    allowed_chunk_ids: Optional[set[str]] = None
    item_keys_raw = filters.get("item_key") if filters else None
    item_keys = (
        item_keys_raw.get("$in") if isinstance(item_keys_raw, dict) else item_keys_raw
    )
    if item_keys and allowed_filing_ids is not None:
        allowed_chunk_ids = pg.get_chunk_ids_by_item_key(allowed_filing_ids, item_keys)
        if not allowed_chunk_ids:
            return []  # no chunks match the requested section(s) at all

    dense_hits = dense_search(
        query, embedder, pc, top_k=config.dense_top_k, filters=filters
    )
    sparse_hits = sparse_search(
        query, bm25, top_k=config.sparse_top_k, filing_ids=allowed_filing_ids
    )

    # hard backstop: Pinecone's metadata filter is trusted but not blindly
    if allowed_filing_ids is not None:
        dense_hits = [h for h in dense_hits if h.filing_id in allowed_filing_ids]

    # section-level backstop: filter both legs down to the allowed
    # item_key's chunk_ids before fusion, not just filing_id/company.
    # Pinecone's metadata filter MAY already restrict by item_key if that
    # field was upserted into vector metadata -- verify this once; this
    # check is correct and necessary regardless, since BM25 has no
    # item_key metadata to filter on at all.
    if allowed_chunk_ids is not None:
        dense_hits = [h for h in dense_hits if h.chunk_id in allowed_chunk_ids]
        sparse_hits = [h for h in sparse_hits if h.chunk_id in allowed_chunk_ids]

    fused = rrf_fuse(dense_hits, sparse_hits, k=config.rrf_k)
    candidates = fused[: config.fusion_candidate_n]

    if not candidates:
        return []

    child_records = pg.get_chunks_by_ids([c.chunk_id for c in candidates])

    if allowed_filing_ids is not None:
        child_records = {
            cid: rec
            for cid, rec in child_records.items()
            if rec.filing_id in allowed_filing_ids
        }
    if allowed_chunk_ids is not None:
        child_records = {
            cid: rec for cid, rec in child_records.items() if cid in allowed_chunk_ids
        }

    parent_ids = {
        child_records[c.chunk_id].parent_chunk_id
        for c in candidates
        if c.chunk_id in child_records and child_records[c.chunk_id].parent_chunk_id
    }
    parent_records = pg.get_chunks_by_ids(list(parent_ids)) if parent_ids else {}

    rerank_candidates: list[RerankCandidate] = []
    for c in candidates:
        child = child_records.get(c.chunk_id)
        if child is None:
            continue
        parent = parent_records.get(child.parent_chunk_id)
        parent_text = _windowed_context(child.content, parent.content) if parent is not None else child.content
        rerank_candidates.append(RerankCandidate(c.chunk_id, c.filing_id, parent_text))

        # Dedup by parent: multiple sibling children of the same parent chunk
        # expand to IDENTICAL text (retriever always uses parent_text for
        # reranking/synthesis, see above) -- letting 2-3 siblings all survive
        # into top-5 wastes evidence slots on duplicate content instead of
        # diverse chunks. Confirmed live: a commercial-paper query got 3/5
        # slots burned on one parent's text, crowding out the actual relevant
        # section (balance-sheet commercial paper line item never surfaced).
        # Keep only the FIRST (highest-fused-rank) child per parent.
    seen_parents: set[str] = set()
    deduped_candidates: list[RerankCandidate] = []
    for rc in rerank_candidates:
        parent_id = child_records.get(rc.chunk_id)
        parent_key = parent_id.parent_chunk_id if parent_id else rc.chunk_id
        if parent_key in seen_parents:
            continue
        seen_parents.add(parent_key)
        deduped_candidates.append(rc)
        
    print(f"[{query[:40]}] pre-rerank candidates:", [c.chunk_id for c in deduped_candidates])
    
    # temporarily in retriever.py, right before reranker.rerank(...)
    for rc in deduped_candidates:
        if rc.chunk_id == "2:7:child:0000:0004":
            print("PARENT TEXT LENGTH:", len(rc.parent_text))
            print("PARENT TEXT:", rc.parent_text[:500])

    return reranker.rerank(query, deduped_candidates, top_k=config.final_top_k)
