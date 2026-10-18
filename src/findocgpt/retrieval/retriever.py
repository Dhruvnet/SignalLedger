# v2 final
"""
src/findocgpt/retrieval/retriever.py

Top-level: dense + sparse -> RRF fuse -> top-N candidates -> parent
expansion -> rerank -> top-K Evidence Set.

Requires PostgresStore.get_chunks_by_ids(chunk_ids) -> dict[str, ChunkRecord]
w/ .parent_chunk_id, .content. Does not exist yet -- add it (patch below).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import time
import yaml
import sys
import logging
from findocgpt.ingestion.embedder import Embedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import RerankCandidate, Reranker, RerankedHit
from findocgpt.retrieval.sparse import sparse_search, concept_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore
from concurrent.futures import ThreadPoolExecutor as _TPool
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path("configs/retrieval.yaml")


@dataclass(frozen=True)
class RetrievalConfig:
    rrf_k: int = 60
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_candidate_n: int = 20
    final_top_k: int = 5
    use_search_hint: bool = True
    # default_factory, not None: supervisor.py calls
    # config.final_top_k_by_query_type.get(...) -- None crashed with
    # AttributeError whenever configs/retrieval.yaml was missing/unreadable
    # (RetrievalConfig() fallback) or had no rerank_by_query_type block.
    final_top_k_by_query_type: dict = field(default_factory=dict)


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
        use_search_hint=retrieval.get("use_search_hint", True),
        # or {} catches the case where the key exists but is explicitly null
        # in YAML -- raw.get("rerank_by_query_type", {}) would return None
        # in that case, crashing supervisor.py's .get() call downstream.
        final_top_k_by_query_type=raw.get("rerank_by_query_type") or {},
    )


def retrieve(
    query: str,
    embedder: Embedder,
    pg: PostgresStore,
    pc: PineconeStore,
    bm25: BM25Store,
    reranker: Reranker,
    config: Optional[RetrievalConfig] = None,
    filters: Optional[dict] = None,
    concept: Optional[str] = None,
    query_type: Optional[str] = None,
    section_hint: Optional[str] = None,
    rerank_query: Optional[str] = None,
) -> list[RerankedHit]:
    config = config or RetrievalConfig()

    allowed_filing_ids: Optional[set[int]] = None
    if filters and filters.get("cik") and filters.get("fiscal_year"):
        ids = pg.get_filing_ids(filters["cik"], filters["fiscal_year"])
        allowed_filing_ids = set(ids)
        if not allowed_filing_ids:
            return []  # no ingested filing matches this cik/year at all
    # NOTE: filing_id direct-filter branch removed -- all callers resolve via
    # cik + fiscal_year. filing_id is an internal ID, never passed as a raw
    # filter from supervisor.py or tool_bindings.py.

    allowed_chunk_ids: Optional[set[str]] = None
    item_keys_raw = filters.get("item_key") if filters else None
    item_keys = (
        item_keys_raw.get("$in") if isinstance(item_keys_raw, dict) else item_keys_raw
    )
    if item_keys and allowed_filing_ids is not None:
        allowed_chunk_ids = pg.get_chunk_ids_by_item_key(allowed_filing_ids, item_keys)
        if not allowed_chunk_ids:
            return []  # no chunks match the requested section(s) at all

    # dense_hits = dense_search(
    #     query, embedder, pc, top_k=config.dense_top_k, filters=filters
    # )
    # sparse_hits = sparse_search(
    #     query, bm25, top_k=config.sparse_top_k, filing_ids=allowed_filing_ids
    # )
    t0 = time.perf_counter()
    with _TPool(max_workers=2) as _pool:

        _dense_f = _pool.submit(
            dense_search, query, embedder, pc, config.dense_top_k, filters
        )
        _sparse_f = _pool.submit(
            sparse_search, query, bm25, config.sparse_top_k, allowed_filing_ids
        )
        dense_hits = _dense_f.result()
        sparse_hits = _sparse_f.result()
        # log.warning("[T] dense+sparse %.2fs (d=%d s=%d)",
        #         time.perf_counter() - t0, len(dense_hits), len(sparse_hits))

    # Add deterministic concept lookup for numeric queries
    # Add deterministic concept lookup for numeric queries
    # concept_hits: list = []

    # FORCE DEBUG OUTPUT

    # print(f"\n{'='*80}", file=sys.stderr)
    # print(f"DEBUG retriever.py concept_search check:", file=sys.stderr)
    # print(f"  query_type = {query_type!r}", file=sys.stderr)
    # print(f"  concept = {concept!r}", file=sys.stderr)
    # print(f"  allowed_filing_ids = {allowed_filing_ids}", file=sys.stderr)
    # print(f"  Check result: query_type=='numeric': {query_type=='numeric'}", file=sys.stderr)
    # print(f"  Check result: concept is not None: {concept is not None}", file=sys.stderr)
    # print(f"  Check result: allowed_filing_ids is not empty: {bool(allowed_filing_ids)}", file=sys.stderr)
    # print(f"{'='*80}\n", file=sys.stderr)

    # if query_type == "numeric" and concept and allowed_filing_ids:
    #     print(f">>> CALLING concept_search with concept={concept}", file=sys.stderr)
    #     concept_hits = concept_search(concept, pg, allowed_filing_ids)
    #     print(f">>> concept_search returned {len(concept_hits)} hits", file=sys.stderr)
    #     log.warning(f"CONCEPT {concept} → {len(concept_hits)} hits")

    # Deterministic concept lookup for numeric queries
    concept_hits: list = []
    if query_type == "numeric" and concept and allowed_filing_ids:
        concept_hits = concept_search(
            concept,
            pg,
            allowed_filing_ids,
            preferred_sections=[section_hint] if section_hint else None,
        )
        log.info(
            "CONCEPT %s -> %d hits: %s",
            concept,
            len(concept_hits),
            [c.chunk_id for c in concept_hits],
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

    # Merge concept hits before truncating to fusion_candidate_n
    from findocgpt.retrieval.fusion import FusedHit

    concept_ids = {c.chunk_id for c in concept_hits}
    concept_fused = [
        FusedHit(
            chunk_id=c.chunk_id,
            filing_id=c.filing_id,
            rrf_score=1.0,
            sources=("concept",),
        )
        for c in concept_hits
    ]
    # concept hits FIRST so truncation can't cut them; no `if fused` gate
    all_hits = concept_fused + list(fused)

    seen: set[str] = set()
    merged = []
    for h in all_hits:
        if h.chunk_id not in seen:
            seen.add(h.chunk_id)
            merged.append(h)
    candidates = merged[: config.fusion_candidate_n]

    if not candidates:
        return []

    t0 = time.perf_counter()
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
    # log.warning("[T] pg fetch %.2fs", time.perf_counter() - t0)

    rerank_candidates: list[RerankCandidate] = []
    for c in candidates:
        child = child_records.get(c.chunk_id)
        if child is None:
            continue
        parent = parent_records.get(child.parent_chunk_id)
        parent_text = parent.content if parent is not None else child.content
        rerank_candidates.append(
            RerankCandidate(
                c.chunk_id,
                c.filing_id,
                parent_text,
                parent_chunk_id=child.parent_chunk_id,
                child_text=child.content,
            )
        )
    if not rerank_candidates:
        return []

    # Rerank every child on its OWN text, THEN keep best child per parent.
    t0 = time.perf_counter()
    ranked = reranker.rerank(query, rerank_candidates, top_k=len(rerank_candidates))
    # log.warning(
    #     "[T] rerank n=%d %.2fs", len(rerank_candidates), time.perf_counter() - t0
    # )
    # _tgt = "39:1:child:0002:0003"
    # log.warning(
    #     "[DBG] dense_rank=%s sparse_rank=%s fused_rank=%s q=%r",
    #     next((i for i, h in enumerate(dense_hits) if h.chunk_id == _tgt), None),
    #     next((i for i, h in enumerate(sparse_hits) if h.chunk_id == _tgt), None),
    #     next((i for i, h in enumerate(fused) if h.chunk_id == _tgt), None),
    #     query[:90],
    # )
    final: list[RerankedHit] = []
    seen_parents: set[str] = set()

    def _take(hit) -> None:
        key = hit.parent_chunk_id or hit.chunk_id
        if key in seen_parents:
            return
        seen_parents.add(key)
        final.append(hit)

    for hit in ranked:  # pin deterministic concept hits first
        if hit.chunk_id in concept_ids:
            _take(hit)
    for hit in ranked:  # then fill remaining slots by rerank score
        if len(final) >= config.final_top_k:
            break
        _take(hit)
    return final
