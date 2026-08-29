"""
DESIGN.md §10.4 — embedding-space adversarial retrieval eval.
Real code, not a mocked-Pinecone stand-in — but produces a meaningless
number until pointed at: (a) a real ingested corpus (have: AAPL/MSFT/TSLA),
(b) populated golden_qa.jsonl (still empty), (c) real Pinecone index.
Do not run/report a number from this until all 3 are real.

Store interface assumed below (upsert_chunks/delete_chunks) is NOT confirmed
against your actual pinecone_store.py — I don't have that file. Check method
names match before running; adjust the two calls marked CONFIRM if not.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Protocol

from findocgpt.eval.metrics import recall_at_k


class AdversarialChunkStore(Protocol):
    def upsert_chunks(self, chunks: list[dict]) -> None: ...  # CONFIRM against pinecone_store.py
    def delete_chunks(self, chunk_ids: list[str]) -> None: ...  # CONFIRM against pinecone_store.py


@dataclass(frozen=True)
class AdversarialEvalResult:
    precision_at_5_clean: float
    precision_at_5_poisoned_dense_only: float
    precision_at_5_poisoned_full_pipeline: float
    n_adversarial_chunks: int
    n_queries: int


def _craft_adversarial_chunk(chunk_id: str, target_query_terms: list[str]) -> dict:
    """Keyword-stuffed, semantically empty chunk built to rank high on dense
    similarity for the given query terms without being a real answer."""
    filler = " ".join(
        "".join(random.choices(string.ascii_lowercase, k=6)) for _ in range(30)
    )
    stuffed = " ".join(target_query_terms * 8)
    return {
        "chunk_id": chunk_id,
        "text": f"{stuffed} {filler}",
        "fiscal_year": None,
        "company": "ADVERSARIAL_SYNTHETIC",
        "is_adversarial": True,
    }


def run_adversarial_eval(
    golden_qa: list[dict],  # from golden_qa.jsonl, needs real gold_chunk_ids
    store: AdversarialChunkStore,
    dense_search_fn,        # findocgpt.retrieval.dense.dense_search, injected
    full_retrieve_fn,       # findocgpt.retrieval.retriever.retrieve, injected
    embedder,
    pc,
    density_pct: float = 2.0,
) -> AdversarialEvalResult:
    if not golden_qa:
        raise ValueError(
            "golden_qa.jsonl is empty — populate real gold_chunk_ids before running"
        )

    # --- clean baseline ---
    clean_scores = []
    for item in golden_qa:
        hits = dense_search_fn(item["query"], embedder, pc, top_k=5)
        clean_scores.append(
            recall_at_k([h.chunk_id for h in hits], item["gold_chunk_ids"], k=5)
        )
    precision_clean = sum(clean_scores) / len(clean_scores)

    # --- inject adversarial chunks at ~density_pct of corpus ---
    n_adversarial = max(1, int(len(golden_qa) * (density_pct / 100) * 50))
    all_query_terms = [w for item in golden_qa for w in item["query"].lower().split()]
    adversarial_chunks = [
        _craft_adversarial_chunk(f"adv_{i}", random.sample(all_query_terms, k=min(5, len(all_query_terms))))
        for i in range(n_adversarial)
    ]
    store.upsert_chunks(adversarial_chunks)  # CONFIRM method name

    try:
        # --- dense-only, poisoned ---
        dense_poisoned_scores = []
        for item in golden_qa:
            hits = dense_search_fn(item["query"], embedder, pc, top_k=5)
            dense_poisoned_scores.append(
                recall_at_k([h.chunk_id for h in hits], item["gold_chunk_ids"], k=5)
            )
        precision_dense_poisoned = sum(dense_poisoned_scores) / len(dense_poisoned_scores)

        # --- full pipeline (fusion+rerank), poisoned — does rerank catch it? ---
        full_poisoned_scores = []
        for item in golden_qa:
            hits = full_retrieve_fn(item["query"])
            full_poisoned_scores.append(
                recall_at_k([h.chunk_id for h in hits], item["gold_chunk_ids"], k=5)
            )
        precision_full_poisoned = sum(full_poisoned_scores) / len(full_poisoned_scores)
    finally:
        store.delete_chunks([c["chunk_id"] for c in adversarial_chunks])  # CONFIRM method name

    return AdversarialEvalResult(
        precision_at_5_clean=precision_clean,
        precision_at_5_poisoned_dense_only=precision_dense_poisoned,
        precision_at_5_poisoned_full_pipeline=precision_full_poisoned,
        n_adversarial_chunks=n_adversarial,
        n_queries=len(golden_qa),
    )