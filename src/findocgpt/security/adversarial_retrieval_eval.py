"""Adversarial retrieval eval — DESIGN.md §10.4.

BLOCKED. This measures Precision@5 degradation when keyword-stuffed
adversarial chunks are mixed into the corpus at ~2% density. That requires
an actual populated Pinecone index to degrade. There is currently zero
ingested data (per PROGRESS.md, Batch 6 was never really run). Writing
this against a fake/mocked Pinecone would produce a number that measures
nothing and would look like a real eval result in the ablation table if
someone didn't check. Not doing that.

Real signature this will have once ingestion exists:

    run_adversarial_retrieval_eval(
        retriever: retrieval.retriever.retrieve,
        clean_queries: list[LabeledQuery],   # from golden_qa.jsonl, Batch 11 —
                                              # doesn't exist yet either
        adversarial_chunks: list[dict],
        injection_density: float = 0.02,
    ) -> Precision@5 before/after comparison

Do not stub this with mocks and call it done.
"""
raise NotImplementedError(
    "blocked on real ingestion (Batch 6) + golden_qa.jsonl (Batch 11). "
    "See PROGRESS.md 'What's next'."
)