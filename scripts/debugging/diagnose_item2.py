from dotenv import load_dotenv

load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

CIK, FY = "0001018724", 2022
QUERIES = [
    "What is Amazon's physical-store footprint?",
    "Amazon properties square feet physical stores",
    "physical stores square footage owned leased",
]
DECOYS = ["27:9A:child:0000:0001", "27:15:child:0000:0001"]
FILTERS = {"cik": CIK, "fiscal_year": FY}

emb, pc, bm25, pg = (
    SentenceTransformerEmbedder(),
    PineconeStore(),
    BM25Store(),
    PostgresStore(),
)
fids = set(pg.get_filing_ids(CIK, FY))
ids = sorted(pg.get_chunk_ids_by_item_key(fids, ["2"]))
print("item 2 chunk ids:", ids)
targets = [i for i in ids if ":child:" in i]
recs = pg.get_chunks_by_ids(targets + DECOYS)
for t in targets:
    print("\n--- TARGET TEXT ---\n", recs[t].content[:1500])


def rank_of(hits, cid):
    order = [h.chunk_id for h in hits]
    return order.index(cid) + 1 if cid in order else None


print("\n== rank in dense / sparse (top 200) ==")
for q in QUERIES:
    d = dense_search(q, emb, pc, 200, FILTERS)
    s = sparse_search(q, bm25, 200, fids)
    for t in targets:
        print(f"dense={rank_of(d, t)!s:>5} sparse={rank_of(s, t)!s:>5} {t} | {q}")

print("\n== reranker: target vs decoys ==")
cands = [
    RerankCandidate(
        cid, r.filing_id, r.content,
        parent_chunk_id=r.parent_chunk_id, child_text=r.content,
    )
    for cid, r in recs.items()
]
rr = CrossEncoderReranker()
for q in QUERIES:
    out = rr.rerank(q, cands, top_k=len(cands))
    print(q, [(h.chunk_id, round(h.rerank_score, 3)) for h in out])