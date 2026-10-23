from dotenv import load_dotenv
load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

TARGET = "39:1:child:0002:0003"
CIK, FY = "0001045810", 2022
QUERIES = [
    "What was NVIDIA's overall employee turnover rate?",
    "NVIDIA employee turnover rate human capital",
]

def rank(hits, cid):
    for i, h in enumerate(hits):
        if h.chunk_id == cid:
            return i + 1
    return None

with PostgresStore() as pg:
    pc, bm25, emb = PineconeStore(), BM25Store(), SentenceTransformerEmbedder()
    ids = set(pg.get_filing_ids(CIK, FY))
    print("filing ids:", ids)

    rec = pg.get_chunks_by_ids([TARGET]).get(TARGET)
    print("in Postgres:", rec is not None)
    if rec:
        print("contains 'turnover':", "turnover" in rec.content.lower())
        print("snippet:", rec.content[:300].replace("\n", " "))

    fid = next(iter(ids))
    filters = {"filing_id": {"$eq": fid}}
    for q in QUERIES:
        d = dense_search(q, emb, pc, 200, filters)
        s = sparse_search(q, bm25, 500, ids)
        f = rrf_fuse(d, s, k=60)
        print(f"\nQ: {q}")
        print("  dense rank :", rank(d, TARGET), "of", len(d))
        print("  sparse rank:", rank(s, TARGET), "of", len(s))
        print("  fused rank :", rank(f, TARGET), "of", len(f))