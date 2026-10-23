from dotenv import load_dotenv
load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

CIK, FY = "0001045810", 2022
WORD = "turnover"
Q = "What was NVIDIA's overall employee turnover rate?"

def rank(hits, cid):
    for i, h in enumerate(hits):
        if h.chunk_id == cid:
            return i + 1
    return None

with PostgresStore() as pg:
    pc, bm25, emb = PineconeStore(), BM25Store(), SentenceTransformerEmbedder()
    ids = set(pg.get_filing_ids(CIK, FY))
    fid = next(iter(ids))

    # scan sections where human-capital text could live
    found = []
    for item in ["1", "1A", "7", "8", "10", "11"]:
        cids = pg.get_chunk_ids_by_item_key(ids, [item])
        recs = pg.get_chunks_by_ids(list(cids))
        for cid, rec in recs.items():
            if WORD in rec.content.lower():
                found.append((cid, rec))
    print("chunks containing", WORD, ":", [c for c, _ in found])

    d = dense_search(Q, emb, pc, 200, {"filing_id": {"$eq": fid}})
    s = sparse_search(Q, bm25, 500, ids)
    f = rrf_fuse(d, s, k=60)
    for cid, rec in found:
        i = rec.content.lower().find(WORD)
        print(f"\n{cid}")
        print("  dense:", rank(d, cid), " sparse:", rank(s, cid), " fused:", rank(f, cid))
        print("  ...", rec.content[max(0, i - 150): i + 200].replace("\n", " "))