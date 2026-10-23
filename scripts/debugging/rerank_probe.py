import argparse
from dotenv import load_dotenv
load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.retrieval.fusion import rrf_fuse
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

ap = argparse.ArgumentParser()
ap.add_argument("--query", required=True)
ap.add_argument("--cik", required=True)
ap.add_argument("--fy", type=int, required=True)
ap.add_argument("--chunk", required=True, help="chunk_id that holds the answer")
ap.add_argument("--word", required=True, help="phrase inside that chunk, e.g. 'turnover rate'")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

with PostgresStore() as pg:
    pc, bm25, emb = PineconeStore(), BM25Store(), SentenceTransformerEmbedder()
    ids = set(pg.get_filing_ids(a.cik, a.fy))
    fid = next(iter(ids))
    d = dense_search(a.query, emb, pc, 20, {"filing_id": {"$eq": fid}})
    s = sparse_search(a.query, bm25, 20, ids)
    fused = rrf_fuse(d, s, k=60)[: a.n]
    recs = pg.get_chunks_by_ids([h.chunk_id for h in fused])

    rr = CrossEncoderReranker()
    rr._ensure_loaded()
    print("rerank model:", rr.model_name, "| max_length:", rr.max_length)

    tok = rr._model.tokenizer
    rec = pg.get_chunks_by_ids([a.chunk])[a.chunk]
    i = rec.content.lower().find(a.word.lower())
    print(f"target chars={len(rec.content)} tokens={len(tok.encode(rec.content))}")
    print(f"phrase at char {i}, token ~{len(tok.encode(rec.content[:i])) if i >= 0 else 'NOT FOUND'}")
    print("in fused top", a.n, ":", a.chunk in [h.chunk_id for h in fused])

    cands = [
        RerankCandidate(h.chunk_id, h.filing_id, recs[h.chunk_id].content,
                        child_text=recs[h.chunk_id].content)
        for h in fused if h.chunk_id in recs
    ]
    ranked = rr.rerank(a.query, cands, len(cands))
    for r, h in enumerate(ranked, 1):
        mark = "  <-- TARGET" if h.chunk_id == a.chunk else ""
        print(f"{r:2d}. {h.rerank_score:7.3f}  {h.chunk_id}{mark}")