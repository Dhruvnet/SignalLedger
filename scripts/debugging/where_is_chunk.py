from dotenv import load_dotenv

load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

TARGET = "3:8:child:0009:0000"
DECOY = "3:7:child:0002:0002"  # the 0.926 tax/revenue chunk
QUERIES = [
    "How much interest did Tesla capitalize in 2021?",
    "Tesla capitalized interest 2021",
    "capitalized interest",
    "we capitalized interest of $53 million",
]
FILTERS = {"cik": "0001318605", "fiscal_year": 2021}


def rank_of(hits):
    ids = [h.chunk_id for h in hits]
    return ids.index(TARGET) + 1 if TARGET in ids else None


emb, pc, bm25, pg = SentenceTransformerEmbedder(), PineconeStore(), BM25Store(), PostgresStore()
fids = set(pg.get_filing_ids(FILTERS["cik"], FILTERS["fiscal_year"]))

print("== rank of target in dense / sparse (top 200) ==")
for q in QUERIES:
    d = dense_search(q, emb, pc, top_k=200, filters=FILTERS)
    s = sparse_search(q, bm25, top_k=200, filing_ids=fids)
    print(f"dense={rank_of(d)!s:>5} sparse={rank_of(s)!s:>5}  {q}")

print("\n== reranker on target vs decoy, child text only ==")
recs = pg.get_chunks_by_ids([TARGET, DECOY])
cands = [
    RerankCandidate(cid, r.filing_id, r.content,
                    parent_chunk_id=r.parent_chunk_id, child_text=r.content)
    for cid, r in recs.items()
]
rr = CrossEncoderReranker()
for q in QUERIES:
    out = rr.rerank(q, cands, top_k=2)
    print(q, [(h.chunk_id, round(h.rerank_score, 3)) for h in out])