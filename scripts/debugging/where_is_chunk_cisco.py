from dotenv import load_dotenv

load_dotenv()

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.retrieval.fusion import rrf_fuse

CIK, FY = "0000858877", 2023
PHRASE = "remaining performance obligations"
DECOY = "55:8:child:0005:0001"   # chunk the LLM cited wrongly
QUERIES = [
    "What were Cisco's total revenue in fiscal 2022 and remaining performance obligations at fiscal 2023 year-end?",
    "Cisco remaining performance obligations fiscal 2023",
    "remaining performance obligations",
]
FILTERS = {"cik": CIK, "fiscal_year": FY}

emb, pc, bm25, pg = SentenceTransformerEmbedder(), PineconeStore(), BM25Store(), PostgresStore()
fids = set(pg.get_filing_ids(CIK, FY))

# locate the chunk(s) that contain the phrase, across all items
targets = []
for item in ["1", "1A", "2", "7", "8"]:
    ids = pg.get_chunk_ids_by_item_key(fids, [item])
    recs = pg.get_chunks_by_ids(list(ids))
    targets += [cid for cid, r in recs.items() if PHRASE in r.content.lower()]
print("chunks containing phrase:", targets)
if not targets:
    raise SystemExit("phrase not in any stored chunk -> INGESTION/CHUNKING problem")
TARGET = targets[0]

def rank_of(hits):
    ids = [h.chunk_id for h in hits]
    return ids.index(TARGET) + 1 if TARGET in ids else None

print("\n== rank of target: dense / sparse / fused (top 200) ==")
for q in QUERIES:
    d = dense_search(q, emb, pc, top_k=200, filters=FILTERS)
    s = sparse_search(q, bm25, top_k=200, filing_ids=fids)
    f = rrf_fuse(d, s, k=60)
    print(f"dense={rank_of(d)!s:>5} sparse={rank_of(s)!s:>5} fused={rank_of(f)!s:>5}  {q[:70]}")

print("\n== reranker: target vs decoy ==")
recs = pg.get_chunks_by_ids([TARGET, DECOY])
cands = [RerankCandidate(cid, r.filing_id, r.content,
         parent_chunk_id=r.parent_chunk_id, child_text=r.content)
         for cid, r in recs.items()]
rr = CrossEncoderReranker()
for q in QUERIES:
    out = rr.rerank(q, cands, top_k=2)
    print(q[:60], [(h.chunk_id, round(h.rerank_score, 3)) for h in out])