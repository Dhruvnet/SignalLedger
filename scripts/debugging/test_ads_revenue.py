from dotenv import load_dotenv
load_dotenv()
from findocgpt.ingestion.embedder import SentenceTransformerEmbedder
from findocgpt.retrieval.dense import dense_search
from findocgpt.retrieval.rerank import CrossEncoderReranker, RerankCandidate
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.pinecone_store import PineconeStore
from findocgpt.storage.postgres_store import PostgresStore

TARGETS = ["33:7:child:0000:0001", "33:7:child:0000:0003", "33:7:child:0003:0002"]
DECOY = "33:1:child:0001:0000"   # Section 230 chunk that scored 0.993
QUERIES = [
    "How is Meta's advertising revenue generated?",
    "Meta advertising revenue ad impressions price per ad",
    "how Meta earns revenue from marketers",
]
FILTERS = {"cik": "0001326801", "fiscal_year": 2022}

emb, pc, bm25, pg = SentenceTransformerEmbedder(), PineconeStore(), BM25Store(), PostgresStore()
fids = set(pg.get_filing_ids(FILTERS["cik"], FILTERS["fiscal_year"]))

def rank(hits, cid):
    ids = [h.chunk_id for h in hits]
    return ids.index(cid) + 1 if cid in ids else None

for q in QUERIES:
    d = dense_search(q, emb, pc, top_k=200, filters=FILTERS)
    s = sparse_search(q, bm25, top_k=200, filing_ids=fids)
    print(q)
    for t in TARGETS:
        print(f"  {t}: dense={rank(d,t)} sparse={rank(s,t)}")

recs = pg.get_chunks_by_ids(TARGETS + [DECOY])
cands = [RerankCandidate(cid, r.filing_id, r.content,
         parent_chunk_id=r.parent_chunk_id, child_text=r.content)
         for cid, r in recs.items()]
rr = CrossEncoderReranker()
for q in QUERIES:
    out = rr.rerank(q, cands, top_k=len(cands))
    print(q, [(h.chunk_id, round(h.rerank_score, 3)) for h in out])