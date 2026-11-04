from dotenv import load_dotenv; load_dotenv()
from findocgpt.retrieval.sparse import sparse_search
from findocgpt.storage.bm25_store import BM25Store
from findocgpt.storage.postgres_store import PostgresStore

pg, bm = PostgresStore(), BM25Store()
fids = set(pg.get_filing_ids("0000789019", 2020))
hits = sparse_search("What was Microsoft's employee count?", bm, 50, fids)
ids = [h.chunk_id for h in hits]
tgt = "1:1:child:0004:0000"
print("sparse rank:", ids.index(tgt) + 1 if tgt in ids else "NOT IN TOP 50")