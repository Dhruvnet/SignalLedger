from dotenv import load_dotenv; load_dotenv()
from findocgpt.storage.bm25_store import BM25Store, _tokenize
from findocgpt.storage.postgres_store import PostgresStore

pg, bm25 = PostgresStore(), BM25Store()
ids = list(bm25._data.keys())
print("bm25 chunks:", len(ids))
missing = 0
for i in range(0, len(ids), 500):
    batch = ids[i : i + 500]
    recs = pg.get_chunks_by_ids(batch)
    for cid in batch:
        rec = recs.get(cid)
        if rec is None:
            missing += 1
            continue
        bm25._data[cid]["tokens"] = _tokenize(rec.content)
bm25._save()
print("rebuilt:", len(ids) - missing, "| not in postgres:", missing)