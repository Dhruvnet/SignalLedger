import random, re
from dotenv import load_dotenv
load_dotenv()
from findocgpt.storage.postgres_store import PostgresStore

KEEP = {"1", "1A", "1C", "2", "3", "7", "7A", "8"}
PER_FILING = 5
random.seed(11)


def ok(rec):
    t = rec.content
    if not (500 <= len(t) <= 3500) or getattr(rec, "item_key", None) not in KEEP:
        return False
    return sum(c.isalpha() for c in t) / len(t) >= 0.55


out = []
with PostgresStore() as pg:
    for f in pg.list_filings(status="complete"):
        ids = [c for c in pg.get_chunk_ids_for_filing(f["id"]) if ":child:" in c]
        random.shuffle(ids)
        recs = pg.get_chunks_by_ids(ids[:250])
        pool = [recs[c] for c in ids[:250] if c in recs and ok(recs[c])][:PER_FILING]
        for r in pool:
            text = re.sub(r"\s+", " ", r.content)[:1100]
            out.append(f"=== {r.chunk_id} | {f['ticker']} FY{f['fiscal_year']} | Item {r.item_key}\n{text}\n")

open("docs/golden_dump.txt", "w", encoding="utf-8").write("\n".join(out))
print(f"wrote {len(out)} chunks -> docs/golden_dump.txt")
