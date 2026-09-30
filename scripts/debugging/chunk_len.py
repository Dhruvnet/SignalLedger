import os
import psycopg
from dotenv import load_dotenv

load_dotenv()
ids = ["3:8:child:0009:0000", "3:8:child:0008:0000", "3:8:child:0006:0003"]
with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as c:
    rows = c.execute(
        "SELECT chunk_id, content FROM chunks WHERE chunk_id = ANY(%s)", (ids,)
    ).fetchall()
for cid, txt in rows:
    i = txt.lower().find("capitalized interest")
    pos = len(txt[:i].split()) if i >= 0 else None
    print(cid, "words:", len(txt.split()), "phrase_at_word:", pos)