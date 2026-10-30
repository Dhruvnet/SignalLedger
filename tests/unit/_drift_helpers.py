import re
import zlib


def bow(texts):
    out = []
    for t in texts:
        v = [0.0] * 2048
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[zlib.crc32(w.encode()) % 2048] += 1.0
        out.append(v)
    return out


def ch(cid, text, item="1A", year=2022):
    return {"chunk_id": cid, "text": text, "item_key": item, "fiscal_year": year}