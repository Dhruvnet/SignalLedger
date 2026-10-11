import argparse, json, re
from dotenv import load_dotenv
load_dotenv()
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.eval.gold_matching import parse_chunk_id

NUM = re.compile(r"\d[\d,]*\.?\d*")
WORD = re.compile(r"[a-z]{5,}")


def nums(s):
    return {m.replace(",", "").rstrip(".") for m in NUM.findall(s)} - {""}


def evidence_ok(summary, content):
    sn = nums(summary)
    if sn:
        return bool(sn & nums(content)), f"numbers {sorted(sn)}"
    words = set(WORD.findall(summary.lower()))
    if not words:
        return True, "nothing checkable"
    c = content.lower()
    frac = sum(1 for w in words if w in c) / len(words)
    return frac >= 0.5, f"word overlap {frac:.0%}"


def norm(x):
    return str(x).lstrip("0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/eval_sets/golden_qa.jsonl")
    ap.add_argument("--out", default="docs/golden_audit.txt")
    a = ap.parse_args()

    pg = PostgresStore()
    rows = [json.loads(l) for l in open(a.file, encoding="utf-8") if l.strip()]
    gold_ids = sorted({g for r in rows for g in r["gold_chunk_ids"]})
    chunks = pg.get_chunks_by_ids(gold_ids) if gold_ids else {}
    fids = {parse_chunk_id(g).filing_id for g in gold_ids if parse_chunk_id(g)}
    cik_of = pg.get_cik_for_filing_ids(fids) if fids else {}
    fy_of = pg.get_fiscal_years_for_filing_ids(fids) if fids else {}

    out, bad, total = [], 0, 0
    for r in rows:
        if not r["gold_chunk_ids"]:
            continue
        total += 1
        hard, evid = [], []
        for g in r["gold_chunk_ids"]:
            ref, rec = parse_chunk_id(g), chunks.get(g)
            if ref is None or rec is None:
                hard.append(f"{g}: MISSING in db")
                continue
            if norm(cik_of.get(ref.filing_id)) != norm(r.get("cik")):
                hard.append(f"{g}: wrong company (db cik {cik_of.get(ref.filing_id)})")
            fy = fy_of.get(ref.filing_id)
            if r.get("fiscal_years") and fy not in r["fiscal_years"]:
                hard.append(f"{g}: FY{fy} not in {r['fiscal_years']}")
            ok, why = evidence_ok(r["gold_answer_summary"], rec.content)
            evid.append((ok, why, rec.content[:150].replace("\n", " ")))
        if evid and not any(e[0] for e in evid):
            hard.append(f"answer not found in any gold chunk ({evid[0][1]})")
        if hard:
            bad += 1
            out.append(f"FIX {r['question_id']} | {r['query']}")
            out += [f"    - {h}" for h in hard]
            out += [f"    chunk: {e[2]}" for e in evid[:2]]
    out.append(f"\n{bad} of {total} answerable rows need fixing")
    text = "\n".join(out)
    open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
