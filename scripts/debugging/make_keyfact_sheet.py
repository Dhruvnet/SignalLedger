from dotenv import load_dotenv
load_dotenv()
import argparse, csv, json, random
from findocgpt.storage.postgres_store import PostgresStore

ap = argparse.ArgumentParser()
ap.add_argument("--golden", default="data/eval_sets/golden_qa.v5.jsonl")
ap.add_argument("--out", default="docs/label_sheet_keyfacts.csv")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
pool = [r for r in rows if r.get("category") == "semantic_paraphrase"
        and (r.get("split") or "dev") == "test"
        and not (r.get("gold_answer_summary") or "").strip()
        and not r.get("gold_key_facts")]
random.Random(args.seed).shuffle(pool)
pick = sorted(pool[: args.n], key=lambda r: r["question_id"])
pg = PostgresStore()
with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["question_id", "company", "fiscal_years", "query",
                "gold_chunk_ids", "gold_chunk_text", "gold_key_facts"])
    for r in pick:
        ids = r["gold_chunk_ids"]
        recs = pg.get_chunks_by_ids(ids)
        text = "\n\n---\n\n".join(f"[{k}]\n{v.content}" for k, v in recs.items())
        w.writerow([r["question_id"], r["company"], r["fiscal_years"],
                    r["query"], ";".join(ids), text, ""])
print(f"wrote {len(pick)} rows -> {args.out}")