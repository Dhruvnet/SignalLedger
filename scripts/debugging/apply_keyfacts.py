import argparse, csv, json

ap = argparse.ArgumentParser()
ap.add_argument("--sheet", default="docs/label_sheet_keyfacts.csv")
ap.add_argument("--golden", default="data/eval_sets/golden_qa.v5.jsonl")
ap.add_argument("--out", default="data/eval_sets/golden_qa.v5b.jsonl")
args = ap.parse_args()

sheet = {r["question_id"]: r for r in csv.DictReader(open(args.sheet, encoding="utf-8-sig"))}
n = 0
with open(args.golden, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        row = json.loads(line)
        s = sheet.get(row["question_id"])
        if s and s["gold_key_facts"].strip():
            facts = []
            for part in s["gold_key_facts"].split(";"):
                alts = [a.strip() for a in part.split("|") if a.strip()]
                if alts:
                    facts.append(alts if len(alts) > 1 else alts[0])
            row["gold_key_facts"] = facts
            row["labeled_by"] = "human_keyfacts"
            n += 1
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"applied {n} key-fact labels -> {args.out}")