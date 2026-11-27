import csv, json, re

SRC = "data/eval_sets/golden_qa.v5.jsonl"
OUT = "data/eval_sets/golden_qa.v5b.jsonl"
SHEET = "docs/label_sheet_keyfacts.csv"

# ";" separates facts (ALL must appear), "|" separates alternatives (ANY one)
FACTS = {
 "g3_033": "masimo;itc|international trade commission;exclusion order|import",
 "g3_064": "chat;meet;collaborat",
 "g3_078": "45%|45 percent",
 "g3_103": "29%|29 percent",
 "g3_110": "11%;3%;decreas|declin|down",
 "g3_124": "1.5 billion|1.50 billion;101 million",
 "g3_128": "court of chancery;fiduciary;seven",
 "g3_132": "highly dependent;full time;spacex|space exploration",
 "g3_137": "growing|expand;global",
 "g3_142": "court of chancery;fiduciary;corporate waste|unjust enrichment",
 "g3_153": "7,500;tax credit",
 "g3_190": "next generation;in development|under development",
 "g3_210": "20 billion;half cash|half stock|cash and stock;1 billion|termination fee",
 "g3_223": "80,096|80.1 billion;22,841|22.8 billion;29%|29 percent",
 "g3_248": "automotive;replac",
 "g3_250": "2.7 billion|2,700;pre-tax|non-cash",
 "g3_268": "0.8 billion|800 million;1.1 billion|1,100 million",
 "g3_269": "dmv|department of motor vehicles;paus;pedestrian|hit-and-run|accident",
 "g3_271": "10.0 billion|10 billion;215 million|december 1, 2023|november 2023",
 "g3_280": "bard;duet ai|vertex ai|search generative experience",
 "g3_288": "expected credit loss;quarterly|controller",
 "g3_322": "2.17 billion|2,170;excess inventory|purchase obligations",
 "g3_326": "95.00|95 per share;tender offer|merger agreement",
 "g3_332": "june 8;28.2 billion|28,225;5.9 billion",
 "g3_343": "9.4 billion;5.7 billion;february",
}

norm = lambda s: re.sub(r"\s+", " ", s.lower())
chunks = {r["question_id"]: norm(r["gold_chunk_text"])
          for r in csv.DictReader(open(SHEET, encoding="utf-8-sig"))}

parsed = {}
for qid, spec in FACTS.items():
    facts = []
    for part in spec.split(";"):
        alts = [a.strip() for a in part.split("|") if a.strip()]
        facts.append(alts if len(alts) > 1 else alts[0])
        if qid in chunks and not any(a in chunks[qid] for a in alts):
            print(f"FLAG {qid}: not literally in chunk -> {part}")
    parsed[qid] = facts

n = 0
with open(SRC, encoding="utf-8") as fin, open(OUT, "w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        row = json.loads(line)
        if row["question_id"] in parsed:
            row["gold_key_facts"] = parsed[row["question_id"]]
            row["labeled_by"] = "claude_keyfacts"
            n += 1
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"applied {n} key-fact labels -> {OUT}")