import json
from findocgpt.eval.golden_qa import load_golden_qa
from findocgpt.storage.postgres_store import PostgresStore
from dotenv import load_dotenv

load_dotenv()

PER_Q = "data/eval_sets/ablation_per_question_v2.json"
GOLDEN = "data/eval_sets/golden_qa.v6.jsonl"


def parent_of(cid: str) -> str:
    # child: {filing}:{item}:child:{p}:{c}  ->  parent: {filing}:{item}:parent:{p}
    p = cid.split(":")
    if len(p) >= 5 and p[2] == "child":
        return f"{p[0]}:{p[1]}:parent:{p[3]}"
    return cid


def diagnose(gold_parents, got_parents):
    g_items = {":".join(g.split(":")[:2]) for g in gold_parents}
    g_files = {g.split(":")[0] for g in gold_parents}
    if any(":".join(c.split(":")[:2]) in g_items for c in got_parents):
        return "right Item, wrong chunk"
    if any(c.split(":")[0] in g_files for c in got_parents):
        return "right filing, wrong Item"
    return "wrong filing"


data = json.load(open(PER_Q))
gold = {q.question_id: q for q in load_golden_qa(GOLDEN)}
by = {name: {e["qid"]: e for e in evs} for name, evs in data.items()}
misses = [e["qid"] for e in data["full_pipeline"] if e["recall"] == 0.0]

pg = PostgresStore()
for qid in misses:
    q = gold[qid]
    gp = {parent_of(g) for g in q.gold_chunk_ids}
    print("=" * 80)
    print(qid, "|", q.query)
    print("GOLD:", sorted(gp))
    recs = pg.get_chunks_by_ids(sorted(gp))
    for gid, rec in recs.items():
        print("  GOLD TEXT", gid, "->", rec.content[:250].replace("\n", " "))
    for stage in ("naive_baseline", "sparse", "hybrid_rrf", "full_pipeline"):
        e = by[stage].get(qid)
        if not e:
            continue
        got = [parent_of(c) for c in e["ids"]]
        rank = [i + 1 for i, c in enumerate(got) if c in gp]
        print(f"  {stage:15s} gold_rank={rank or 'MISS'}  [{diagnose(gp, got)}]")
        print("     top5:", got[:5])