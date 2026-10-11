import argparse, json, os, re, time
import requests
from findocgpt.eval.gold_matching import parent_key

NUM = re.compile(r"\d[\d,]*\.?\d*")
WORD = re.compile(r"[a-z]{5,}")


def numeric_ok(answer, value):
    for m in NUM.findall(answer):
        try:
            n = float(m.replace(",", "").rstrip("."))
        except ValueError:
            continue
        for k in (1, 1e3, 1e6, 1e9):
            if abs(n * k - value) <= 0.01 * max(value, 1):
                return True
    return False


def text_ok(answer, summary):
    words = set(WORD.findall(summary.lower()))
    if not words:
        return True
    a = answer.lower()
    return sum(w in a for w in words) / len(words) >= 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/eval_sets/golden_qa.v2.jsonl")
    ap.add_argument("--url", default="http://localhost:8000/research")
    ap.add_argument("--out", default="data/eval_sets/e2e_v2_results.jsonl")
    ap.add_argument("--sleep", type=float, default=15.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    if a.limit:
        qs = qs[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["question_id"] for l in open(a.out, encoding="utf-8") if l.strip()}

    with open(a.out, "a", encoding="utf-8") as fh:
        for q in qs:
            if q["question_id"] in done:
                continue
            t0 = time.time()
            try:
                r = requests.post(a.url, json={"query": q["query"]}, timeout=240)
                r.raise_for_status()
                d = r.json()
                err = None
            except Exception as e:
                d, err = {}, repr(e)[:200]
            ans = d.get("answer") or ""
            cites = d.get("citations") or []
            gold_pk = {parent_key(g) for g in q["gold_chunk_ids"]} - {None}
            row = {
                "question_id": q["question_id"],
                "category": q["category"],
                "answered": bool(ans) and "not found" not in ans.lower(),
                "verified": d.get("partial_result") is False,
                "cite_hit": any(parent_key(c) in gold_pk for c in cites),
                "answer_ok": (
                    numeric_ok(ans, q["gold_numeric_value"])
                    if q.get("gold_numeric_value")
                    else text_ok(ans, q["gold_answer_summary"])
                ),
                "secs": round(time.time() - t0, 1),
                "error": err,
                "answer": ans,
            }
            row["strict_pass"] = all(row[k] for k in ("answered", "verified", "cite_hit", "answer_ok"))
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(q["question_id"], {k: row[k] for k in ("answered", "verified", "cite_hit", "answer_ok")}, row["secs"], flush=True)
            time.sleep(a.sleep)

    rows = [json.loads(l) for l in open(a.out, encoding="utf-8") if l.strip()]
    n = len(rows)
    print(f"\nn={n}")
    for k in ("answered", "verified", "cite_hit", "answer_ok", "strict_pass"):
        print(f"{k:12s} {sum(r[k] for r in rows) / n:.3f}")


if __name__ == "__main__":
    main()
