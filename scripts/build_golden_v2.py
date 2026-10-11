import argparse, json, math, os, random, re, time
from dotenv import load_dotenv

load_dotenv()
from groq import Groq
from findocgpt.storage.postgres_store import PostgresStore

MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
KEEP_ITEMS = {"1", "1A", "1C", "2", "3", "7", "7A", "8"}
STYLES = {
    "lexical": "Reuse the passage's own key terms in the question.",
    "paraphrase": "Describe the concept in different words than the passage uses.",
}
TAIL = (
    '\n\nReturn JSON only: {"ok": true, "question": "...", "answer": "under 25 words", '
    '"evidence": "exact verbatim quote of 5-20 words copied from the passage that proves the answer"}\n'
    "If the passage is boilerplate, a table of contents, a signature block, or has no specific fact, "
    'return {"ok": false}.'
)


def norm(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def usable(rec):
    t = rec.content
    if not (500 <= len(t) <= 4000):
        return False
    if getattr(rec, "item_key", None) not in KEEP_ITEMS:
        return False
    return sum(c.isalpha() for c in t) / len(t) >= 0.6


def ask(client, f, rec, style):
    head = (
        "You write evaluation questions for a retrieval test over SEC 10-K filings.\n"
        f"Company: {f.get('ticker')}, fiscal year {f.get('fiscal_year')}, Item {rec.item_key}.\n"
        "Write ONE question that:\n"
        "- is answered by this passage alone\n"
        "- names the company and the fiscal year\n"
        "- asks for a specific fact that generic 10-K text would not contain\n"
        f"- {STYLES[style]}\n\nPASSAGE:\n"
    )
    prompt = head + rec.content[:1400] + TAIL
    for _ in range(2):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            return json.loads(r.choices[0].message.content)
        except Exception as e:
            print("   GROQ ERR:", repr(e)[:300], flush=True)
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(30)
                continue
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="data/eval_sets/golden_qa.v2.jsonl")
    ap.add_argument("--sleep", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    random.seed(a.seed)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    rows = []
    with PostgresStore() as pg:
        filings = pg.list_filings(status="complete")
        quota = math.ceil(a.n / len(filings))
        for f in filings:
            ids = [c for c in pg.get_chunk_ids_for_filing(f["id"]) if ":child:" in c]
            random.shuffle(ids)
            ids = ids[:300]
            recs = pg.get_chunks_by_ids(ids)
            pool = [recs[c] for c in ids if c in recs and usable(recs[c])]
            got, tries = 0, 0
            for rec in pool:
                if got >= quota or tries >= quota * 4:
                    break
                tries += 1
                style = "lexical" if len(rows) % 2 == 0 else "paraphrase"
                out = ask(client, f, rec, style)
                time.sleep(a.sleep)
                if not out or not out.get("ok"):
                    continue
                q = (out.get("question") or "").strip()
                ans = (out.get("answer") or "").strip()
                ev = (out.get("evidence") or "").strip()
                if not (q and ans and ev) or norm(ev) not in norm(rec.content):
                    print("   REJECT:", ev[:100], flush=True)
                    continue
                rows.append(
                    {
                        "question_id": f"g2_{len(rows) + 1:03d}",
                        "query": q,
                        "category": (
                            "exact_lexical"
                            if style == "lexical"
                            else "semantic_paraphrase"
                        ),
                        "company": f.get("ticker"),
                        "cik": f.get("cik"),
                        "fiscal_years": [f["fiscal_year"]],
                        "gold_chunk_ids": [rec.chunk_id],
                        "gold_answer_summary": ans,
                        "gold_numeric_value": None,
                        "gold_numeric_tolerance_pct": None,
                        "labeled_by": "llm_draft_evidence_verified",
                        "needs_review": True,
                        "notes": ev,
                    }
                )
                got += 1
            print(
                f"{f.get('ticker')} FY{f.get('fiscal_year')}: {got}/{quota} kept ({tries} tries)",
                flush=True,
            )
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
