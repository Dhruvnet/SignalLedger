import json, os, time
import requests
import json, os, time
import requests
from dotenv import load_dotenv

load_dotenv()
MODEL = "gemini-3.5-flash-lite"

METRICS = ("correctness", "faithfulness", "completeness", "citation_correctness")

PROMPT = """You are a strict grader of a financial-filing QA system. Score 1-5 (5 best). Use only the material below.

QUESTION: {q}

GOLD (reference truth):
summary: {gs}
numeric value (raw units): {gn}

ANSWER:
{answer}

CITED CHUNK IDS: {cites}

EVIDENCE (retrieved chunks, tagged by id):
{evidence}

- correctness: facts/numbers in ANSWER match GOLD. Wrong number or contradiction = 1-2.
- faithfulness: every claim in ANSWER is supported by EVIDENCE. Unsupported claim lowers score.
- completeness: ANSWER covers all key points of GOLD summary.
- citation_correctness: cited ids exist in EVIDENCE and really support the claims. No citations = 1.

Return JSON only:
{{"correctness":int,"faithfulness":int,"completeness":int,"citation_correctness":int,"unsupported_claims":[str],"reason":"one sentence"}}"""


def _call(prompt: str) -> dict:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    for attempt in range(3):
        resp = requests.post(url, params={"key": key}, json=body, timeout=90)
        if resp.status_code == 429:
            time.sleep(20 * (attempt + 1))
            continue
        resp.raise_for_status()
        txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(txt)
    raise RuntimeError("judge rate limited 3x")


def judge_one(row: dict, r: dict) -> dict:
    """Never raises. Returns scores or {'error': ...}."""
    try:
        if not r.get("answered"):  # refusal / empty: answer failed, nothing to ground
            return {"correctness": 1, "completeness": 1, "faithfulness": None,
                    "citation_correctness": None, "reason": "no answer"}
        if not any(r.get("evidence_texts")):
            return {"error": "no evidence_texts saved (check chunk text key)"}
        evidence = "\n\n".join(
            f"[{cid}] {t}" for cid, t in zip(r["evidence_chunk_ids"], r["evidence_texts"])
        )[:14000]
        out = _call(PROMPT.format(
            q=r["query"], gs=row.get("gold_answer_summary") or "n/a",
            gn=row.get("gold_numeric_value"), answer=r["answer"],
            cites=r.get("citations"), evidence=evidence))
        for m in METRICS:
            if not isinstance(out.get(m), int) or not 1 <= out[m] <= 5:
                return {"error": f"bad score for {m}: {out.get(m)}"}
        return out
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def print_judge_summary(results: list[dict]) -> None:
    js = [(r, r["judge"]) for r in results if r.get("judge") and not r["judge"].get("error")]
    bad = [r["question_id"] for r in results if r.get("judge") and r["judge"].get("error")]
    nj = sum(1 for r in results if not r.get("error"))
    print(f"\n=== LLM JUDGE (Gemini, 1-5; independent of strict_pass) judged {len(js)}/{nj} ===")
    for m in METRICS:
        vals = [j[m] for _, j in js if j.get(m) is not None]
        if vals:
            print(f"  {m:21s} mean {sum(vals)/len(vals):.2f}   >=4: {sum(v >= 4 for v in vals)}/{len(vals)}")
    cats = sorted({str(r["category"]) for r, _ in js})
    print("  correctness>=4 by category:")
    for c in cats:
        v = [j["correctness"] for r, j in js if str(r["category"]) == c]
        print(f"    {c:<20s} {sum(x >= 4 for x in v)}/{len(v)}")
    flagged = [r["question_id"] for r, j in js if j.get("unsupported_claims")]
    if flagged:
        print(f"  unsupported claims flagged: {flagged}")
    if bad:
        print(f"  JUDGE FAILED for {bad} -> rerun with --judge-only")
    print("  Judge = opinion. Hand-grade all 15, compare, report agreement.")