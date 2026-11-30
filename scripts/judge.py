# # import json, os, time
# # import requests
# # import json, os, time
# # import requests
# # from dotenv import load_dotenv

# # load_dotenv()
# # MODEL = "gemini-3.5-flash-lite"

# # METRICS = ("correctness", "faithfulness", "completeness", "citation_correctness")

# # PROMPT = """You are a strict grader of a financial-filing QA system. Score 1-5 (5 best). Use only the material below.

# # QUESTION: {q}

# # GOLD (reference truth):
# # summary: {gs}
# # numeric value (raw units): {gn}

# # ANSWER:
# # {answer}

# # CITED CHUNK IDS: {cites}

# # EVIDENCE (retrieved chunks, tagged by id):
# # {evidence}

# # - correctness: facts/numbers in ANSWER match GOLD. Wrong number or contradiction = 1-2.
# # - faithfulness: every claim in ANSWER is supported by EVIDENCE. Unsupported claim lowers score.
# # - completeness: ANSWER covers all key points of GOLD summary.
# # - citation_correctness: cited ids exist in EVIDENCE and really support the claims. No citations = 1.

# # Return JSON only:
# # {{"correctness":int,"faithfulness":int,"completeness":int,"citation_correctness":int,"unsupported_claims":[str],"reason":"one sentence"}}"""


# # def _call(prompt: str) -> dict:
# #     key = os.getenv("GEMINI_API_KEY")
# #     if not key:
# #         raise RuntimeError("GEMINI_API_KEY missing in .env")
# #     url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
# #     body = {"contents": [{"parts": [{"text": prompt}]}],
# #             "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
# #     for attempt in range(3):
# #         resp = requests.post(url, params={"key": key}, json=body, timeout=90)
# #         if resp.status_code == 429:
# #             time.sleep(20 * (attempt + 1))
# #             continue
# #         resp.raise_for_status()
# #         txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
# #         return json.loads(txt)
# #     raise RuntimeError("judge rate limited 3x")


# # def judge_one(row: dict, r: dict) -> dict:
# #     """Never raises. Returns scores or {'error': ...}."""
# #     try:
# #         if not r.get("answered"):  # refusal / empty: answer failed, nothing to ground
# #             return {"correctness": 1, "completeness": 1, "faithfulness": None,
# #                     "citation_correctness": None, "reason": "no answer"}
# #         if not any(r.get("evidence_texts")):
# #             return {"error": "no evidence_texts saved (check chunk text key)"}
# #         evidence = "\n\n".join(
# #             f"[{cid}] {t}" for cid, t in zip(r["evidence_chunk_ids"], r["evidence_texts"])
# #         )[:14000]
# #         out = _call(PROMPT.format(
# #             q=r["query"], gs=row.get("gold_answer_summary") or "n/a",
# #             gn=row.get("gold_numeric_value"), answer=r["answer"],
# #             cites=r.get("citations"), evidence=evidence))
# #         for m in METRICS:
# #             if not isinstance(out.get(m), int) or not 1 <= out[m] <= 5:
# #                 return {"error": f"bad score for {m}: {out.get(m)}"}
# #         return out
# #     except Exception as exc:  # noqa: BLE001
# #         return {"error": f"{type(exc).__name__}: {exc}"}


# # def print_judge_summary(results: list[dict]) -> None:
# #     js = [(r, r["judge"]) for r in results if r.get("judge") and not r["judge"].get("error")]
# #     bad = [r["question_id"] for r in results if r.get("judge") and r["judge"].get("error")]
# #     nj = sum(1 for r in results if not r.get("error"))
# #     print(f"\n=== LLM JUDGE (Gemini, 1-5; independent of strict_pass) judged {len(js)}/{nj} ===")
# #     for m in METRICS:
# #         vals = [j[m] for _, j in js if j.get(m) is not None]
# #         if vals:
# #             print(f"  {m:21s} mean {sum(vals)/len(vals):.2f}   >=4: {sum(v >= 4 for v in vals)}/{len(vals)}")
# #     cats = sorted({str(r["category"]) for r, _ in js})
# #     print("  correctness>=4 by category:")
# #     for c in cats:
# #         v = [j["correctness"] for r, j in js if str(r["category"]) == c]
# #         print(f"    {c:<20s} {sum(x >= 4 for x in v)}/{len(v)}")
# #     flagged = [r["question_id"] for r, j in js if j.get("unsupported_claims")]
# #     if flagged:
# #         print(f"  unsupported claims flagged: {flagged}")
# #     if bad:
# #         print(f"  JUDGE FAILED for {bad} -> rerun with --judge-only")
# #     print("  Judge = opinion. Hand-grade all 15, compare, report agreement.")


# # 
# # 
# #
# # 
# # v2 
# # The old judge asks for four 1-5 opinions. This version has the judge extract claims and flag each one. Faithfulness, hallucination, citation precision, and coverage then come from counts, not vibes.
# import json, os, time
# import requests
# from dotenv import load_dotenv
# import re
# load_dotenv()
# MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")  # confirm this id exists for your key
# METRICS = ("correctness", "completeness", "relevance")

# PROMPT = """You grade an answer from a financial-filing QA system. Use ONLY the material below.

# QUESTION: {q}

# REFERENCE ({ref_kind}):
# {ref}

# ANSWER:
# {answer}

# EVIDENCE the system saw (tagged by chunk id; "[...]" = omitted text):
# {evidence}

# Tasks:
# 1. Split ANSWER into atomic factual claims (ignore citation tags and "Not found" sentences). For each claim:
#    - "cited": chunk id it cites, or null
#    - "in_evidence": true if ANY evidence chunk supports it
#    - "in_cited": true if the CITED chunk supports it (false if cited is null)
# 2. correctness 1-5: ANSWER agrees with REFERENCE (numbers, facts). null if REFERENCE is "none".
# 3. completeness 1-5: ANSWER covers all key points of REFERENCE. null if REFERENCE is "none".
# 4. relevance 1-5: ANSWER addresses the QUESTION asked.

# JSON only:
# {{"claims":[{{"text":"","cited":null,"in_evidence":true,"in_cited":true}}],"correctness":0,"completeness":0,"relevance":0,"reason":"one sentence"}}"""


# def _call(prompt: str) -> dict:
#     key = os.getenv("GEMINI_API_KEY")
#     if not key:
#         raise RuntimeError("GEMINI_API_KEY missing in .env")
#     url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
#     body = {"contents": [{"parts": [{"text": prompt}]}],
#             "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
#     # for attempt in range(4):
#     #     resp = requests.post(url, params={"key": key}, json=body, timeout=90)
#     #     if resp.status_code == 429:
#     #         time.sleep(20 * (attempt + 1))
#     #         continue
#     #     resp.raise_for_status()
#     #     return json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
#     # raise RuntimeError("judge rate limited 4x")
#     headers = {"x-goog-api-key": key}
#     for attempt in range(4):
#         resp = requests.post(url, headers=headers, json=body, timeout=90)
#         if resp.status_code in (429, 500, 502, 503, 504):
#             time.sleep(10 * (attempt + 1))
#             continue
#         if not resp.ok:
#             raise RuntimeError(f"judge HTTP {resp.status_code}")
#         return json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
#     raise RuntimeError("judge unavailable after 4 tries (429/5xx)")

# def derive(claims: list[dict]) -> dict:
#     n = len(claims)
#     cited = [c for c in claims if c.get("cited")]
#     faith = sum(bool(c.get("in_evidence")) for c in claims) / n if n else None
#     return {
#         "n_claims": n,
#         "faithfulness": faith,                                   # 0-1
#         "hallucination": (faith < 1.0) if n else None,           # any unsupported claim
#         "citation_precision": (sum(bool(c.get("in_cited")) for c in cited) / len(cited)) if cited else None,
#         "citation_coverage": len(cited) / n if n else None,
#         "unsupported_claims": [c["text"] for c in claims if not c.get("in_evidence")],
#     }


# def judge_one(row: dict, r: dict) -> dict:
#     """Never raises."""
#     try:
#         if not r.get("answered"):
#             return {"skipped": "not answered"}
#         ev = r.get("synthesis_views") or dict(zip(r.get("evidence_chunk_ids", []), r.get("evidence_texts", [])))
#         if not ev:
#             return {"error": "no evidence saved"}
#         evidence = "\n\n".join(f"[{k}] {v}" for k, v in ev.items())

#         gs = (row.get("gold_answer_summary") or "").strip()
#         gn = row.get("gold_numeric_value")
#         if gn is None:
#             gn = row.get("gold_numeric_values")
#         if gs or gn is not None or row.get("gold_key_facts"):
#             parts = []
#             if gs:
#                 parts.append(f"summary: {gs}")
#             if gn is not None:
#                 parts.append(f"numeric value (raw units): {gn}")
#             facts = row.get("gold_key_facts")
#             if facts:
#                 flat = [f if isinstance(f, str) else " / ".join(f) for f in facts]
#                 parts.append("key facts that must appear: " + "; ".join(flat))
#         elif r.get("gold_chunk_texts"):
#             ref_kind = "gold evidence chunks, not a written answer"
#             ref = "\n\n".join(r["gold_chunk_texts"].values())
#         else:
#             ref_kind, ref = "none", "none"

#         out = _call(PROMPT.format(q=r["query"], ref_kind=ref_kind, ref=ref,
#                                   answer=r["answer"], evidence=evidence))
#         res = {**derive(out.get("claims") or []), "ref_kind": ref_kind, "reason": out.get("reason", "")}
#         for m in METRICS:
#             v = out.get(m)
#             # if v is None and m != "relevance":
#             if v in (None, 0) and m != "relevance":
#                 res[m] = None
#             elif isinstance(v, int) and 1 <= v <= 5:
#                 res[m] = v
#             else:
#                 return {"error": f"bad score {m}: {v}"}
#         return res
#     # except Exception as exc:  # noqa: BLE001
#     #     return {"error": f"{type(exc).__name__}: {exc}"}
#     except Exception as exc:  # noqa: BLE001
#         msg = re.sub(r"(key=)[^&\s'\"]+", r"\1REDACTED", str(exc))
#         return {"error": f"{type(exc).__name__}: {msg}"}


# def print_judge_summary(results: list[dict]) -> None:
#     js = [(r, r["judge"]) for r in results if r.get("judge") and not r["judge"].get("error") and not r["judge"].get("skipped")]
#     print(f"\n=== LLM JUDGE ({MODEL}) judged {len(js)}/{len(results)} ===")
#     for m in METRICS:
#         v = [j[m] for _, j in js if j.get(m) is not None]
#         if v:
#             print(f"  {m:20s} n={len(v):3d} mean {sum(v)/len(v):.2f}  >=4: {sum(x >= 4 for x in v)}/{len(v)}")
#     for k in ("faithfulness", "citation_precision", "citation_coverage"):
#         v = [j[k] for _, j in js if j.get(k) is not None]
#         if v:
#             print(f"  {k:20s} n={len(v):3d} mean {sum(v)/len(v):.3f}")
#     h = [j["hallucination"] for _, j in js if j.get("hallucination") is not None]
#     if h:
#         print(f"  hallucination rate   {sum(h)}/{len(h)} answers with >=1 unsupported claim")
#     print("  Judge = opinion. Calibrate vs hand labels (kappa) before trusting.")

# 
# 
# 
# 
# 
# 
# 
# 
# 
# v3
# The judge extracts claims and flags each one. Faithfulness, hallucination,
# citation precision, and coverage come from counts. Correctness/completeness/
# relevance are 1-5 opinions.
import json, os, re, time

import requests
from dotenv import load_dotenv

load_dotenv()
MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")  # confirm this id exists for your key
METRICS = ("correctness", "completeness", "relevance")

PROMPT = """You grade an answer from a financial-filing QA system. Use ONLY the material below.

QUESTION: {q}

REFERENCE ({ref_kind}):
{ref}

ANSWER:
{answer}

EVIDENCE the system saw (tagged by chunk id; "[...]" = omitted text):
{evidence}

Tasks:
1. Split ANSWER into atomic factual claims (ignore citation tags and "Not found" sentences). For each claim:
   - "cited": chunk id it cites, or null
   - "in_evidence": true if ANY evidence chunk supports it
   - "in_cited": true if the CITED chunk supports it (false if cited is null)
2. correctness 1-5: ANSWER agrees with REFERENCE (numbers, facts). null if REFERENCE is "none".
3. completeness 1-5: ANSWER covers all key points of REFERENCE. null if REFERENCE is "none".
4. relevance 1-5: ANSWER addresses the QUESTION asked.

JSON only:
{{"claims":[{{"text":"","cited":null,"in_evidence":true,"in_cited":true}}],"correctness":0,"completeness":0,"relevance":0,"reason":"one sentence"}}"""


def _call(prompt: str) -> dict:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    headers = {"x-goog-api-key": key}
    for attempt in range(4):
        resp = requests.post(url, headers=headers, json=body, timeout=90)
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        if not resp.ok:
            raise RuntimeError(f"judge HTTP {resp.status_code}")
        return json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
    raise RuntimeError("judge unavailable after 4 tries (429/5xx)")


def derive(claims: list[dict]) -> dict:
    n = len(claims)
    cited = [c for c in claims if c.get("cited")]
    faith = sum(bool(c.get("in_evidence")) for c in claims) / n if n else None
    return {
        "n_claims": n,
        "faithfulness": faith,                                   # 0-1
        "hallucination": (faith < 1.0) if n else None,           # any unsupported claim
        "citation_precision": (sum(bool(c.get("in_cited")) for c in cited) / len(cited)) if cited else None,
        "citation_coverage": len(cited) / n if n else None,
        "unsupported_claims": [c["text"] for c in claims if not c.get("in_evidence")],
    }


def build_reference(row: dict, r: dict) -> tuple[str, str]:
    """Returns (ref_kind, ref). Always returns both, on every path."""
    gs = (row.get("gold_answer_summary") or "").strip()
    gn = row.get("gold_numeric_value")
    if gn is None:
        gn = row.get("gold_numeric_values")
    facts = row.get("gold_key_facts")

    if gs or gn is not None or facts:
        parts = []
        if gs:
            parts.append(f"summary: {gs}")
        if gn is not None:
            parts.append(f"numeric value (raw units): {gn}")
        if facts:
            flat = [f if isinstance(f, str) else " / ".join(f) for f in facts]
            parts.append("key facts that must appear: " + "; ".join(flat))
        return "hand-labeled", "\n".join(parts)

    if r.get("gold_chunk_texts"):
        return (
            "gold evidence chunks, not a written answer",
            "\n\n".join(r["gold_chunk_texts"].values()),
        )

    return "none", "none"


def judge_one(row: dict, r: dict) -> dict:
    """Never raises."""
    try:
        if not r.get("answered"):
            return {"skipped": "not answered"}
        ev = r.get("synthesis_views") or dict(
            zip(r.get("evidence_chunk_ids", []), r.get("evidence_texts", []))
        )
        if not ev:
            return {"error": "no evidence saved"}
        evidence = "\n\n".join(f"[{k}] {v}" for k, v in ev.items())

        ref_kind, ref = build_reference(row, r)

        out = _call(PROMPT.format(
            q=r["query"], ref_kind=ref_kind, ref=ref,
            answer=r["answer"], evidence=evidence,
        ))
        res = {**derive(out.get("claims") or []), "ref_kind": ref_kind, "reason": out.get("reason", "")}
        for m in METRICS:
            v = out.get(m)
            if v in (None, 0) and m != "relevance":
                res[m] = None
            elif isinstance(v, int) and 1 <= v <= 5:
                res[m] = v
            else:
                return {"error": f"bad score {m}: {v}"}
        return res
    except Exception as exc:  # noqa: BLE001
        msg = re.sub(r"(key=)[^&\s'\"]+", r"\1REDACTED", str(exc))
        return {"error": f"{type(exc).__name__}: {msg}"}


def print_judge_summary(results: list[dict]) -> None:
    js = [
        (r, r["judge"]) for r in results
        if r.get("judge") and not r["judge"].get("error") and not r["judge"].get("skipped")
    ]
    print(f"\n=== LLM JUDGE ({MODEL}) judged {len(js)}/{len(results)} ===")
    for m in METRICS:
        v = [j[m] for _, j in js if j.get(m) is not None]
        if v:
            print(f"  {m:20s} n={len(v):3d} mean {sum(v)/len(v):.2f}  >=4: {sum(x >= 4 for x in v)}/{len(v)}")
    for k in ("faithfulness", "citation_precision", "citation_coverage"):
        v = [j[k] for _, j in js if j.get(k) is not None]
        if v:
            print(f"  {k:20s} n={len(v):3d} mean {sum(v)/len(v):.3f}")
    h = [j["hallucination"] for _, j in js if j.get("hallucination") is not None]
    if h:
        print(f"  hallucination rate   {sum(h)}/{len(h)} answers with >=1 unsupported claim")
    print("  Judge = opinion. Calibrate vs hand labels (kappa) before trusting.")