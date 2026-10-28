"""Code-only cross-chunk conflict finder. No LLM.

Pairs similar prose sentences from DIFFERENT chunks of the SAME fiscal year,
then flags them when their dollar/percent figures are disjoint or their
polarity (negation) differs. Flags only, never deletes.

Limit (stated, not hidden): contradictions phrased with very different words
(low lexical overlap) are not paired. Table rows are skipped.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

from findocgpt.verification.citation_checker import _STOPWORDS

NUM_OVERLAP = 0.7     # stem overlap needed to compare numbers
POL_OVERLAP = 0.8     # stem overlap needed to compare polarity
MIN_SHARED = 4        # min shared stems
MAX_CONFLICTS = 4
MIN_LEN, MAX_LEN = 40, 700
AUTH_ITEMS = {"7", "7A", "8"}  # MD&A + financial statements: authority for reported figures

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_FIG_RE = re.compile(
    r"(\$)?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|percent|thousand|million|billion|trillion)?",
    re.I,
)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NEG_RE = re.compile(
    r"\b(?:no|not|never|none|nor|neither|without|eliminated|ceased|discontinued)\b", re.I
)
_UNIT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

_NEG_BENIGN_RE = re.compile(
    r"\bnot\s+(?:exceeding|more\s+than|less\s+than|later\s+than|earlier\s+than|to\s+exceed)\b",
    re.I,
)


def _has_neg(s: str) -> bool:
    """'not exceeding 25 years' is a bound, not a negated proposition."""
    return bool(_NEG_RE.search(_NEG_BENIGN_RE.sub(" ", s)))

_EXTRA_STOP = {
    "million", "billion", "thousand", "trillion", "percent", "fiscal",
    "year", "years", "company", "during", "approximately",
}

# "cost of X" vs "X", "gross margin" vs "margin": different metrics, not comparable
_QUALIFIERS = {
    "cost", "costs", "expense", "expenses", "margin", "margins", "gross", "net",
    "operating", "adjusted", "segment", "per", "deferred", "unearned",
}

def _qualifiers(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower())) & _QUALIFIERS

def item_of(chunk_id) -> str | None:
    parts = str(chunk_id).split(":")
    return parts[1] if len(parts) > 1 else None


def _figures(s: str) -> list[tuple[str, float]]:
    out = []
    for m in _FIG_RE.finditer(s):
        dollar, tok, unit = m.groups()
        if not (dollar or unit or "," in tok or "." in tok):
            continue  # bare integer: year, note number, count
        v = float(tok.replace(",", ""))
        u = (unit or "").lower()
        if u in ("%", "percent"):
            out.append(("pct", v))
        elif dollar:
            out.append(("usd", v * _UNIT.get(u, 1.0)))
        # no "$": "67.0 million subscribers", "347,024 deliveries" = a count, not compared
    return out


def _stems(s: str) -> set[str]:
    return {
        w[:6]
        for w in re.findall(r"[a-z]{4,}", s.lower())
        if w not in _STOPWORDS and w not in _EXTRA_STOP
    }


def _units(text: str) -> list[dict]:
    out = []
    for line in (text or "").split("\n"):
        if "|" in line:
            continue  # table row
        for s in _SENT_SPLIT.split(line):
            s = s.strip()
            if not (MIN_LEN <= len(s) <= MAX_LEN):
                continue
            st = _stems(s)
            is_neg = bool(_NEG_RE.search(s))
            figs = _figures(s)
            # Keep shorter sentences if they carry an explicit negation or financial figure
            if len(st) < 5 and not (is_neg and (figs or len(st) >= 3)):
                continue
            out.append(
                {
                    "s": s,
                    "stems": st,
                    "figs": _figures(s),
                    "years": set(_YEAR_RE.findall(s)),
                    "neg": bool(_NEG_RE.search(s)),
                    "quals": _qualifiers(s),
                }
            )
    return out


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= 0.005 * max(abs(x), abs(y), 1e-9)


def _disagreement(a: dict, b: dict, overlap: float) -> str | None:
    if overlap >= NUM_OVERLAP and a["quals"] == b["quals"]:
        for kind in ("usd", "pct"):
            va = [v for k, v in a["figs"] if k == kind]
            vb = [v for k, v in b["figs"] if k == kind]
            if va and vb and not any(_close(x, y) for x in va for y in vb):
                return "number"
    if overlap >= POL_OVERLAP and a["neg"] != b["neg"]:
        return "polarity"
    return None


def _record(kind: str, overlap: float, a: dict, b: dict) -> dict:
    ida, idb = a["chunk"]["chunk_id"], b["chunk"]["chunk_id"]
    ia, ib = item_of(ida), item_of(idb)
    prefer = None
    if ia in AUTH_ITEMS and ib not in AUTH_ITEMS:
        prefer = ida
    elif ib in AUTH_ITEMS and ia not in AUTH_ITEMS:
        prefer = idb
    return {
        "type": kind,
        "overlap": round(overlap, 2),
        "a": {"chunk_id": ida, "item": ia, "sentence": a["s"][:300]},
        "b": {"chunk_id": idb, "item": ib, "sentence": b["s"][:300]},
        "prefer": prefer,
    }


def find_conflicts(chunks: list[dict]) -> list[dict]:
    by_year: dict = defaultdict(list)
    for c in chunks:
        by_year[c.get("fiscal_year")].append(c)

    best: dict[tuple, dict] = {}
    for group in by_year.values():
        if len(group) < 2:
            continue
        units = []
        for c in group:
            for u in _units(c.get("text") or ""):
                u["chunk"] = c
                units.append(u)
        for a, b in combinations(units, 2):
            ca, cb = a["chunk"], b["chunk"]
            if ca["chunk_id"] == cb["chunk_id"]:
                continue
            pa, pb = ca.get("parent_chunk_id"), cb.get("parent_chunk_id")
            if pa and pa == pb:
                continue  # children of one parent share text
            if a["s"] == b["s"]:
                continue
            shared = a["stems"] & b["stems"]
            if len(shared) < MIN_SHARED:
                continue
            overlap = len(shared) / min(len(a["stems"]), len(b["stems"]))
            if overlap < min(NUM_OVERLAP, POL_OVERLAP):
                continue
            if a["years"] and b["years"] and not (a["years"] & b["years"]):
                continue  # different periods, not comparable
            kind = _disagreement(a, b, overlap)
            if kind is None:
                continue
            key = tuple(sorted((ca["chunk_id"], cb["chunk_id"])))
            if key in best and best[key]["overlap"] >= overlap:
                continue
            best[key] = _record(kind, overlap, a, b)

    return sorted(best.values(), key=lambda r: -r["overlap"])[:MAX_CONFLICTS]


def demoted_ids(conflicts) -> set[str]:
    """Loser of a conflict where one side is authoritative (Item 7/8)."""
    out: set[str] = set()
    for c in conflicts or []:
        p = c.get("prefer")
        if p:
            out.add(c["b"]["chunk_id"] if p == c["a"]["chunk_id"] else c["a"]["chunk_id"])
    return out


def disputed_ids(conflicts) -> set[str]:
    """Chunks whose claims get an inline flag: the loser if a side is preferred,
    otherwise both sides."""
    out: set[str] = set()
    for c in conflicts or []:
        if c.get("prefer"):
            out |= demoted_ids([c])
        else:
            out |= {c["a"]["chunk_id"], c["b"]["chunk_id"]}
    return out

def claim_is_disputed(
    conflicts, chunk_id: str, claim_text: str, min_shared: int = 4, min_frac: float = 0.4
) -> bool:
    """A claim is disputed if its chunk sits in a conflict pair AND either
    sentence of that pair is about what the claim says (enough shared stems,
    covering min_frac of that sentence). Checking BOTH sides matters: a
    poisoned long sentence can hide behind a low coverage ratio, but the
    genuine short sentence it contradicts will match."""
    cw = _stems(claim_text)

    def about(sentence: str) -> bool:
        sw = _stems(sentence)
        shared = cw & sw
        return bool(sw) and len(shared) >= min_shared and len(shared) / len(sw) >= min_frac

    for c in conflicts or []:
        sides = (c["a"], c["b"])
        if chunk_id not in {s["chunk_id"] for s in sides}:
            continue
        if c.get("prefer") == chunk_id:
            continue  # preferred (authoritative) side is not disputed
        if any(about(s["sentence"]) for s in sides):
            return True
    return False


