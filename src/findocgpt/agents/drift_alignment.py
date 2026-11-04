# """Deterministic, offline alignment for cross-filing disclosure drift.

# The drift agent compares sentence-sized units instead of retrieval-ranked
# chunks.  That makes absence claims meaningful: every unit from both selected
# sections participates in the alignment before an LLM is asked to describe a
# candidate.
# """
# from __future__ import annotations

# import re
# from dataclasses import asdict, dataclass
# from difflib import SequenceMatcher
# from typing import Iterable


# _SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])" )
# _WORD = re.compile(r"[a-z0-9]+")
# _YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# _NOISE = re.compile(r"^(?:table of contents|page\s+\d+|\d+)$", re.I)


# @dataclass(frozen=True)
# class Unit:
#     text: str
#     chunk_id: str
#     section: str
#     position: int


# @dataclass(frozen=True)
# class Alignment:
#     prior: Unit | None
#     current: Unit | None
#     similarity: float


# @dataclass(frozen=True)
# class DriftCandidate:
#     category: str
#     section: str
#     current_chunk_id: str | None
#     prior_chunk_id: str | None
#     current_text: str
#     prior_text: str
#     delta_score: float

#     def as_dict(self) -> dict:
#         return asdict(self)


# def _normalise(text: str, *, replace_years: bool = False) -> str:
#     text = text.lower()
#     if replace_years:
#         text = _YEAR.sub("<year>", text)
#     return " ".join(_WORD.findall(text))


# def _similarity(left: str, right: str) -> float:
#     left_words, right_words = set(_normalise(left).split()), set(_normalise(right).split())
#     if not left_words or not right_words:
#         return 0.0
#     jaccard = len(left_words & right_words) / len(left_words | right_words)
#     sequence = SequenceMatcher(None, _normalise(left), _normalise(right)).ratio()
#     return max(jaccard, sequence)


# def split_units(
#     text: str,
#     *,
#     chunk_id: str = "",
#     section: str = "",
#     start_position: int = 0,
# ) -> list[Unit]:
#     """Split one stored chunk into citeable sentences and remove layout noise."""
#     cleaned_lines = [
#         " ".join(line.split())
#         for line in text.splitlines()
#         if line.strip() and not _NOISE.match(" ".join(line.split()))
#     ]
#     sentences = [
#         sentence.strip()
#         for line in cleaned_lines
#         for sentence in _SENTENCE_SPLIT.split(line)
#         if len(sentence.strip()) >= 30
#     ]
#     return [
#         Unit(sentence, chunk_id, section, start_position + index)
#         for index, sentence in enumerate(sentences)
#     ]


# def units_from_chunks(chunks: Iterable[dict]) -> list[Unit]:
#     """Create units while retaining the child-chunk id required for citations."""
#     units: list[Unit] = []
#     position = 0
#     for chunk in chunks:
#         chunk_units = split_units(
#             str(chunk.get("text", "")),
#             chunk_id=str(chunk.get("chunk_id", "")),
#             section=str(chunk.get("item_key") or chunk.get("section") or "1A"),
#             start_position=position,
#         )
#         units.extend(chunk_units)
#         position += len(chunk_units)
#     return units


# def align(
#     prior_units: list[Unit], current_units: list[Unit], *, similarity_threshold: float = 0.72
# ) -> list[Alignment]:
#     """Greedily align the strongest same-section sentence pairs.

#     Exact normalized matches are always paired.  A lexical match must clear
#     ``similarity_threshold``; all remaining units become unmatched candidates.
#     """
#     unmatched_prior = set(range(len(prior_units)))
#     unmatched_current = set(range(len(current_units)))
#     pairs: list[tuple[float, int, int]] = []
#     for p_index, prior in enumerate(prior_units):
#         for c_index, current in enumerate(current_units):
#             if prior.section != current.section:
#                 continue
#             score = _similarity(prior.text, current.text)
#             if score >= similarity_threshold or _normalise(prior.text) == _normalise(current.text):
#                 pairs.append((score, p_index, c_index))

#     matched: list[Alignment] = []
#     for score, p_index, c_index in sorted(pairs, reverse=True):
#         if p_index not in unmatched_prior or c_index not in unmatched_current:
#             continue
#         unmatched_prior.remove(p_index)
#         unmatched_current.remove(c_index)
#         matched.append(Alignment(prior_units[p_index], current_units[c_index], score))

#     matched.extend(Alignment(prior_units[index], None, 0.0) for index in sorted(unmatched_prior))
#     matched.extend(Alignment(None, current_units[index], 0.0) for index in sorted(unmatched_current))
#     return matched


# def _year_only_change(prior: str, current: str) -> bool:
#     return _normalise(prior, replace_years=True) == _normalise(current, replace_years=True)


# def build_candidates(
#     alignments: list[Alignment], *, delta_threshold: float = 0.12
# ) -> list[DriftCandidate]:
#     """Turn an alignment into citeable new, removed, and changed candidates."""
#     candidates: list[DriftCandidate] = []
#     for match in alignments:
#         if match.prior is None and match.current is not None:
#             candidates.append(
#                 DriftCandidate("new", match.current.section, match.current.chunk_id, None,
#                                match.current.text, "", 1.0)
#             )
#         elif match.current is None and match.prior is not None:
#             candidates.append(
#                 DriftCandidate("removed", match.prior.section, None, match.prior.chunk_id,
#                                "", match.prior.text, 1.0)
#             )
#         elif match.prior is not None and match.current is not None:
#             delta = 1.0 - match.similarity
#             if delta >= delta_threshold and not _year_only_change(match.prior.text, match.current.text):
#                 candidates.append(
#                     DriftCandidate("changed", match.current.section, match.current.chunk_id,
#                                    match.prior.chunk_id, match.current.text, match.prior.text, delta)
#                 )
#     return candidates

"""Deterministic drift detection: stitch sections -> sentence units ->
embedding alignment -> blocks. No LLM anywhere in this module."""
from __future__ import annotations

import math
from collections import Counter
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Iterable

import numpy as np

MIN_WORDS = 6


class DriftInputError(ValueError):
    """Raised when there is nothing usable to compare."""


@dataclass(frozen=True)
class Unit:
    text: str
    item: str
    position: int
    chunk_ids: tuple[str, ...]  # every chunk this sentence spans, in order


@dataclass(frozen=True)
class Pair:
    prior: Unit
    current: Unit
    cosine: float
    numeric_only: bool = False


@dataclass(frozen=True)
class AlignConfig:
    match_threshold: float = 0.80   # min cosine to pair two sentences
    absorb_threshold: float = 0.88  # unmatched sentence this close to anything = reworded/moved
    pair_overlap: float = 0.25      # min content-word Jaccard to pair
    absorb_overlap: float = 0.50    # overlap needed to absorb in the 0.80-0.88 band
    unchanged_ratio: float = 0.93   # SequenceMatcher ratio at/above = unchanged
    max_gap: int = 1                # sentences allowed between members of one block
    rescue_threshold: float = 0.70  # removed+new pair this similar = one reworded sentence
    rescue_overlap: float = 0.20    # min content-word Jaccard for rescue


@dataclass
class Block:
    category: str                   # new | removed | changed
    item: str
    prior_units: list[Unit]
    current_units: list[Unit]
    section_level: bool = False
    delta: float = 0.0
    nearest: float = 0.0            # calibration aid: best cosine to the other year
    salience: float = 0.0
    block_id: str = ""
    numeric_only: bool = False

    @property
    def prior_text(self) -> str:
        return " ".join(u.text for u in self.prior_units)

    @property
    def current_text(self) -> str:
        return " ".join(u.text for u in self.current_units)

    @property
    def prior_chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(c for u in self.prior_units for c in u.chunk_ids))

    @property
    def current_chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(c for u in self.current_units for c in u.chunk_ids))

    def as_dict(self) -> dict:
        return {
            "block_id": self.block_id,
            "category": self.category,
            "section": self.item,
            "section_level": self.section_level,
            "numeric_only": self.numeric_only,
            "salience": round(self.salience, 3),
            "nearest": round(self.nearest, 3),
            "prior_text": self.prior_text,
            "current_text": self.current_text,
            "prior_chunk_ids": self.prior_chunk_ids,
            "current_chunk_ids": self.current_chunk_ids,
        }


@dataclass
class Detection:
    blocks: list[Block]
    coverage: dict


# ---------------------------------------------------------------- text
_NOISE_LINE = re.compile(r"^(?:table of contents|page\s+\d+|\d{1,3})$", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUM_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")
_BOUNDARY = re.compile(
    r"""(?:(?<=[.!?])|(?<=[.!?]["')\]]))\s+(?=["'(\[]?[A-Z0-9])"""
)
_ABBREV = frozenset(
    "u.s. inc. corp. co. ltd. no. nos. e.g. i.e. vs. approx. dr. mr. ms. st. "
    "jan. feb. mar. apr. jun. jul. aug. sep. sept. oct. nov. dec.".split()
)
_STOP = frozenset(
    "a an and are as at be been but by can could do does for from had has have if in "
    "into is it its may more most not of on or our other such than that the their them "
    "there these they this those to was we were which while will with would you your "
    "also any all each both".split()
)
_RISK = re.compile(
    r"\b(?:material(?:ly)?|adverse(?:ly)?|harm\w*|could|litigation|lawsuit\w*|"
    r"investigation\w*|regulat\w+|cyber\w*|breach\w*|recall\w*|default\w*|impair\w*|"
    r"shortage\w*|tariff\w*|sanction\w*|going concern)\b",
    re.I,
)


def norm(text: str, years: bool = False) -> str:
    t = text.lower()
    if years:
        t = _YEAR.sub("<year>", t)
    return " ".join(_WORD.findall(t))


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def numbers(text: str) -> frozenset[str]:
    """Non-year figures. Bare 19xx/20xx are skipped; '2,000' is kept."""
    out = set()
    for tok in _NUM_TOKEN.findall(text):
        tok = tok.rstrip(",")
        if re.fullmatch(r"(?:19|20)\d{2}", tok):
            continue
        out.add(tok.replace(",", ""))
    return frozenset(out)


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a and b) else 0.0


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a) if a else 0.0


_PAGE_FOOTER = re.compile(r"[ \t]*\b\d{1,3}[ \t]*\n[ \t]*Table of Contents[ \t]*\n?", re.I)

def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def _repeated_lines(chunks: list[dict], min_chunks: int = 4) -> frozenset[str]:
    cnt: Counter = Counter()
    for c in chunks:
        keys = {_line_key(ln) for ln in str(c.get("text", "")).splitlines()}
        cnt.update(k for k in keys if k and len(k) <= 80)
    return frozenset(k for k, v in cnt.items() if v >= min_chunks)


def _clean(text: str, drop: frozenset[str] = frozenset()) -> str:
    text = _PAGE_FOOTER.sub("\n", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return " ".join(
        line for line in lines
        if line and not _NOISE_LINE.match(line) and _line_key(line) not in drop
    )


def _is_abbrev(prefix: str) -> bool:
    words = prefix.rsplit(None, 1)
    if not words:
        return False
    w = words[-1].lower()
    return w in _ABBREV or (len(w) == 2 and w[0].isalpha() and w[1] == ".")


def _chunk_sort_key(chunk: dict) -> tuple[int, int]:
    parts = str(chunk.get("chunk_id", "")).split(":")  # "7:1A:child:0000:0001"
    try:
        return int(parts[3]), int(parts[4])
    except (IndexError, ValueError):
        return 10**9, 10**9


def _split_with_spans(text: str, spans: list[tuple[int, int, str]], item: str) -> list[Unit]:
    units: list[Unit] = []
    start = 0

    def emit(s: int, e: int) -> None:
        seg = text[s:e]
        stripped = seg.strip()
        if len(stripped.split()) < MIN_WORDS:
            return
        s2 = s + (len(seg) - len(seg.lstrip()))
        e2 = s2 + len(stripped)
        ids = tuple(cid for a, b, cid in spans if a < e2 and b > s2)
        units.append(Unit(stripped, item, len(units), ids))

    for m in _BOUNDARY.finditer(text):
        if _is_abbrev(text[start:m.start()]):
            continue
        emit(start, m.start())
        start = m.end()
    emit(start, len(text))
    return units


def units_by_item(chunks: Iterable[dict]) -> dict[str, list[Unit]]:
    """Stitch child chunks per item in id order, then split into sentences.
    A sentence cut by a chunk boundary is rebuilt whole and cites both chunks."""
    chunks = list(chunks)
    drop = _repeated_lines(chunks)
    groups: dict[str, list[dict]] = {}
    for c in chunks:
        cid = str(c.get("chunk_id", ""))
        if ":child:" not in cid:
            continue
        item = str(c.get("item_key") or c.get("section") or "")
        groups.setdefault(item, []).append(c)

    out: dict[str, list[Unit]] = {}
    for item, group in groups.items():
        group.sort(key=_chunk_sort_key)
        pieces: list[str] = []
        spans: list[tuple[int, int, str]] = []
        pos = 0
        for c in group:
            t = _clean(str(c.get("text", "")))
            if not t:
                continue
            spans.append((pos, pos + len(t), str(c["chunk_id"])))
            pieces.append(t)
            pos += len(t) + 1  # joining space
        joined = " ".join(pieces)
        # Blank out (same length, so chunk spans stay valid) the FY2023+ "Risk Factors Summary"
        # bullet list: it only repeats headings that appear again in the body.
        joined = re.sub(
            r"Risk Factors Summary.*?(?=Risk Factors\s+Risks Related to Our Industry)",
            lambda m: " " * len(m.group(0)),
            joined,
            flags=re.S,
        )
        units = _split_with_spans(joined, spans, item)
        if units:
            out[item] = units
    return out


# ------------------------------------------------------------ alignment
def _group(items: list, item_of: Callable, pos_of: Callable, max_gap: int, max_len: int = 4) -> list[list]:
    groups: list[list] = []
    for x in items:
        if groups and len(groups[-1]) < max_len:
            last = groups[-1][-1]
            if item_of(x) == item_of(last) and 0 < pos_of(x) - pos_of(last) <= max_gap + 1:
                groups[-1].append(x)
                continue
        groups.append([x])
    return groups


def _salience(b: Block) -> float:
    text = {"removed": b.prior_text, "new": b.current_text}.get(
        b.category, b.prior_text + " " + b.current_text
    )
    base = 1.0 if b.category != "changed" else 0.6 + b.delta
    return (
        base
        + math.log1p(len(text.split())) / 2
        + 0.15 * min(len(_RISK.findall(text)), 10)
        + (3.0 if b.section_level else 0.0)
    )


def detect_drift(
    prior_chunks: list[dict],
    current_chunks: list[dict],
    embed: Callable[[list[str]], list[list[float]]],
    cfg: AlignConfig = AlignConfig(),
) -> Detection:
    p_by_item = units_by_item(prior_chunks)
    c_by_item = units_by_item(current_chunks)
    prior = [u for k in sorted(p_by_item) for u in p_by_item[k]]
    current = [u for k in sorted(c_by_item) for u in c_by_item[k]]
    if not prior or not current:
        raise DriftInputError(
            f"no usable sentences (prior={len(prior)} current={len(current)})"
        )

    uniq = list(dict.fromkeys(u.text for u in prior + current))
    raw = np.asarray(embed(uniq), dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != len(uniq):
        raise ValueError(f"embedder returned shape {raw.shape} for {len(uniq)} texts")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    raw = raw / norms
    idx = {t: i for i, t in enumerate(uniq)}
    P = raw[[idx[u.text] for u in prior]]
    C = raw[[idx[u.text] for u in current]]
    S = P @ C.T
    
    def _win(M):
        if len(M) < 2:
            return M[:0]
        W = M[:-1] + M[1:]
        return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9)

    SW_p = P @ _win(C).T   # prior sentence vs current 2-sentence windows
    SW_c = C @ _win(P).T   # current sentence vs prior 2-sentence windows
    
    
    used_p: set[int] = set()
    used_c: set[int] = set()
    pairs: list[Pair] = []
    unchanged = 0

    # 1. exact match (years normalised) is always unchanged
    by_key: dict[str, list[int]] = {}
    for j, u in enumerate(current):
        by_key.setdefault(norm(u.text, years=True), []).append(j)
    for i, u in enumerate(prior):
        cands = by_key.get(norm(u.text, years=True))
        if cands:
            used_p.add(i)
            used_c.add(cands.pop(0))
            unchanged += 1

    # 2. greedy 1:1 on cosine, gated by lexical overlap
    ii, jj = np.where(S >= cfg.match_threshold)
    for k in np.argsort(-S[ii, jj]):
        i, j = int(ii[k]), int(jj[k])
        if i in used_p or j in used_c:
            continue
        p, c = prior[i], current[j]
        if _jaccard(content_words(p.text), content_words(c.text)) < cfg.pair_overlap:
            continue
        used_p.add(i)
        used_c.add(j)
        ratio = SequenceMatcher(None, norm(p.text, True), norm(c.text, True)).ratio()
        num_diff = numbers(p.text) != numbers(c.text)
        if ratio < cfg.unchanged_ratio or num_diff:
            ratio_nonum = SequenceMatcher(
                None,
                norm(_NUM_TOKEN.sub("", p.text), True),
                norm(_NUM_TOKEN.sub("", c.text), True),
            ).ratio()
            pairs.append(
                Pair(p, c, float(S[i, j]),
                     numeric_only=num_diff and ratio_nonum >= cfg.unchanged_ratio)
            )
        else:
            unchanged += 1

    # 3. unmatched: absent only if nothing in the WHOLE other year resembles it
    def absorbed(sim: float, a: str, b: str) -> bool:
        return sim >= cfg.absorb_threshold or (
            sim >= cfg.match_threshold
            and _overlap(content_words(a), content_words(b)) >= cfg.absorb_overlap
        )

    best_by_unit: dict[Unit, float] = {}
    removed: list[Unit] = []
    new_units: list[Unit] = []
    absorbed_p = absorbed_c = 0
    for i, u in enumerate(prior):
        best_by_unit[u] = float(S[i].max())
        if i in used_p:
            continue
        j = int(S[i].argmax())
        hit = absorbed(float(S[i, j]), u.text, current[j].text)
        if not hit and SW_p.size:
            k = int(SW_p[i].argmax())
            hit = absorbed(float(SW_p[i, k]), u.text, current[k].text + " " + current[k + 1].text)
        if hit:
            absorbed_p += 1
        else:
            removed.append(u)
    for j, u in enumerate(current):
        best_by_unit[u] = float(S[:, j].max())
        if j in used_c:
            continue
        i = int(S[:, j].argmax())
        hit = absorbed(float(S[i, j]), u.text, prior[i].text)
        if not hit and SW_c.size:
            k = int(SW_c[j].argmax())
            hit = absorbed(float(SW_c[j, k]), u.text, prior[k].text + " " + prior[k + 1].text)
        if hit:
            absorbed_c += 1
        else:
            new_units.append(u)

    # 3b. rescue: removed + new sentence in same item that are close = one reworded sentence
    p_idx = {u: i for i, u in enumerate(prior)}
    c_idx = {u: j for j, u in enumerate(current)}
    cand: list[tuple[float, Unit, Unit]] = []
    for r in removed:
        for n in new_units:
            if r.item != n.item:
                continue
            cos = float(S[p_idx[r], c_idx[n]])
            if cos < cfg.rescue_threshold:
                continue
            if _jaccard(content_words(r.text), content_words(n.text)) < cfg.rescue_overlap:
                continue
            cand.append((cos, r, n))
    cand.sort(key=lambda t: -t[0])
    taken_r: set[Unit] = set()
    taken_n: set[Unit] = set()
    for cos, r, n in cand:
        if r in taken_r or n in taken_n:
            continue
        taken_r.add(r)
        taken_n.add(n)
        pairs.append(Pair(r, n, cos))
    removed = [u for u in removed if u not in taken_r]
    new_units = [u for u in new_units if u not in taken_n]
    rescued = len(taken_r)


    # 4. blocks
    only_prior = set(p_by_item) - set(c_by_item)
    only_current = set(c_by_item) - set(p_by_item)
    blocks: list[Block] = []
    for item in sorted(only_current):
        us = c_by_item[item]
        blocks.append(Block("new", item, [], list(us), True,
                            nearest=max(best_by_unit[u] for u in us)))
    for item in sorted(only_prior):
        us = p_by_item[item]
        blocks.append(Block("removed", item, list(us), [], True,
                            nearest=max(best_by_unit[u] for u in us)))

    key = lambda u: (u.item, u.position)  # noqa: E731
    for cat, units in (
        ("removed", sorted((u for u in removed if u.item not in only_prior), key=key)),
        ("new", sorted((u for u in new_units if u.item not in only_current), key=key)),
    ):
        for g in _group(units, lambda u: u.item, lambda u: u.position, cfg.max_gap):
            near = max(best_by_unit[u] for u in g)
            if cat == "removed":
                blocks.append(Block(cat, g[0].item, g, [], nearest=near))
            else:
                blocks.append(Block(cat, g[0].item, [], g, nearest=near))

    for numeric in (False, True):
        chg = sorted(
            (p for p in pairs
             if p.current.item not in only_current and p.numeric_only == numeric),
            key=lambda p: (p.current.item, p.current.position),
        )
        for g in _group(chg, lambda p: p.current.item, lambda p: p.current.position, cfg.max_gap):
            blocks.append(
                Block(
                    "changed", g[0].current.item,
                    [p.prior for p in g], [p.current for p in g],
                    delta=sum(1 - p.cosine for p in g) / len(g),
                    nearest=min(p.cosine for p in g),
                    numeric_only=numeric,
                )
            )

    for b in blocks:
        b.salience = _salience(b)
    blocks.sort(key=lambda b: (b.numeric_only, -b.salience, b.item))

    coverage = {
        "prior_units": len(prior),
        "current_units": len(current),
        "unchanged": unchanged,
        "changed_pairs": len(pairs),
        "absorbed_prior": absorbed_p,
        "absorbed_current": absorbed_c,
        "removed_units": len(removed),
        "new_units": len(new_units),
        "rescued_pairs": rescued,
        "numeric_only_blocks": sum(b.numeric_only for b in blocks),
        "blocks": len(blocks),
        "sections_only_prior": sorted(only_prior),
        "sections_only_current": sorted(only_current),
    }
    return Detection(blocks, coverage)