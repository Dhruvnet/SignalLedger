"""Deterministic, offline alignment for cross-filing disclosure drift.

The drift agent compares sentence-sized units instead of retrieval-ranked
chunks.  That makes absence claims meaningful: every unit from both selected
sections participates in the alignment before an LLM is asked to describe a
candidate.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Iterable


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])" )
_WORD = re.compile(r"[a-z0-9]+")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NOISE = re.compile(r"^(?:table of contents|page\s+\d+|\d+)$", re.I)


@dataclass(frozen=True)
class Unit:
    text: str
    chunk_id: str
    section: str
    position: int


@dataclass(frozen=True)
class Alignment:
    prior: Unit | None
    current: Unit | None
    similarity: float


@dataclass(frozen=True)
class DriftCandidate:
    category: str
    section: str
    current_chunk_id: str | None
    prior_chunk_id: str | None
    current_text: str
    prior_text: str
    delta_score: float

    def as_dict(self) -> dict:
        return asdict(self)


def _normalise(text: str, *, replace_years: bool = False) -> str:
    text = text.lower()
    if replace_years:
        text = _YEAR.sub("<year>", text)
    return " ".join(_WORD.findall(text))


def _similarity(left: str, right: str) -> float:
    left_words, right_words = set(_normalise(left).split()), set(_normalise(right).split())
    if not left_words or not right_words:
        return 0.0
    jaccard = len(left_words & right_words) / len(left_words | right_words)
    sequence = SequenceMatcher(None, _normalise(left), _normalise(right)).ratio()
    return max(jaccard, sequence)


def split_units(
    text: str,
    *,
    chunk_id: str = "",
    section: str = "",
    start_position: int = 0,
) -> list[Unit]:
    """Split one stored chunk into citeable sentences and remove layout noise."""
    cleaned_lines = [
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip() and not _NOISE.match(" ".join(line.split()))
    ]
    sentences = [
        sentence.strip()
        for line in cleaned_lines
        for sentence in _SENTENCE_SPLIT.split(line)
        if len(sentence.strip()) >= 30
    ]
    return [
        Unit(sentence, chunk_id, section, start_position + index)
        for index, sentence in enumerate(sentences)
    ]


def units_from_chunks(chunks: Iterable[dict]) -> list[Unit]:
    """Create units while retaining the child-chunk id required for citations."""
    units: list[Unit] = []
    position = 0
    for chunk in chunks:
        chunk_units = split_units(
            str(chunk.get("text", "")),
            chunk_id=str(chunk.get("chunk_id", "")),
            section=str(chunk.get("item_key") or chunk.get("section") or "1A"),
            start_position=position,
        )
        units.extend(chunk_units)
        position += len(chunk_units)
    return units


def align(
    prior_units: list[Unit], current_units: list[Unit], *, similarity_threshold: float = 0.72
) -> list[Alignment]:
    """Greedily align the strongest same-section sentence pairs.

    Exact normalized matches are always paired.  A lexical match must clear
    ``similarity_threshold``; all remaining units become unmatched candidates.
    """
    unmatched_prior = set(range(len(prior_units)))
    unmatched_current = set(range(len(current_units)))
    pairs: list[tuple[float, int, int]] = []
    for p_index, prior in enumerate(prior_units):
        for c_index, current in enumerate(current_units):
            if prior.section != current.section:
                continue
            score = _similarity(prior.text, current.text)
            if score >= similarity_threshold or _normalise(prior.text) == _normalise(current.text):
                pairs.append((score, p_index, c_index))

    matched: list[Alignment] = []
    for score, p_index, c_index in sorted(pairs, reverse=True):
        if p_index not in unmatched_prior or c_index not in unmatched_current:
            continue
        unmatched_prior.remove(p_index)
        unmatched_current.remove(c_index)
        matched.append(Alignment(prior_units[p_index], current_units[c_index], score))

    matched.extend(Alignment(prior_units[index], None, 0.0) for index in sorted(unmatched_prior))
    matched.extend(Alignment(None, current_units[index], 0.0) for index in sorted(unmatched_current))
    return matched


def _year_only_change(prior: str, current: str) -> bool:
    return _normalise(prior, replace_years=True) == _normalise(current, replace_years=True)


def build_candidates(
    alignments: list[Alignment], *, delta_threshold: float = 0.12
) -> list[DriftCandidate]:
    """Turn an alignment into citeable new, removed, and changed candidates."""
    candidates: list[DriftCandidate] = []
    for match in alignments:
        if match.prior is None and match.current is not None:
            candidates.append(
                DriftCandidate("new", match.current.section, match.current.chunk_id, None,
                               match.current.text, "", 1.0)
            )
        elif match.current is None and match.prior is not None:
            candidates.append(
                DriftCandidate("removed", match.prior.section, None, match.prior.chunk_id,
                               "", match.prior.text, 1.0)
            )
        elif match.prior is not None and match.current is not None:
            delta = 1.0 - match.similarity
            if delta >= delta_threshold and not _year_only_change(match.prior.text, match.current.text):
                candidates.append(
                    DriftCandidate("changed", match.current.section, match.current.chunk_id,
                                   match.prior.chunk_id, match.current.text, match.prior.text, delta)
                )
    return candidates
