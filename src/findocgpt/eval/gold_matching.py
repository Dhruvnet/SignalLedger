"""
Gold-chunk matching that survives the two things that broke the golden set.

Problem 1 -- chunk_ids are POSITIONAL, and embed a mutable filing_id.
    chunker.py builds ids as  "{filing_id}:{item}:child:{parent_idx}:{child_idx}".
    filing_id is a SERIAL that changes on every wipe/reingest, and the
    parent/child indices shift whenever html_parser/chunker output changes
    (table serialization landed 2026-09-19). Result seen in e2e_results.jsonl:
    gold "5:1A:child:0004:0000" (old MSFT) now names a TESLA chunk, so
    golden_qa.validate_gold_chunk_ids() would PASS on it -- the id exists, it
    just points at another company.

Problem 2 -- retrieval returns CHILD ids but the LLM reads PARENT text.
    retriever.py keeps the first child per parent and expands it to parent
    text. Sibling children ("child:0004:0001" vs "child:0004:0003") therefore
    carry IDENTICAL evidence. Exact-child comparison scores a hit as a miss
    whenever the retriever happened to keep a different sibling.

Use parent-level matching for retrieval metrics, and always run
`audit_gold_ownership` before trusting any gold_in_evidence number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

_ID_RE = re.compile(
    r"^(?P<filing>\d+):(?P<item>[0-9A-Za-z]+):(?P<kind>child|parent):"
    r"(?P<p>\d+)(?::(?P<c>\d+))?$"
)


@dataclass(frozen=True)
class ChunkRef:
    filing_id: int
    item: str
    kind: str
    parent_idx: int
    child_idx: Optional[int]


def parse_chunk_id(chunk_id: str) -> Optional[ChunkRef]:
    m = _ID_RE.match(chunk_id.strip())
    if not m:
        return None
    return ChunkRef(
        filing_id=int(m["filing"]),
        item=m["item"],
        kind=m["kind"],
        parent_idx=int(m["p"]),
        child_idx=int(m["c"]) if m["c"] is not None else None,
    )


def parent_key(chunk_id: str) -> Optional[tuple[int, str, int]]:
    """(filing_id, item, parent_idx) -- identical for all sibling children."""
    ref = parse_chunk_id(chunk_id)
    return (ref.filing_id, ref.item, ref.parent_idx) if ref else None


def any_year_key(
    chunk_id: str, filing_meta: dict[int, dict]
) -> Optional[tuple[str, str, int]]:
    """(cik, item, parent_idx), ignoring fiscal year. APPROXIMATE: parent_idx
    can differ between years when the text changed. Use only for questions
    that state no fiscal year (the system's default-year choice is then
    arbitrary, so a same-section hit in the other year is a fair match)."""
    ref = parse_chunk_id(chunk_id)
    meta = filing_meta.get(ref.filing_id) if ref else None
    if not ref or not meta:
        return None
    return (meta["cik"], ref.item, ref.parent_idx)


def gold_hit(
    gold_ids: Iterable[str],
    evidence_ids: Iterable[str],
    *,
    level: str = "parent",
    filing_meta: Optional[dict[int, dict]] = None,
) -> bool:
    """True if ANY gold chunk is covered by the evidence.

    level="child"           exact chunk_id (old behaviour)
    level="parent"          same filing+item+parent (what the LLM actually read)
    level="parent_any_year" same company+item+parent, any fiscal year
                            (requires filing_meta)
    """
    gold = list(gold_ids)
    evidence = list(evidence_ids)
    if level == "child":
        return bool(set(gold) & set(evidence))
    if level == "parent":
        ev = {parent_key(e) for e in evidence} - {None}
        return any(parent_key(g) in ev for g in gold if parent_key(g))
    if level == "parent_any_year":
        if filing_meta is None:
            raise ValueError("parent_any_year needs filing_meta")
        ev = {any_year_key(e, filing_meta) for e in evidence} - {None}
        return any(
            any_year_key(g, filing_meta) in ev
            for g in gold
            if any_year_key(g, filing_meta)
        )
    raise ValueError(f"unknown level {level!r}")


def gold_coverage(
    gold_ids: Iterable[str],
    evidence_ids: Iterable[str],
    *,
    level: str = "parent",
    filing_meta: Optional[dict[int, dict]] = None,
) -> float:
    """Fraction of gold chunks covered (0..1). Use this, not gold_hit, for
    cross-year / multi-gold questions: gqa_035 needs BOTH the FY22 and FY23
    chunk, and "any gold present" hides that only one side was retrieved."""
    gold = list(gold_ids)
    if not gold:
        return 1.0
    evidence = list(evidence_ids)
    covered = sum(
        gold_hit([g], evidence, level=level, filing_meta=filing_meta) for g in gold
    )
    return covered / len(gold)


def audit_gold_ownership(
    gold_ids: Iterable[str],
    expected_ticker: Optional[str],
    filing_meta: dict[int, dict],
) -> list[str]:
    """Return human-readable problems for one question's gold ids. Empty
    list = every gold id belongs to a real filing of the expected company.

    filing_meta: {filing_id: {"cik", "ticker", "fiscal_year"}}, built from
    PostgresStore.list_filings(). Catches the silent case where a stale id
    still EXISTS but belongs to the wrong company.
    """
    problems: list[str] = []
    for gid in gold_ids:
        ref = parse_chunk_id(gid)
        if ref is None:
            problems.append(f"{gid}: not a valid chunk_id shape")
            continue
        meta = filing_meta.get(ref.filing_id)
        if meta is None:
            problems.append(f"{gid}: filing_id {ref.filing_id} not in corpus")
            continue
        if expected_ticker and meta.get("ticker") and (
            meta["ticker"].upper() != expected_ticker.upper()
        ):
            problems.append(
                f"{gid}: belongs to {meta['ticker']} FY{meta['fiscal_year']}, "
                f"question is about {expected_ticker}"
            )
    return problems
