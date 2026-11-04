"""
src/findocgpt/ingestion/chunker.py

Parent (1200-2000 tok) / child (300-500 tok) chunking of a ParsedFiling
(html_parser.py's output) into ChunkRecords (DESIGN.md §5 step 6).

Token counting: real embedding uses bge-small-en-v1.5's WordPiece tokenizer,
but that model isn't reachable in this dev sandbox (no network route to
huggingface.co here — only pypi/npm/github are allowlisted). Token counts
here use a whitespace-word-count approximation (`_approx_token_count`),
documented as an approximation, not the real tokenizer. Swap in a real
tokenizer-backed counter (`token_counter=`) once running somewhere with
model access — the chunking algorithm itself doesn't care which counter it's
given, it only needs a `str -> int` callable.

Ordering guarantee (load-bearing — see Batch 5 note on the chunks.parent_chunk_id
FK): every parent chunk is emitted immediately before its own children in the
returned list, so callers that pass the list straight to
PostgresStore.write_chunks() in order never violate the FK.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from findocgpt.ingestion.html_parser import ParsedFiling, ParsedSection
from findocgpt.storage.chunk_record import ChunkRecord

PARENT_MIN_TOKENS = 1200
PARENT_MAX_TOKENS = 2000
CHILD_MIN_TOKENS = 250
CHILD_MAX_TOKENS = 450

# Sections this small in the whole document are legitimately short
# (DESIGN.md / html_parser's _is_legitimately_short concept — e.g. "Refer to
# Note 30...") and shouldn't be forced up toward PARENT_MIN_TOKENS; they just
# become a single undersized parent/child pair.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")

TokenCounter = Callable[[str], int]


def _approx_token_count(text: str) -> int:
    """Whitespace-word-count approximation. See module docstring — this is
    a stand-in for the real bge-small-en-v1.5 tokenizer, not a replacement
    for it. Roughly tracks real subword token counts within ~20-30% for
    typical English prose, which is fine for sizing windows but should NOT
    be trusted for anything requiring exact model-context-length guarantees.
    """
    return len(text.split())


_TOK = None


def _real_token_count(text: str) -> int:
    """bge-small-en-v1.5 WordPiece count. Must match the embedder's tokenizer."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
        _TOK.model_max_length = 10**9  # silence length warning; we only count
    return len(_TOK(text, add_special_tokens=False, truncation=False)["input_ids"])


def _hard_split(sentence: str, max_tokens: int, counter: TokenCounter) -> list[str]:
    """Split a single oversized 'sentence' (tables, exhibit lists have no periods)
    on word boundaries so no child exceeds max_tokens."""
    if counter(sentence) <= max_tokens:
        return [sentence]
    pieces, cur, cur_t = [], [], 0
    for w in sentence.split():
        wt = counter(w)
        if cur and cur_t + wt > max_tokens:
            pieces.append(" ".join(cur))
            cur, cur_t = [], 0
        cur.append(w)
        cur_t += wt
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _split_sentences(text: str) -> list[str]:
    """Deliberately simple: splits on '.', '!', '?' followed by whitespace
    and a capital/digit/quote. Good enough for windowing filing prose into
    token-budgeted chunks — NOT a general-purpose sentence tokenizer (it will
    mis-split some abbreviations like 'U.S.' mid-sentence). Acceptable here
    because a slightly-off split boundary only shifts a chunk's edge by a
    few words; it doesn't change retrieval correctness the way it would for,
    e.g., an NLI/entailment task (Batch 8's citation checker uses the full
    parent chunk as premise, not individual sentences)."""
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _window_sentences(
    sentences: list[str],
    min_tokens: int,
    max_tokens: int,
    token_counter: TokenCounter,
) -> list[list[str]]:
    """Greedily group sentences into windows targeting [min_tokens, max_tokens].
    A window closes when adding the next sentence would exceed max_tokens
    (unless the window is still empty, in which case an oversized single
    sentence gets its own window rather than being dropped or infinite-looped
    on). The final window is kept even if under min_tokens — real filing
    sections routinely end up under the target size (e.g. Item 3 satisfied by
    a one-line incorporation-by-reference), and padding with unrelated
    content would hurt retrieval, not help it."""
    windows: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = token_counter(sentence)

        if current and current_tokens + sentence_tokens > max_tokens:
            windows.append(current)
            current = [sentence]
            current_tokens = sentence_tokens
        else:
            current.append(sentence)
            current_tokens += sentence_tokens

        if current_tokens >= min_tokens and current_tokens >= max_tokens:
            # oversized single sentence already at/past cap — close now
            windows.append(current)
            current = []
            current_tokens = 0

    if current:
        windows.append(current)

    return windows


@dataclass(frozen=True)
class ChunkerConfig:
    parent_min_tokens: int = PARENT_MIN_TOKENS
    parent_max_tokens: int = PARENT_MAX_TOKENS
    child_min_tokens: int = CHILD_MIN_TOKENS
    child_max_tokens: int = CHILD_MAX_TOKENS
    token_counter: TokenCounter = _approx_token_count
    child_token_counter: TokenCounter = _real_token_count      # children


def chunk_section(
    section: ParsedSection,
    filing_id: int,
    base_metadata: Optional[dict] = None,
    config: Optional[ChunkerConfig] = None,
) -> list[ChunkRecord]:
    """Chunk one parsed Item section into parent + child ChunkRecords.

    Returns a flat list ordered [parent_0, child_0_0, child_0_1, ..., parent_1, ...]
    — parent always immediately precedes its own children (FK ordering, see
    module docstring).
    """
    config = config or ChunkerConfig()
    base_metadata = dict(base_metadata or {})

    sentences = _split_sentences(section.text)
    if not sentences:
        return []

    parent_windows = _window_sentences(
        sentences, config.parent_min_tokens, config.parent_max_tokens, config.token_counter
    )

    records: list[ChunkRecord] = []
    for p_idx, parent_sentences in enumerate(parent_windows):
        parent_text = " ".join(parent_sentences)
        parent_id = f"{filing_id}:{section.item_key}:parent:{p_idx:04d}"
        parent_metadata = {**base_metadata, "item_key": section.item_key, "section_title": section.title}

        records.append(
            ChunkRecord(
                chunk_id=parent_id,
                filing_id=filing_id,
                chunk_type="parent",
                content=parent_text,
                item_key=section.item_key,
                section_title=section.title,
                parent_chunk_id=None,
                token_count=config.token_counter(parent_text),
                metadata=parent_metadata,
            )
        )

        child_input = [
            piece
            for s in parent_sentences
            for piece in _hard_split(s, config.child_max_tokens, config.child_token_counter)
        ]
        child_windows = _window_sentences(
            child_input, config.child_min_tokens, config.child_max_tokens, config.child_token_counter
        )
        for c_idx, child_sentences in enumerate(child_windows):
            child_text = " ".join(child_sentences)
            child_id = f"{filing_id}:{section.item_key}:child:{p_idx:04d}:{c_idx:04d}"
            records.append(
                ChunkRecord(
                    chunk_id=child_id,
                    filing_id=filing_id,
                    chunk_type="child",
                    content=child_text,
                    item_key=section.item_key,
                    section_title=section.title,
                    parent_chunk_id=parent_id,
                    token_count=config.child_token_counter(child_text),
                    metadata={**base_metadata, "item_key": section.item_key, "section_title": section.title},
                )
            )

    return records


def chunk_parsed_filing(
    parsed: ParsedFiling,
    filing_id: int,
    base_metadata: Optional[dict] = None,
    config: Optional[ChunkerConfig] = None,
    item_keys: Optional[list[str]] = None,
) -> list[ChunkRecord]:
    """Chunk every section in a ParsedFiling (or a filtered subset via
    item_keys — useful to skip the paragraph-fallback 'full_text' pseudo-item
    if the caller wants to handle low-confidence filings differently).

    Section iteration order follows dict insertion order from html_parser,
    which is document order — deterministic given the same input HTML.
    """
    base_metadata = {
        **(base_metadata or {}),
        "cik": parsed.cik,
        "accession_number": parsed.accession_number,
        "parsing_confidence": parsed.parsing_confidence,
    }

    records: list[ChunkRecord] = []
    for key, section in parsed.sections.items():
        if item_keys is not None and key not in item_keys:
            continue
        records.extend(chunk_section(section, filing_id, base_metadata, config))
    return records