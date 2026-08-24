from __future__ import annotations

import pytest

from findocgpt.ingestion.chunker import (
    ChunkerConfig,
    chunk_parsed_filing,
    chunk_section,
    _approx_token_count,
    _split_sentences,
    _window_sentences,
)
from findocgpt.ingestion.html_parser import parse_filing_sections


def _synthetic_10k_html(risk_sentences: int = 500, mdna_sentences: int = 250) -> str:
    """Real 10-K-shaped HTML, parsed with the REAL html_parser.py — no
    network needed since parse_filing_sections works on raw HTML directly.
    Sized to force multi-parent chunking for at least one section."""
    risk_body = "Our business faces material risk from adverse market conditions. " * risk_sentences
    mdna_body = "Revenue increased year over year due to strong demand. " * mdna_sentences
    legal_body = "Refer to Note 30 for a description of material legal proceedings."
    return f"""
    <html><body>
    <p>Item 1A. Risk Factors</p>
    <p>{risk_body}</p>
    <p>Item 3. Legal Proceedings</p>
    <p>{legal_body}</p>
    <p>Item 7. Management's Discussion and Analysis</p>
    <p>{mdna_body}</p>
    <p>Item 8. Financial Statements</p>
    <p>See attached.</p>
    </body></html>
    """


@pytest.fixture
def parsed_filing():
    html = _synthetic_10k_html()
    return parse_filing_sections(html, cik="320193", accession_number="000032019323000106")


def test_sentence_split_basic():
    text = "First sentence. Second sentence! Third one? Fourth."
    sentences = _split_sentences(text)
    assert sentences == ["First sentence.", "Second sentence!", "Third one?", "Fourth."]


def test_sentence_split_empty():
    assert _split_sentences("") == []
    assert _split_sentences("   ") == []


def test_window_sentences_respects_max_tokens():
    sentences = ["word " * 100 for _ in range(10)]  # ~100 tokens each, 10 sentences = ~1000
    windows = _window_sentences(sentences, min_tokens=300, max_tokens=500, token_counter=_approx_token_count)
    for w in windows:
        total = sum(_approx_token_count(s) for s in w)
        assert total <= 500 or len(w) == 1  # single oversized sentence is the only exception


def test_window_sentences_last_window_can_be_undersized():
    """A short trailing remainder (e.g. legitimately-short Item 3) must not
    get dropped or force-merged into an oversized window."""
    sentences = ["Refer to Note 30 for a description of material legal proceedings."]
    windows = _window_sentences(sentences, min_tokens=300, max_tokens=500, token_counter=_approx_token_count)
    assert len(windows) == 1
    assert windows[0] == sentences


def test_chunk_section_parent_precedes_its_children(parsed_filing):
    """Load-bearing for the chunks.parent_chunk_id FK (Batch 5) — every
    parent must appear in the list before any of its own children."""
    section = parsed_filing.sections["1A"]
    records = chunk_section(section, filing_id=1, base_metadata={"cik": "320193"})

    assert records, "expected at least one parent+child group"
    seen_parent_ids = set()
    for r in records:
        if r.chunk_type == "parent":
            seen_parent_ids.add(r.chunk_id)
        elif r.chunk_type == "child":
            assert r.parent_chunk_id in seen_parent_ids, (
                f"child {r.chunk_id} references parent {r.parent_chunk_id} "
                f"before that parent appeared in the list"
            )


def test_chunk_section_parent_token_bounds_respected(parsed_filing):
    section = parsed_filing.sections["1A"]  # sized to force >1 parent window
    records = chunk_section(section, filing_id=1)
    parents = [r for r in records if r.chunk_type == "parent"]
    assert len(parents) >= 2, "test fixture should be large enough to force multiple parent windows"
    # every parent except possibly the last should be within/near the target band
    for p in parents[:-1]:
        assert p.token_count <= ChunkerConfig().parent_max_tokens


def test_chunk_section_child_token_bounds_respected(parsed_filing):
    section = parsed_filing.sections["1A"]
    records = chunk_section(section, filing_id=1)
    children = [r for r in records if r.chunk_type == "child"]
    assert children
    for c in children[:-1]:  # last child of last parent may be undersized
        assert c.token_count <= ChunkerConfig().child_max_tokens


def test_legitimately_short_section_produces_single_pair(parsed_filing):
    """Item 3 in the fixture is a one-line incorporation-by-reference —
    must not be padded up toward 1200 tokens."""
    section = parsed_filing.sections["3"]
    records = chunk_section(section, filing_id=1)
    parents = [r for r in records if r.chunk_type == "parent"]
    children = [r for r in records if r.chunk_type == "child"]
    assert len(parents) == 1
    assert len(children) == 1
    assert parents[0].token_count < ChunkerConfig().parent_min_tokens
    assert children[0].content == parents[0].content


def test_chunk_parsed_filing_covers_all_sections(parsed_filing):
    records = chunk_parsed_filing(parsed_filing, filing_id=42, base_metadata={"ticker": "AAPL"})
    item_keys_present = {r.item_key for r in records}
    assert item_keys_present == set(parsed_filing.sections.keys())

    # metadata propagation
    for r in records:
        assert r.metadata["ticker"] == "AAPL"
        assert r.metadata["cik"] == "320193"
        assert r.metadata["parsing_confidence"] in ("high", "low")
        assert r.filing_id == 42


def test_chunk_parsed_filing_item_keys_filter(parsed_filing):
    records = chunk_parsed_filing(parsed_filing, filing_id=1, item_keys=["1A"])
    assert all(r.item_key == "1A" for r in records)
    assert records  # non-empty


def test_chunk_ids_globally_unique(parsed_filing):
    records = chunk_parsed_filing(parsed_filing, filing_id=1)
    ids = [r.chunk_id for r in records]
    assert len(ids) == len(set(ids))


def test_empty_section_produces_no_chunks():
    from findocgpt.ingestion.html_parser import ParsedSection

    empty_section = ParsedSection(item_key="6", title="Reserved", text="", start_line=0)
    records = chunk_section(empty_section, filing_id=1)
    assert records == []
