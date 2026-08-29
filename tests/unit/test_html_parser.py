"""
Batch 3 definition of done: parse 5+ different filers, confirm Item 1A / 1C / 3 / 7
extracted correctly, parsing_confidence: low fires on a messy filing.
Runs against real cached HTML via sec_client.get_html — no mocks.
"""

import pytest
from findocgpt.ingestion.cik_resolver import resolve
from findocgpt.ingestion.fiscal_year_matcher import match_fiscal_year
from findocgpt.ingestion.html_parser import fetch_and_parse, get_section, parse_filing_sections

FILERS = [
    ("AAPL", 2023),
    ("MSFT", 2023),
    ("TSLA", 2023),
    ("JPM", 2023),
    ("KO", 2023),
]


@pytest.mark.parametrize("ticker,fy", FILERS)
def test_core_items_extracted(ticker, fy):
    entity = resolve(ticker)
    filing = match_fiscal_year(entity.cik, fy)
    parsed = fetch_and_parse(filing)

    for item in ("1A", "3", "7"):
        section = get_section(parsed, item)
        assert section is not None, f"{ticker} FY{fy}: missing Item {item}"
        assert len(section.text) > 0, f"{ticker} FY{fy}: Item {item} is empty"

    # Length-based TOC-leak detection lives in parsing_confidence now (it knows
    # the difference between a leaked TOC fragment and a legitimately short,
    # e.g. incorporated-by-reference, disclosure) — don't re-hardcode a raw
    # character threshold here, that's exactly what broke on JPM's Item 3.
    assert parsed.parsing_confidence == "high", f"{ticker} FY{fy}: expected high confidence"


def test_toc_dedup_resolves_duplicate_headers():
    """Direct, non-network regression test for the known TOC-duplication bug:
    when an Item label appears twice — once as a TOC entry with a trailing
    page number, once as the real heading — dedup must keep the real heading's
    content, not the TOC fragment, and must not produce duplicate sections."""
    html = """
    <html><body>
    <p>TABLE OF CONTENTS</p>
    <p>Item 1A. Risk Factors .......... 14</p>
    <p>Item 3. Legal Proceedings .......... 40</p>
    <p>PART I</p>
    <p>Item 1A. Risk Factors</p>
    <p>""" + ("Real risk factor content. " * 20) + """</p>
    <p>Item 3. Legal Proceedings</p>
    <p>""" + ("Real legal proceedings content. " * 20) + """</p>
    </body></html>
    """
    parsed = parse_filing_sections(html, cik="0000000000", accession_number="test")
    assert "1A" in parsed.sections
    assert "3" in parsed.sections
    assert "Real risk factor content" in parsed.sections["1A"].text
    assert "Real legal proceedings content" in parsed.sections["3"].text
    # the TOC's dotted-leader/page-number fragments must not have won the slot
    assert "14" != parsed.sections["1A"].text.strip()
    assert "40" != parsed.sections["3"].text.strip()


def test_toc_dedup_no_duplicate_sections_in_live_filing():
    """Softer live-data sanity check: dedup can only collapse duplicates or
    filter false positives, never invent extra sections — so matches_found
    should never be less than the number of resolved sections, and every
    resolved section key must be unique."""
    entity = resolve("AAPL")
    filing = match_fiscal_year(entity.cik, 2023)
    parsed = fetch_and_parse(filing)
    assert parsed.matches_found >= len(parsed.sections)
    assert len(parsed.sections) == len(set(parsed.sections.keys()))


def test_inline_span_header_not_fragmented():
    """Regression test for Batch 3 bug #3 (hit live on MSFT FY2023): a header
    styled with a nested inline tag for kerning/letter-spacing --
    'Item 1A. RIS<span>K FACTORS</span>' -- must not fragment into two lines
    at the span boundary. get_text(separator="\\n") did this unconditionally
    at every tag boundary; _html_to_lines now only breaks at block-level tags."""
    html = """
    <html><body>
    <p>Item 1A. RIS<span style="letter-spacing:1px">K FACTORS</span></p>
    <p>""" + ("Real risk factor content. " * 20) + """</p>
    <p>Item 1B. Unresolved Staff Comments</p>
    <p>None.</p>
    <p>Item 3. Legal Proceedings</p>
    <p>""" + ("Real legal proceedings content. " * 20) + """</p>
    <p>Item 7. Management Discussion</p>
    <p>""" + ("Real MD&A content. " * 20) + """</p>
    </body></html>
    """
    parsed = parse_filing_sections(html, cik="0000000000", accession_number="test")
    assert "1A" in parsed.sections
    assert parsed.sections["1A"].title == "RISK FACTORS", (
        f"header fragmented at inline tag boundary, got {parsed.sections['1A'].title!r}"
    )
    assert "Real risk factor content" in parsed.sections["1A"].text
    
    

def test_messy_filing_flags_low_confidence():
    garbage_html = "<html><body><p>Not a real 10-K, no Item headers here.</p></body></html>"
    parsed = parse_filing_sections(garbage_html, cik="0000000000", accession_number="test")
    assert parsed.parsing_confidence == "low"
    assert parsed.fallback_used is True