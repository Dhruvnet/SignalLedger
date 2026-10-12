"""
src/findocgpt/ingestion/html_parser.py

10-K section segmentation.

Known bug #1 (earlier live validation): a naive "first match wins" regex scan
pulls ~53 candidate Item-header matches out of a real filing when only ~15 are
genuine — SEC's Table of Contents lists every Item label a second time near the
top, usually as a dotted-leader / page-number line. Fixed via TOC-shape
detection + last-occurrence fallback (see _resolve_final_matches).

Known bug #2 (hit live on AAPL during Batch 3 testing): a body-text
cross-reference like "...as discussed in Item 1C of this report..." can land on
its own line after HTML flattening and get misread as a real heading, producing
a near-empty garbage section. Fixed via a header-shape filter (real headers are
short and title-cased; sentence fragments aren't) plus dropping "1C" from the
strict confidence floor, since it wasn't a mandatory item before the SEC's
cybersecurity-disclosure rule took effect for fiscal years ending on/after
Dec 15, 2023 — its absence in older filings is expected, not a parsing failure.

Known bug #3 (hit live on MSFT FY2023 -- section_titles coming out as "RIS",
"B", "FINANCIAL STATE", "EXECUTI"): BeautifulSoup's get_text(separator="\n")
inserts a newline at EVERY tag boundary, inline or block. SEC filing headers
are frequently styled with nested inline tags for letter-spacing/kerning --
e.g. "Item 1A. RIS<span style='...'>K FACTORS</span>" -- which get_text was
splitting into two separate text lines ("Item 1A. RIS" / "K FACTORS"). The
regex then matched only the first fragment as the header, truncating the
title mid-word, and the second fragment became an orphaned body line. Fixed
by only inserting line breaks at block-level tag boundaries (p, div, tr, td,
li, h1-h6, br, table) and letting inline tags merge back into their parent
line -- see _html_to_lines and _BLOCK_TAGS.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup

from findocgpt.ingestion.sec_client import get_html
from findocgpt.ingestion.fiscal_year_matcher import FilingMatch

# Canonical Item ordering for a standard 10-K. Used for confidence scoring only —
# filings legitimately omit items (many issuers skip 1B/6), so this never gates
# a hard failure, only the parsing_confidence flag.
CANONICAL_ITEM_ORDER = [
    "1",
    "1A",
    "1B",
    "1C",
    "2",
    "3",
    "4",  # Part I
    "5",
    "6",
    "7",
    "7A",
    "8",
    "9",
    "9A",
    "9B",
    "9C",  # Part II
    "10",
    "11",
    "12",
    "13",
    "14",  # Part III
    "15",
    "16",  # Part IV
]

# Items the drift agent (Batch 9) reads and that gate confidence. "1C" is
# deliberately excluded from this strict floor — it's only mandatory for
# fiscal years ending on/after 2023-12-15, so plenty of legitimate filings
# (including AAPL FY2023) don't have it. If it IS found, it's still surfaced
# in `sections`, just not required for a "high" confidence score.
CORE_ITEMS = {"1A", "3", "7"}

MIN_SECTION_CHARS = (
    150  # below this, a "found" core section is treated as TOC/noise leakage
)
MAX_HEADER_LINE_CHARS = (
    160  # real headers are short; longer lines are prose, not headings
)
MAX_HEADER_TITLE_WORDS = 20  # "Item 7A. Quantitative and Qualitative Disclosures About Market Risk" ~ 9 words

# Block-level tags that represent real visual line breaks in a rendered
# filing. Only these get an explicit \n inserted before/after them.
# Everything else (span, b, i, font, a, sup, sub, ...) is treated as inline
# and left to merge into whatever block line contains it -- this is what
# keeps a kerning-styled header like "RIS<span>K FACTORS</span>" as one
# logical line instead of fragmenting at the span boundary.
_BLOCK_TAGS = (
    "p",
    "div",
    "tr",
    "td",
    "th",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "br",
    "table",
    "section",
    "article",
)

_ITEM_LINE_RE = re.compile(
    r"^\s*item\s+(\d{1,2})([a-c])?\.?\s*[\-\u2013\u2014:]?\s*(.*?)\s*$",
    re.IGNORECASE,
)
# TOC lines end in a page number, with or without dot leaders:
# "Item 1A. Risk Factors ......... 14"  or  "Item 1A. Risk Factors 14"
_TOC_TRAILING_PAGE_RE = re.compile(
    r"(\.{2,}\s*\d{1,4}|[ \t]{2,}\d{1,4}|\s\|\s*\d{1,4})\s*$"
)

_LEGITIMATE_SHORT_SECTION_RE = re.compile(
    r"^(none\.?|not applicable\.?|n/a\.?|refer to|incorporated by reference|see (note|part|item|our))",
    re.IGNORECASE,
)


def _is_legitimately_short(text: str) -> bool:
    """Some core items are legitimately one sentence — large filers commonly
    satisfy Item 3 by incorporating a financial-statement note by reference
    rather than repeating it (hit live on JPM: 'Refer to Note 30 for a
    description of the Firm's material legal proceedings.'), and Item 1B/1C
    are routinely just 'None.' or 'Not applicable.'. MIN_SECTION_CHARS exists
    to catch TOC leakage, not to penalize genuinely short, legally-complete
    disclosures — those two cases need to be told apart, not conflated."""
    return bool(_LEGITIMATE_SHORT_SECTION_RE.match(text.strip()))


class ParsingError(Exception):
    """Raised only for truly unrecoverable input (e.g. empty HTML) — everything
    else degrades to the paragraph fallback with parsing_confidence: low."""


@dataclass(frozen=True)
class ItemMatch:
    item_key: str
    title: str
    line_no: int
    is_toc_like: bool


@dataclass(frozen=True)
class ParsedSection:
    item_key: str
    title: str
    text: str
    start_line: int


@dataclass(frozen=True)
class ParsedFiling:
    cik: str
    accession_number: str
    sections: dict[str, ParsedSection]
    parsing_confidence: str  # "high" | "low"
    matches_found: int
    fallback_used: bool


def _normalize_item_key(number: str, letter: Optional[str]) -> str:
    return f"{number}{(letter or '').upper()}"


_OPEN_FRAGMENTS = {"$", "(", "$("}
_CLOSE_FRAGMENTS = {")", "%", ")%"}


def _merge_cell_fragments(cells: list[str]) -> list[str]:
    """SEC tables put '$', '(', ')' and '%' in their own <td>. Re-attach them
    to the number they belong to: ['$', '(', '85', ')'] -> ['$(85)'],
    ['259', '%'] -> ['259%']. Exact-match cells only, so labels are safe."""
    out: list[str] = []
    for c in cells:
        if out and out[-1] in _OPEN_FRAGMENTS:
            out[-1] += c
        elif out and c in _CLOSE_FRAGMENTS:
            out[-1] += c
        else:
            out.append(c)
    return out


def _serialize_tables(soup: BeautifulSoup) -> None:
    """Pre-pass before _html_to_lines' block-tag line-breaking: flatten
    each <table> into one line per <tr>, cells joined by ' | ', so a row
    like 'Interest income | $1,066 | $297 | $56' survives as one logical
    line instead of fragmenting into 7+ disconnected single-token lines
    (UPDATE.MD §4.11 — Tesla FY2023 interest income unattributable to any
    year once flattened). Runs BEFORE _BLOCK_TAGS insert_before/after, so
    by the time that pass sees the table, the whole thing is already one
    text blob per row and never gets re-split at td/tr boundaries.

    Known limits, stated not hidden: merged cells (colspan/rowspan) are
    NOT re-expanded — a spanned cell serializes once, at its own position,
    so downstream column alignment across such rows is not guaranteed.
    Nested tables: inner table's own rows serialize first (bottom-up via
    find_all order reversed below), so they appear as flattened text
    inside their parent <td> rather than misparsed as sibling rows.
    Multi-row headers (two <tr> of <th> before data rows) are NOT merged
    into one header line — each stays its own line; synthesis still sees
    both, just not pre-joined. Good enough for single-header-row tables,
    which covers the observed case; flag if a multi-header 10-K table
    still fails after this fix."""
    # reversed: process innermost tables first, so nested table text is
    # already flattened by the time an outer table's row is serialized
    for table in reversed(soup.find_all("table")):
        row_lines = []
        for tr in table.find_all("tr", recursive=False) or table.find_all("tr"):
            cells = tr.find_all(["td", "th"], recursive=False) or tr.find_all(
                ["td", "th"]
            )
            cell_texts = [c.get_text(separator=" ", strip=True) for c in cells]
            cell_texts = [t for t in cell_texts if t]
            cell_texts = _merge_cell_fragments(cell_texts)
            if cell_texts:
                row_lines.append(" | ".join(cell_texts))
        table.replace_with("\n" + "\n".join(row_lines) + "\n")


def _html_to_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()

    _serialize_tables(soup)  # table's own <tr>/<td> get caught by the
    # generic block-boundary \n insertion first
    # and rows fragment same as before this fix
    # Insert explicit line breaks ONLY at block-level boundaries. Inline
    # tags (span, b, i, font, a, sup, sub, ...) get no separator inserted,
    # so a header split across nested inline elements for styling -- e.g.
    # "Item 1A. RIS<span>K FACTORS</span>" -- merges back into one line
    # instead of fragmenting into "RIS" / "K FACTORS" as two lines.
    # get_text(separator="\n") did this splitting unconditionally at every
    # tag boundary (inline included), which is what produced garbled
    # section_titles like "RIS", "B", "FINANCIAL STATE", "EXECUTI" (Batch 3
    # bug #3, hit live on MSFT FY2023).
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = soup.get_text(separator="")
    lines: list[str] = []
    for line in text.split("\n"):
        collapsed = re.sub(r"[ \t\xa0]+", " ", line).strip()
        if collapsed:
            lines.append(collapsed)
    return lines


def _looks_like_real_header(raw_line: str, title: str) -> bool:
    """Filters out sentence-fragment false positives (e.g. an in-prose
    cross-reference to 'Item 1C') that happen to start a line after HTML
    flattening. Real headers are short and title-shaped; sentence fragments
    run long and/or carry many lowercase filler words."""
    if len(raw_line) > MAX_HEADER_LINE_CHARS:
        return False
    if not title:
        return False
    if title[0].isalpha() and title[0].islower():
        return False  # prose like "Item 1C of this report..." has no title-case heading
    if len(title.split()) > MAX_HEADER_TITLE_WORDS:
        return False
    return True


def _find_item_matches(lines: list[str]) -> list[ItemMatch]:
    matches: list[ItemMatch] = []
    for i, line in enumerate(lines):
        m = _ITEM_LINE_RE.match(line)
        if not m:
            continue
        number, letter, rest = m.group(1), m.group(2), m.group(3)
        rest = rest.lstrip("| ").strip()  # table-serialized header: "Item 1A. | Risk Factors"
        item_key = _normalize_item_key(number, letter)
        if item_key not in CANONICAL_ITEM_ORDER:
            continue  # stray "item 47" style false positive from a data table

        is_toc_like = bool(_TOC_TRAILING_PAGE_RE.search(line)) or len(rest) == 0
        title = _TOC_TRAILING_PAGE_RE.sub("", rest).strip() or rest.strip()

        if not _looks_like_real_header(line, title):
            continue  # drop prose false positives before they ever compete for the slot

        matches.append(ItemMatch(item_key, title, i, is_toc_like))
    return matches


def _resolve_final_matches(
    matches: list[ItemMatch], lines: list[str]
) -> list[ItemMatch]:
    """Per item key, pick the first non-TOC occurrence whose body is
    substantial. TOC entries have near-empty bodies (next entry follows
    immediately); running page headers repeat INSIDE the body, so the first
    substantial occurrence is the real heading. If none qualifies (a
    legitimately short section like 'None.'), fall back to the last
    non-TOC occurrence."""
    ordered = sorted(matches, key=lambda m: m.line_no)

    def body_chars(i: int) -> int:
        key = ordered[i].item_key
        j = i + 1
        while j < len(ordered) and ordered[j].item_key == key:
            j += 1
        end = ordered[j].line_no if j < len(ordered) else len(lines)
        return sum(len(t) for t in lines[ordered[i].line_no + 1 : end])

    by_key: dict[str, list[int]] = {}
    for i, m in enumerate(ordered):
        by_key.setdefault(m.item_key, []).append(i)

    resolved = []
    for idxs in by_key.values():
        pool = [i for i in idxs if not ordered[i].is_toc_like] or idxs
        substantial = [i for i in pool if body_chars(i) >= MIN_SECTION_CHARS]
        resolved.append(ordered[substantial[0] if substantial else pool[-1]])

    resolved.sort(key=lambda m: m.line_no)
    return resolved


def _build_sections(
    lines: list[str], resolved: list[ItemMatch]
) -> dict[str, ParsedSection]:
    sections: dict[str, ParsedSection] = {}
    for idx, m in enumerate(resolved):
        start = m.line_no
        end = resolved[idx + 1].line_no if idx + 1 < len(resolved) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        sections[m.item_key] = ParsedSection(m.item_key, m.title, body, start)
    return sections


def _paragraph_fallback(lines: list[str]) -> dict[str, ParsedSection]:
    return {
        "full_text": ParsedSection(
            item_key="full_text",
            title="Unparsed document",
            text="\n".join(lines),
            start_line=0,
        )
    }


def _score_confidence(sections: dict[str, ParsedSection]) -> str:
    core_found = CORE_ITEMS & sections.keys()
    if len(core_found) < len(CORE_ITEMS) - 1:
        return "low"
    for key in core_found:
        text = sections[key].text
        if len(text) < MIN_SECTION_CHARS and not _is_legitimately_short(text):
            return "low"
    return "high"


def parse_filing_sections(html: str, cik: str, accession_number: str) -> ParsedFiling:
    """Segment a 10-K's raw HTML into Item sections with TOC dedup, flagging
    parsing_confidence per DESIGN.md §7 failure-handling contract."""
    if not html or not html.strip():
        raise ParsingError(f"Empty HTML for CIK {cik}, accession {accession_number}.")

    lines = _html_to_lines(html)
    raw_matches = _find_item_matches(lines)

    if not raw_matches:
        return ParsedFiling(
            cik=cik,
            accession_number=accession_number,
            sections=_paragraph_fallback(lines),
            parsing_confidence="low",
            matches_found=0,
            fallback_used=True,
        )

    resolved = _resolve_final_matches(raw_matches, lines)
    sections = _build_sections(lines, resolved)

    return ParsedFiling(
        cik=cik,
        accession_number=accession_number,
        sections=sections,
        parsing_confidence=_score_confidence(sections),
        matches_found=len(raw_matches),
        fallback_used=False,
    )


def fetch_and_parse(filing: FilingMatch, use_cache: bool = True) -> ParsedFiling:
    """Convenience glue for Batch 2 -> Batch 3: take a FilingMatch (from
    fiscal_year_matcher.match_fiscal_year) straight to parsed sections."""
    html = get_html(
        cik=filing.cik,
        accession_number=filing.accession_number,
        primary_document=filing.primary_document,
        use_cache=use_cache,
    )
    return parse_filing_sections(
        html, cik=filing.cik, accession_number=filing.accession_number
    )


def get_section(parsed: ParsedFiling, item_key: str) -> Optional[ParsedSection]:
    return parsed.sections.get(item_key.upper())
