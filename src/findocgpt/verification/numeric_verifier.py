"""
src/findocgpt/verification/numeric_verifier.py

Dual-path numeric verification (DESIGN.md Â§7.1). Two independent extraction
paths for the same fact:

  Path A â€” number extracted directly from filing text (regex over the parsed
           section), with unit-scale normalization ("$391.0 billion" ->
           391_000_000_000.0).
  Path B â€” the same concept pulled from XBRL companyconcept (structured,
           filer-reported), via ingestion/xbrl_client.py's already-validated
           tag-fallback + period-length filtering (Batch 4). Not
           reimplemented here â€” imported directly, one source of truth for
           "how do we get a clean annual XBRL fact."

Classification is 4-way and IS the deliverable (DESIGN.md Â§7.1) â€” not just
"did the numbers match":
  VERIFIED             â€” both paths found a value, agree within tolerance.
  CONFLICTING_EVIDENCE  â€” both paths found a value, disagree outside tolerance.
  UNVERIFIED            â€” only one path found a value.
  INSUFFICIENT_EVIDENCE â€” neither path found anything to check.

Known limitation, stated not hidden: Path B only exists for concepts with a
clean XBRL tag chain (currently revenue, net_income). Ad-hoc dollar figures
inside risk-factor / litigation prose (DESIGN.md's "litigation exposure
amounts" example) have no XBRL counterpart and will always resolve to
UNVERIFIED or INSUFFICIENT_EVIDENCE â€” that's the correct classification, not
a gap to silently paper over.

Fixed bug (real, hit live on AAPL FY2023 gqa_011): a filing line often states
multiple dollar figures together, e.g. "total net sales were $383.3 billion
and net income was $97.0 billion during 2023." The keyword "net income"
matches this line, but the OLD version of extract_number_near_keywords()
returned the FIRST qualifying dollar figure anywhere in the line -- $383.3B
(net sales), not the one actually next to "net income". Path A was silently
extracting the wrong fact whenever a line mentioned more than one figure.
Fixed by picking the dollar-figure match with the smallest character
distance to the nearest keyword occurrence in the line, not the first match
overall -- see extract_number_near_keywords.
"""

from __future__ import annotations

import re
import dataclasses
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional
from findocgpt.ingestion.xbrl_client import (
    INTEREST_CAPITALIZED_TAG_FALLBACKS,
    INTEREST_INCOME_TAG_FALLBACKS,
    NET_INCOME_TAG_FALLBACKS,
    OPERATING_CASH_FLOW_TAG_FALLBACKS,
    REVENUE_TAG_FALLBACKS,
    XBRLDataError,
    XBRLFact,
    get_annual_value,
    get_interest_capitalized,
    get_interest_income,
    get_net_income,
    get_operating_cash_flow,
    get_revenue,
)


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    UNVERIFIED = "UNVERIFIED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# # concept_key -> XBRL fetch function. Both already apply Batch 4's
# # period-length filter + tag fallback chain internally.
# _XBRL_FETCHERS = {
#     "revenue": get_revenue,
#     "net_income": get_net_income,
#     "interest_income": get_interest_income,
#     "interest_capitalized": get_interest_capitalized,
# }

# # concept_key -> keywords used to locate the relevant sentence/line in Path A
# # text extraction. Order doesn't matter; any match qualifies a line as a
# # candidate.
# _CONCEPT_KEYWORDS = {
#     "revenue": ["total net sales", "total revenues", "total revenue", "net sales", "revenue"],
#     "net_income": ["net income", "net loss", "net earnings"],
#     "interest_income": ["interest income"],
#     "interest_capitalized": [
#         "interest capitalized",
#         "capitalized interest",
#         "interest costs capitalized",
#         "capitalization of interest",
#     ],
#     "cash_equivalents": [
#         "cash and cash equivalents",
#         "cash equivalents",
#         "cash and equivalents",
#     ],
# }

# _CONCEPT_LINE_REQUIRES = {"interest_capitalized": ["interest"]}

# # Public alias â€” query_decomposer.py needs this list to classify which
# # concept a numeric query is asking about, without importing a
# # underscore-prefixed name across the agents/verification boundary.
# NUMERIC_CONCEPT_KEYWORDS = _CONCEPT_KEYWORDS

_SCALE_WORDS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}

# Table-level unit declarations, e.g. "(net income in millions and shares
# in thousands)" or "(in millions, except per share amounts)" -- the scale
# applies to every bare number in the table/section that follows, not just
# the one word it's adjacent to. Without this, a table that states its unit
# ONCE in a header and gives bare "$99,803" per row gets parsed as literal
# dollars (99,803) instead of 99,803 million -- a 1,000,000x error that
# LOOKS like a real filing-vs-XBRL conflict but is a units bug, not a data
# disagreement. Confirmed live: AAPL FY2022 net income table, exactly this
# shape.
_TABLE_UNIT_RE = re.compile(
    r"\bin\s+(thousand|million|billion|trillion)s?\b", re.IGNORECASE
)

@dataclass(frozen=True)
class ConceptSpec:
    key: str
    description: str                 # shown in decomposer prompt
    keywords: tuple[str, ...]        # Path A text search
    xbrl_tags: tuple[str, ...] = ()  # lets citations like "NetIncomeLoss FY2023" resolve
    fetcher: Optional[Callable] = None  # Path B; None = text-only concept
    line_requires: tuple[str, ...] = ()


CONCEPTS: dict[str, ConceptSpec] = {
    c.key: c
    for c in (
        ConceptSpec(
            "revenue",
            "total revenue, net sales, total revenues",
            ("total net sales", "total revenues", "total revenue", "net sales", "revenue"),
            tuple(REVENUE_TAG_FALLBACKS),
            get_revenue,
        ),
        ConceptSpec(
            "net_income",
            "net income, net loss, net earnings",
            ("net income", "net loss", "net earnings"),
            tuple(NET_INCOME_TAG_FALLBACKS),
            get_net_income,
        ),
        ConceptSpec(
            "interest_capitalized",
            "interest capitalized into asset costs",
            ("interest capitalized", "capitalized interest",
             "interest costs capitalized", "capitalization of interest"),
            tuple(INTEREST_CAPITALIZED_TAG_FALLBACKS),
            get_interest_capitalized,
            ("interest",),
        ),
        ConceptSpec(
            "interest_income",
            "interest income earned",
            ("interest income",),
            tuple(INTEREST_INCOME_TAG_FALLBACKS),
            get_interest_income,
        ),
        ConceptSpec(
            "operating_cash_flow",
            "cash provided by operating activities",
            (
                "net cash provided by operating activities",
                "net cash provided by (used in) operating activities",
                "cash provided by operating activities",
                "cash from operations",
            ),
            tuple(OPERATING_CASH_FLOW_TAG_FALLBACKS),
            get_operating_cash_flow,
        ),
        ConceptSpec(
            "cash_equivalents",
            "cash and cash equivalents balance",
            ("cash and cash equivalents", "cash equivalents", "cash and equivalents"),
        ),
    )
}

# Derived views. Old names kept so existing code and tests keep working.
_XBRL_FETCHERS = {k: c.fetcher for k, c in CONCEPTS.items() if c.fetcher}
_CONCEPT_KEYWORDS = {k: list(c.keywords) for k, c in CONCEPTS.items()}
_CONCEPT_LINE_REQUIRES = {k: list(c.line_requires) for k, c in CONCEPTS.items() if c.line_requires}
NUMERIC_CONCEPT_KEYWORDS = _CONCEPT_KEYWORDS


def _unit_scales_something_else(window: str, m: re.Match) -> bool:
    """True if this 'in <unit>' belongs to shares / an 'except' clause,
    not to the dollar figures.
      '(In millions, except number of shares ... reflected in thousands ...)'
          -> 'in thousands' is for shares -> skip
      '(net income in millions and shares in thousands)'
          -> 'in thousands' is for shares -> skip
    Look only at text since the last '(' before the unit phrase."""
    seg = window[: m.start()].rsplit("(", 1)[-1].lower()
    return "except" in seg or "share" in seg


def _detect_table_unit_multiplier(
    text: str, match_start: int, lowered_keywords: list[str], lookback_chars: int = 6000
) -> int:
    window_start = max(0, match_start - lookback_chars)
    window = text[window_start:match_start]

    unit_matches = [
        m
        for m in _TABLE_UNIT_RE.finditer(window)
        if not _unit_scales_something_else(window, m)
    ]
    if not unit_matches:
        return 1

    keyword_positions = _find_keyword_positions(window.lower(), lowered_keywords)
    if not keyword_positions:
        return _SCALE_WORDS.get(unit_matches[-1].group(1).lower(), 1)

    best_unit = min(
        unit_matches,
        key=lambda m: min(abs(m.start() - kp) for kp in keyword_positions),
    )
    return _SCALE_WORDS.get(best_unit.group(1).lower(), 1)

# def _detect_table_unit_multiplier(
#     text: str, match_start: int, lowered_keywords: list[str], lookback_chars: int = 6000
# ) -> int:
#     """Scan backward from a matched number's position for a table-level
#     unit declaration (e.g. "in millions") within a bounded window, and pick
#     whichever declaration is nearest to the CONCEPT KEYWORD, not nearest to
#     the number itself.

#     Real failure this guards against: a single header sentence can declare
#     two different units for two different line items, e.g. "(net income in
#     millions and shares in thousands)". "Nearest to the number" picks
#     whichever unit phrase happens to sit closer to the eventual number
#     match -- which here is "in thousands" (attached to "shares"), even
#     though the number being checked is net income, whose actual unit is
#     "in millions". Confirmed live: AAPL FY2022 EPS table, produced a false
#     1000x-off CONFLICTING_EVIDENCE. Tying the match to the nearest KEYWORD
#     occurrence instead correctly follows "<concept> in <unit>" phrasing.

#     NOTE: caller must pass the FULL filing text and an offset into that
#     full text -- not a single line and an offset relative to that line.
#     A table's unit declaration is very often on a prior line to the row
#     being matched.
#     """
#     window_start = max(0, match_start - lookback_chars)
#     window = text[window_start:match_start]
#     unit_matches = list(_TABLE_UNIT_RE.finditer(window))
#     if not unit_matches:
#         return 1

#     keyword_positions = _find_keyword_positions(window.lower(), lowered_keywords)
#     if not keyword_positions:
#         # no concept keyword anywhere in the lookback window -- nothing to
#         # anchor to, fall back to nearest-to-number as a best-effort guess
#         scale = unit_matches[-1].group(1).lower()
#         return _SCALE_WORDS.get(scale, 1)

#     best_unit = min(
#         unit_matches,
#         key=lambda m: min(abs(m.start() - kp) for kp in keyword_positions),
#     )
#     return _SCALE_WORDS.get(best_unit.group(1).lower(), 1)


# Matches "$391.0 billion", "$1,234.5 million", "$45,678", "391.0 billion",
# etc. Requires a decimal-ish number; a bare "1A" or page number won't match
# because of the digit-group + optional-decimal shape combined with a $ sign
# OR an explicit scale word (both signals reduce false positives vs a bare
# number regex, which would match item numbers, dates, page numbers, ...).
_DOLLAR_RE = re.compile(
    r"""
    (?:\$\s*)?
    (?P<number>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*
    (?P<scale>thousand|million|billion|trillion)?
    """,
    re.IGNORECASE | re.VERBOSE,
)


class NumericVerifierError(Exception):
    pass


@dataclass(frozen=True)
class ExtractedNumber:
    """Path A result: a number found in filing text near a concept keyword."""

    value: float  # normalized to raw USD
    raw_text: str  # the exact matched substring, for audit/citation
    context_snippet: str  # the surrounding line, for a human to sanity-check
    source_chunk_id: Optional[str] = None


@dataclass(frozen=True)
class NumericVerificationResult:
    concept: str
    cik: str
    fiscal_year: int
    status: VerificationStatus
    path_a: Optional[ExtractedNumber]
    path_b: Optional[XBRLFact]
    delta_pct: Optional[float]  # None if either path missing
    tolerance_pct: float
    notes: str = ""


def _requires_dollar_sign_or_scale(m: re.Match) -> bool:
    """A bare '391' with no $ and no scale word is far too likely to be a
    year, page number, or Item number â€” only accept matches that carry at
    least one currency/scale signal."""
    full = m.group(0)
    return "$" in full or bool(m.group("scale"))


def _find_keyword_positions(line_lower: str, lowered_keywords: list[str]) -> list[int]:
    """All start-index occurrences of any keyword in this (lowercased) line.
    A line can legitimately mention a keyword more than once, or match more
    than one keyword variant -- collect every occurrence so distance-scoring
    below always measures against the closest one, not just the first."""
    positions: list[int] = []
    for kw in lowered_keywords:
        start = 0
        while True:
            idx = line_lower.find(kw, start)
            if idx == -1:
                break
            positions.append(idx)
            start = idx + 1
    return positions


_FOOTNOTE_RE = re.compile(r"\(\d+\)(?:\(\d+\))*")
# "Net income (loss) | ..." : label qualifier, not part of the keyword
_LABEL_QUAL_RE = re.compile(r"\s*\((?:loss|income|expense|gain)\)", re.I)


def _is_table_row_for(line_lower: str, lowered_keywords: list[str]) -> bool:
    s = _LABEL_QUAL_RE.sub("", _FOOTNOTE_RE.sub("", line_lower)).lstrip()
    return any(
        s.startswith(kw) and s[len(kw):].lstrip().startswith("|")
        for kw in lowered_keywords
    )


_YEAR_HDR_RE = re.compile(r"^\s*(?:19|20)\d{2}(?:\s*\|\s*(?:19|20)\d{2})+\s*$")
_YEAR_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _header_years_above(lines: list[str], idx: int, lookback: int = 40) -> Optional[list[int]]:
    """Nearest pure-year header ("2021 | 2022 | 2023") above a table row.
    A mixed header ("2023 | Change | 2022") returns None -> caller keeps the
    old first-number behavior."""
    for j in range(idx - 1, max(-1, idx - lookback - 1), -1):
        ln = lines[j]
        if _YEAR_HDR_RE.match(ln):
            return [int(y) for y in _YEAR_TOKEN_RE.findall(ln)]
        if "|" in ln and len(ln) < 120 and _YEAR_TOKEN_RE.search(ln):
            return None
    return None


def _cell_span_for_year(
    line: str, years: list[int], target_year: int
) -> Optional[tuple[int, int]]:
    """(start, end) of the value cell for target_year. Row must have exactly
    one '|' per year column, else None."""
    if target_year not in years:
        return None
    bars = [i for i, ch in enumerate(line) if ch == "|"]
    if len(bars) != len(years):
        return None
    k = years.index(target_year)
    start = bars[k] + 1
    end = bars[k + 1] if k + 1 < len(bars) else len(line)
    return start, end


def extract_number_near_keywords(
    text: str,
    keywords: list[str],
    window_chars: int = 200,
    line_must_contain: Optional[list[str]] = None,
    row_label_only: bool = False,
    target_year: Optional[int] = None,
) -> Optional[ExtractedNumber]:
    """Path A. Scans line-by-line (filings are line-broken by the html_parser
    into one logical line per paragraph fragment) for a line containing one
    of `keywords`, then picks the qualifying dollar figure in that line
    CLOSEST (by character distance) to the nearest keyword occurrence --
    not simply the first one in reading order. A single line frequently
    states more than one dollar figure ("net sales were $X and net income
    was $Y"); taking the first match regardless of position silently grabs
    the wrong fact whenever the matched keyword isn't attached to the first
    number in the sentence. Returns the first line's best match â€” callers
    wanting all candidates should call this repeatedly against pre-split
    lines instead.
    """
    lines = text.split("\n")
    lowered_keywords = [k.lower() for k in keywords]

    # track each line's absolute start offset in the full text, so a
    # table-unit lookback (below) can search backward across line
    # boundaries, not just within the single line currently being scanned
    line_offset = 0
    line_offsets: list[int] = []
    for _l in lines:
        line_offsets.append(line_offset)
        line_offset += len(_l) + 1  # +1 for the "\n" split() consumed

    for line_idx, line in enumerate(lines):
        line_lower = line.lower()
        if row_label_only:
            prev = lines[line_idx - 1].strip() if line_idx else ""
            if prev.endswith(":") and len(prev) < 40:
                continue  # row sits under a "<Something>:" header -> sub-entity row
            line = _FOOTNOTE_RE.sub(lambda m: " " * len(m.group(0)), line)
            line_lower = line.lower()
        if line_must_contain and not all(r in line_lower for r in line_must_contain):
            continue
        if row_label_only and not _is_table_row_for(line_lower, lowered_keywords):
            continue
        keyword_positions = _find_keyword_positions(line_lower, lowered_keywords)
        if not keyword_positions:
            continue

        candidates: list[tuple[int, re.Match]] = []
        for m in _DOLLAR_RE.finditer(line):
            if not row_label_only and not _requires_dollar_sign_or_scale(m):
                continue
            distance = min(abs(m.start() - kp) for kp in keyword_positions)
            candidates.append((distance, m))

        if not candidates:
            continue

        if row_label_only and target_year:
            yrs = _header_years_above(lines, line_idx)
            span = _cell_span_for_year(line, yrs, target_year) if yrs else None
            if span:
                candidates = [
                    (d, m) for d, m in candidates if span[0] <= m.start() < span[1]
                ]
                if not candidates:
                    continue

        candidates.sort(key=lambda pair: pair[0])
        _, best_match = candidates[0]

        number_str = best_match.group("number").replace(",", "")
        try:
            number = float(number_str)
        except ValueError:
            continue
        scale = (best_match.group("scale") or "").lower()
        multiplier = _SCALE_WORDS.get(scale, 1)
        if multiplier == 1:
            # no inline scale word on this specific number -- check for a
            # table-level unit declaration earlier in the text (possibly
            # several lines above this one) before assuming the bare
            # number really is literal dollars. Use the absolute offset
            # into the FULL text, not a line-relative one.
            absolute_match_pos = line_offsets[line_idx] + best_match.start()
            multiplier = _detect_table_unit_multiplier(
                text, absolute_match_pos, lowered_keywords
            )
        value = number * multiplier

        start = max(0, best_match.start() - window_chars // 2)
        end = min(len(line), best_match.end() + window_chars // 2)
        return ExtractedNumber(
            value=value,
            raw_text=best_match.group(0).strip(),
            context_snippet=line[start:end].strip(),
        )

    return None


def extract_number_near_keywords_from_chunks(
    chunks: list[dict],
    keywords: list[str],
    window_chars: int = 200,
    line_must_contain: Optional[list[str]] = None,
    target_year: Optional[int] = None,
) -> Optional[ExtractedNumber]:
    """Same as extract_number_near_keywords, but runs per-chunk instead of
    on one flattened string, so the winning match keeps its chunk_id.
    Tries chunks in the given order; first chunk that yields a match wins."""
    total_kws = [k.lower() for k in keywords if k.lower().startswith("total")]

    def _has_total_row(chunk: dict) -> bool:
        return any(
            _is_table_row_for(ln.lower(), total_kws)
            for ln in chunk["text"].split("\n")
        )

    # stable sort: chunks with a "Total ..." row first, rerank order kept otherwise
    chunks = sorted(chunks, key=lambda c: not _has_total_row(c))
    
    for row_only in (True, False):
        for chunk in chunks:
            result = extract_number_near_keywords(
                chunk["text"],
                keywords,
                window_chars,
                line_must_contain,
                row_label_only=row_only,
                target_year=target_year,
            )
            if result is not None:
                return dataclasses.replace(
                    result, source_chunk_id=chunk.get("chunk_id")
                )
    return None


def _fetch_xbrl_fact(concept: str, cik: str, fiscal_year: int) -> Optional[XBRLFact]:
    fetcher = _XBRL_FETCHERS.get(concept)
    if fetcher is None:
        return (
            None  # no clean tag chain for this concept â€” Path B unavailable by design
        )
    try:
        return fetcher(cik, fiscal_year)
    except XBRLDataError:
        return None  # concept exists in our taxonomy but no fact resolved for this filer/year


def _closest_xbrl_fact(
    concept: str,
    cik: str,
    fiscal_year: int,
    target: float,
    default: XBRLFact,
) -> XBRLFact:
    """Tags of one concept can measure different things (NetIncomeLoss =
    attributable to parent, ProfitLoss = incl. noncontrolling interests).
    Pick the tag whose value matches the filing-text row, for EVERY year, so a
    multi-year comparison never mixes measures. Fail-soft: any lookup error
    keeps `default`."""
    spec = CONCEPTS.get(concept)
    if spec is None or len(spec.xbrl_tags) < 2:
        return default
    best, best_gap = default, abs(default.value - target)
    for tag in spec.xbrl_tags:
        if tag == default.tag:
            continue
        try:
            f = get_annual_value(cik, tag, fiscal_year)
        except Exception:  # noqa: BLE001 - XBRLDataError, SEC/network errors
            continue
        gap = abs(f.value - target)
        if gap < best_gap:
            best, best_gap = f, gap
        if best_gap == 0:
            break
    return best


def _classify(
    path_a: Optional[ExtractedNumber],
    path_b: Optional[XBRLFact],
    relative_tolerance_pct: float,
    absolute_tolerance_floor_usd: float,
) -> tuple[VerificationStatus, Optional[float]]:
    if path_a is None and path_b is None:
        return VerificationStatus.INSUFFICIENT_EVIDENCE, None
    if path_a is None or path_b is None:
        return VerificationStatus.UNVERIFIED, None

    a, b = path_a.value, path_b.value
    if b == 0:
        # avoid divide-by-zero; fall back to absolute-only comparison
        agree = abs(a - b) <= absolute_tolerance_floor_usd
        delta_pct = None
    else:
        delta_pct = abs(a - b) / abs(b) * 100.0
        agree = (
            delta_pct <= relative_tolerance_pct
            or abs(a - b) <= absolute_tolerance_floor_usd
        )

    status = (
        VerificationStatus.VERIFIED
        if agree
        else VerificationStatus.CONFLICTING_EVIDENCE
    )
    return status, delta_pct


def verify_numeric_claim(
    concept: str,
    cik: str,
    fiscal_year: int,
    filing_text: str | None = None,
    relative_tolerance_pct: float = 1.0,
    absolute_tolerance_floor_usd: float = 100_000,
    filing_chunks: list[dict] | None = None,
) -> NumericVerificationResult:
    """Run both paths for one concept/filing and classify agreement.

    Pass either `filing_chunks` (preferred â€” a list of {"chunk_id", "text"}
    dicts, preserves which chunk the matched number came from) or
    `filing_text` (legacy â€” a single flattened string, source_chunk_id will
    be None on the result). If both are given, filing_chunks wins.
    """
    keywords = _CONCEPT_KEYWORDS.get(concept)
    if keywords is None:
        raise NumericVerifierError(
            f"Unknown concept '{concept}'. Supported: {list(_CONCEPT_KEYWORDS)}. "
            f"Add keyword + (optionally) an XBRL fetcher to extend."
        )

    line_req = _CONCEPT_LINE_REQUIRES.get(concept)
    if filing_chunks is not None:
        path_a = extract_number_near_keywords_from_chunks(
            filing_chunks, keywords, line_must_contain=line_req,
            target_year=fiscal_year,
        )
    elif filing_text is not None:
        path_a = extract_number_near_keywords(
            filing_text, keywords, line_must_contain=line_req,
            target_year=fiscal_year,
        )
    else:
        raise NumericVerifierError(
            "verify_numeric_claim requires either filing_text or filing_chunks"
        )

    path_b = _fetch_xbrl_fact(concept, cik, fiscal_year)
    # skip the extra lookups when the first tag already matches to the rounding digit
    if (
        path_a is not None
        and path_b is not None
        and abs(path_a.value - path_b.value) > 1e-4 * abs(path_b.value)
    ):
        path_b = _closest_xbrl_fact(concept, cik, fiscal_year, path_a.value, path_b)

    status, delta_pct = _classify(
        path_a, path_b, relative_tolerance_pct, absolute_tolerance_floor_usd
    )

    notes = ""
    if status == VerificationStatus.UNVERIFIED:
        notes = (
            "path_a missing"
            if path_a is None
            else "path_b missing (no XBRL fact resolved)"
        )
    elif status == VerificationStatus.INSUFFICIENT_EVIDENCE:
        notes = "neither path found a value"

    return NumericVerificationResult(
        concept=concept,
        cik=cik,
        fiscal_year=fiscal_year,
        status=status,
        path_a=path_a,
        path_b=path_b,
        delta_pct=delta_pct,
        tolerance_pct=relative_tolerance_pct,
        notes=notes,
    )
