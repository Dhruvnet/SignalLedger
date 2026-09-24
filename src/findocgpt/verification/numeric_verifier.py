"""
src/findocgpt/verification/numeric_verifier.py

Dual-path numeric verification (DESIGN.md §7.1). Two independent extraction
paths for the same fact:

  Path A — number extracted directly from filing text (regex over the parsed
           section), with unit-scale normalization ("$391.0 billion" ->
           391_000_000_000.0).
  Path B — the same concept pulled from XBRL companyconcept (structured,
           filer-reported), via ingestion/xbrl_client.py's already-validated
           tag-fallback + period-length filtering (Batch 4). Not
           reimplemented here — imported directly, one source of truth for
           "how do we get a clean annual XBRL fact."

Classification is 4-way and IS the deliverable (DESIGN.md §7.1) — not just
"did the numbers match":
  VERIFIED             — both paths found a value, agree within tolerance.
  CONFLICTING_EVIDENCE  — both paths found a value, disagree outside tolerance.
  UNVERIFIED            — only one path found a value.
  INSUFFICIENT_EVIDENCE — neither path found anything to check.

Known limitation, stated not hidden: Path B only exists for concepts with a
clean XBRL tag chain (currently revenue, net_income). Ad-hoc dollar figures
inside risk-factor / litigation prose (DESIGN.md's "litigation exposure
amounts" example) have no XBRL counterpart and will always resolve to
UNVERIFIED or INSUFFICIENT_EVIDENCE — that's the correct classification, not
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
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from findocgpt.ingestion.xbrl_client import (
    XBRLDataError,
    XBRLFact,
    get_net_income,
    get_revenue,
    get_interest_income,
    get_interest_capitalized
)


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    UNVERIFIED = "UNVERIFIED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


# concept_key -> XBRL fetch function. Both already apply Batch 4's
# period-length filter + tag fallback chain internally.
_XBRL_FETCHERS = {
    "revenue": get_revenue,
    "net_income": get_net_income,
    "interest_income": get_interest_income,
    "interest_capitalized": get_interest_capitalized,
}

# concept_key -> keywords used to locate the relevant sentence/line in Path A
# text extraction. Order doesn't matter; any match qualifies a line as a
# candidate.
_CONCEPT_KEYWORDS = {
    "revenue": ["revenue", "net sales", "total revenues", "total revenue"],
    "net_income": ["net income", "net loss", "net earnings"],
    "interest_income": ["interest income"],
     "interest_capitalized": [
        "interest capitalized",
        "capitalized interest",
        "capitalized $",
        "interest costs capitalized",
        "capitalization of interest",
    ],
}

_CONCEPT_LINE_REQUIRES = {"interest_capitalized": ["interest"]}

# Public alias — query_decomposer.py needs this list to classify which
# concept a numeric query is asking about, without importing a
# underscore-prefixed name across the agents/verification boundary.
NUMERIC_CONCEPT_KEYWORDS = _CONCEPT_KEYWORDS

_SCALE_WORDS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}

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
    year, page number, or Item number — only accept matches that carry at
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


def extract_number_near_keywords(
    text: str, keywords: list[str], window_chars: int = 200
) -> Optional[ExtractedNumber]:
    """Path A. Scans line-by-line (filings are line-broken by the html_parser
    into one logical line per paragraph fragment) for a line containing one
    of `keywords`, then picks the qualifying dollar figure in that line
    CLOSEST (by character distance) to the nearest keyword occurrence --
    not simply the first one in reading order. A single line frequently
    states more than one dollar figure ("net sales were $X and net income
    was $Y"); taking the first match regardless of position silently grabs
    the wrong fact whenever the matched keyword isn't attached to the first
    number in the sentence. Returns the first line's best match — callers
    wanting all candidates should call this repeatedly against pre-split
    lines instead.
    """
    lines = text.split("\n")
    lowered_keywords = [k.lower() for k in keywords]

    for line in lines:
        line_lower = line.lower()
        keyword_positions = _find_keyword_positions(line_lower, lowered_keywords)
        if not keyword_positions:
            continue

        candidates: list[tuple[int, re.Match]] = []
        for m in _DOLLAR_RE.finditer(line):
            if not _requires_dollar_sign_or_scale(m):
                continue
            distance = min(abs(m.start() - kp) for kp in keyword_positions)
            candidates.append((distance, m))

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
        value = number * multiplier

        start = max(0, best_match.start() - window_chars // 2)
        end = min(len(line), best_match.end() + window_chars // 2)
        return ExtractedNumber(
            value=value,
            raw_text=best_match.group(0).strip(),
            context_snippet=line[start:end].strip(),
        )

    return None


def _fetch_xbrl_fact(concept: str, cik: str, fiscal_year: int) -> Optional[XBRLFact]:
    fetcher = _XBRL_FETCHERS.get(concept)
    if fetcher is None:
        return (
            None  # no clean tag chain for this concept — Path B unavailable by design
        )
    try:
        return fetcher(cik, fiscal_year)
    except XBRLDataError:
        return None  # concept exists in our taxonomy but no fact resolved for this filer/year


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
    filing_text: str,
    relative_tolerance_pct: float = 1.0,
    absolute_tolerance_floor_usd: float = 100_000,
) -> NumericVerificationResult:
    """Run both paths for one concept/filing and classify agreement.

    `filing_text` should be the parsed section text most likely to contain
    the figure (e.g. Item 7 MD&A for revenue/net_income) — this function does
    not itself decide which section to search; that's the caller's job
    (typically the drift agent or numeric-verifier tool, which already knows
    which chunk/section is relevant from the Evidence Pack).
    """
    keywords = _CONCEPT_KEYWORDS.get(concept)
    if keywords is None:
        raise NumericVerifierError(
            f"Unknown concept '{concept}'. Supported: {list(_CONCEPT_KEYWORDS)}. "
            f"Add keyword + (optionally) an XBRL fetcher to extend."
        )

    path_a = extract_number_near_keywords(filing_text, keywords)
    path_b = _fetch_xbrl_fact(concept, cik, fiscal_year)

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
