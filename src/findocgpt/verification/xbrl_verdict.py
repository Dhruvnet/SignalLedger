"""Map an xbrl-cited (or numeric_verified-routed) claim to the numeric
verifier's real status, AND check the claim's own number matches the fact."""

from __future__ import annotations

import re
from typing import Optional
from itertools import combinations
from findocgpt.verification.numeric_verifier import (
    CONCEPTS,
    _CONCEPT_KEYWORDS,
    _DOLLAR_RE,
    _SCALE_WORDS,
    extract_number_near_keywords,
)

# Accepts all of:
#   "net_income FY2022"                 (concept key)
#   "NetIncomeLoss FY2022"              (bare XBRL tag)
#   "us-gaap:NetIncomeLoss FY2022"      (namespaced XBRL tag)
_XBRL_REF_RE = re.compile(
    r"^(?:[A-Za-z][\w-]*:)?(?P<name>[A-Za-z_]+)\s+FY(?P<fy>\d{4})$"
)

# lowercase XBRL tag / concept key -> concept key used in numeric_verifications.
# and add any tag your fetchers use that is missing here.
# _NAME_TO_CONCEPT = {
#     "net_income": "net_income",
#     "netincomeloss": "net_income",
#     "profitloss": "net_income",
#     "revenue": "revenue",
#     "revenues": "revenue",
#     "revenuefromcontractwithcustomerexcludingassessedtax": "revenue",
#     "salesrevenuenet": "revenue",
#     "interest_income": "interest_income",
#     "interestincome": "interest_income",
#     "investmentincomeinterest": "interest_income",
#     "interest_capitalized": "interest_capitalized",
#     "interestcostscapitalized": "interest_capitalized",
# }
_NAME_TO_CONCEPT = {
    name.lower(): key
    for key, spec in CONCEPTS.items()
    for name in (key, *spec.xbrl_tags)
}

_STATUS_TO_VERDICT = {
    "VERIFIED": ("numeric_verified", True),
    "CONFLICTING_EVIDENCE": ("numeric_conflicting", False),
    "UNVERIFIED": ("single_source_xbrl", False),
    "INSUFFICIENT_EVIDENCE": ("insufficient_evidence", False),
}


def _normalize(text: str) -> str:
    return text.replace("\u202f", " ").replace("\u00a0", " ")

_BARE_YEAR_RE = re.compile(r"^\s*(?:19|20)\d{2}\s*$")


def annotate_year_blocks(text: str) -> str:
    """Stamp each table row with the year block it sits under.

    Apple's investment table is two tables back to back (2022, then 2021)
    with identical row labels. The year appears once, as a bare line above
    each table. After chunking, a row like 'Commercial paper | 718 | ...'
    no longer says which year it is, so the LLM grabbed the 2021 row.
    This rewrites rows as '[2022] Commercial paper | 718 | ...'.

    A line holding only a year opens a block. Lines containing '|' inside
    the block get the prefix. A long prose line (footnote or paragraph)
    closes the block."""
    out: list[str] = []
    year: Optional[str] = None
    for ln in text.split("\n"):
        if _BARE_YEAR_RE.match(ln):
            year = ln.strip()
            out.append(ln)
        elif year and "|" in ln:
            out.append(f"[{year}] {ln}")
        elif year and "|" not in ln and len(ln) > 80:
            year = None
            out.append(ln)
        else:
            out.append(ln)
    return "\n".join(out)

def _resolve_xbrl_ref(ref: str) -> Optional[tuple[str, int]]:
    """'us-gaap:NetIncomeLoss FY2022' -> ('net_income', 2022). None if the
    ref shape is wrong or the tag/concept name is not in _NAME_TO_CONCEPT."""
    m = _XBRL_REF_RE.match(_normalize(ref).strip())
    if not m:
        return None
    name = re.sub(r"_?change$", "", m.group("name").lower())  # LLM wrote "revenue_change"
    concept = _NAME_TO_CONCEPT.get(name)
    if concept is None:
        return None
    return concept, int(m.group("fy"))


def _claim_values(claim_text: str) -> list[float]:
    values = []
    for m in _DOLLAR_RE.finditer(_normalize(claim_text)):
        if "$" not in m.group(0) and not m.group("scale"):
            continue
        num = float(m.group("number").replace(",", ""))
        values.append(num * _SCALE_WORDS.get((m.group("scale") or "").lower(), 1))
    return values


def _find_record(
    cited_chunk_id: str,
    numeric_verifications: Optional[list[dict]],
    claim_text: str = "",
) -> tuple[Optional[dict], Optional[str]]:
    """Returns (record, error_label). Two citation shapes:
    - 'xbrl:<concept-or-tag> FY<year>' -> lookup by concept+year
    - 'numeric_verified:<chunk>'       -> lookup by source_chunk_id (synthesis
      override dropped concept/year from the string, record still has them)
    """
    records = numeric_verifications or []

    if cited_chunk_id.startswith("numeric_verified:"):
        chunk_id = cited_chunk_id.removeprefix("numeric_verified:").strip()
        matches = [
            v
            for v in records
            if chunk_id in (v.get("proof_chunk_id"), v.get("source_chunk_id"))
            and v.get("status") == "VERIFIED"
        ]
        low = _normalize(claim_text).lower()
        by_text = [
            v
            for v in matches
            if any(k in low for k in _CONCEPT_KEYWORDS.get(v["concept"], []))
        ]
        record = (by_text or matches or [None])[0]
        return (record, None) if record else (None, "xbrl_no_verification_record")

    ref = cited_chunk_id.removeprefix("xbrl:").strip()
    resolved = _resolve_xbrl_ref(ref)
    if resolved is None:
        return None, "xbrl_ref_unparseable"
    concept, fy = resolved
    record = next(
        (
            v
            for v in records
            if v.get("concept") == concept and v.get("fiscal_year") == fy
        ),
        None,
    )
    return (record, None) if record else (None, "xbrl_no_verification_record")


def xbrl_claim_verdict(
    cited_chunk_id: str,
    claim_text: str,
    numeric_verifications: Optional[list[dict]],
    tolerance_pct: float = 1.0,
) -> tuple[str, bool]:
    record, err = _find_record(cited_chunk_id, numeric_verifications, claim_text)
    if record is None:
        return err or "xbrl_no_verification_record", False

    label, passed = _STATUS_TO_VERDICT.get(record["status"], ("unknown_status", False))
    if not passed:
        return label, False

    fact = record.get("path_b_value")
    if fact is None:
        return label, passed  # no XBRL value to compare against

    # Claim's own number must match the fact it cites (LLM can misquote).
    # Prefer number nearest the concept keyword (same fix as Path A).
    keywords = _CONCEPT_KEYWORDS.get(record["concept"], [])
    extracted = extract_number_near_keywords(_normalize(claim_text), keywords)
    if extracted is not None:
        claim_value = extracted.value
    else:
        values = _claim_values(claim_text)
        if len(values) == 0:
            # No number in the claim at all — it's a reference/attribution
            # sentence ("this figure is also reported as..."), not a number
            # claim. Skip the number check; status verdict already passed above.
            return label, passed
        if len(values) > 1:
            # Multiple figures with no keyword anchor = truly ambiguous.
            return "claim_number_ambiguous", False
        claim_value = values[0]

    # Claim may quote this fact, a same-concept VERIFIED peer year, or the
    # difference between two of them (a derived "changed by $X" claim).
    peers = [
        r["path_b_value"]
        for r in (numeric_verifications or [])
        if r.get("concept") == record["concept"]
        and r.get("status") == "VERIFIED"
        and r.get("path_b_value") is not None
    ]
    base = {fact, *peers}
    allowed = base | {abs(a - b) for a, b in combinations(base, 2)}

    def _close(x: float, ref: float) -> bool:
        if ref == 0:
            return abs(x) <= 100_000  # same absolute floor as numeric_verifier
        return abs(x - ref) / abs(ref) * 100 <= tolerance_pct

    if not any(_close(claim_value, ref) for ref in allowed):
        return "claim_number_mismatch", False
    return label, True


def derived_change_lines(numeric_verifications: Optional[list[dict]]) -> list[str]:
    """Deterministic year-over-year change lines, computed only from VERIFIED
    XBRL values. Used (a) in the synthesis prompt so the LLM never does its
    own arithmetic and (b) as extra premise text in answer_verifier so the
    number gate can ground a derived figure."""
    by_concept: dict[str, dict[int, float]] = {}
    for v in numeric_verifications or []:
        if v.get("status") in ("VERIFIED", "UNVERIFIED") and v.get("path_b_value") is not None:
            by_concept.setdefault(v["concept"], {})[v["fiscal_year"]] = v["path_b_value"]

    lines: list[str] = []
    for concept, by_year in by_concept.items():
        years = sorted(by_year)
        for y0, y1 in zip(years, years[1:]):
            a, b = by_year[y0], by_year[y1]
            diff = b - a
            direction = (
                "increase" if diff > 0 else "decrease" if diff < 0 else "no change"
            )
            line = (
                f"{concept} change FY{y0} to FY{y1}: {direction} of "
                f"${abs(diff) / 1e6:,.0f} million "
                f"(from ${a / 1e6:,.0f} million to ${b / 1e6:,.0f} million)"
            )
            if a:
                line += f", {diff / a * 100:+.2f}%"
            lines.append(line)
    return lines

# """Map an xbrl-cited (or numeric_verified-routed) claim to the numeric
# verifier's real status, AND check the claim's own number matches the fact."""

# from __future__ import annotations

# import re
# from typing import Optional
# from itertools import combinations
# from findocgpt.verification.numeric_verifier import (
#     _CONCEPT_KEYWORDS,
#     _DOLLAR_RE,
#     _SCALE_WORDS,
#     extract_number_near_keywords,
# )

# _XBRL_REF_RE = re.compile(r"^(?P<concept>[a-z_]+)\s+FY(?P<fy>\d{4})$")

# _STATUS_TO_VERDICT = {
#     "VERIFIED": ("numeric_verified", True),
#     "CONFLICTING_EVIDENCE": ("numeric_conflicting", False),
#     "UNVERIFIED": ("single_source_xbrl", False),
#     "INSUFFICIENT_EVIDENCE": ("insufficient_evidence", False),
# }


# def _normalize(text: str) -> str:
#     return text.replace("\u202f", " ").replace("\u00a0", " ")


# def _claim_values(claim_text: str) -> list[float]:
#     values = []
#     for m in _DOLLAR_RE.finditer(_normalize(claim_text)):
#         if "$" not in m.group(0) and not m.group("scale"):
#             continue
#         num = float(m.group("number").replace(",", ""))
#         values.append(num * _SCALE_WORDS.get((m.group("scale") or "").lower(), 1))
#     return values


# def _find_record(
#     cited_chunk_id: str, numeric_verifications: Optional[list[dict]]
# ) -> tuple[Optional[dict], Optional[str]]:
#     """Returns (record, error_label). Two citation shapes:
#     - 'xbrl:<concept> FY<year>'  -> lookup by concept+year
#     - 'numeric_verified:<chunk>' -> lookup by source_chunk_id (synthesis
#       override dropped concept/year from the string, record still has them)
#     """
#     records = numeric_verifications or []

#     if cited_chunk_id.startswith("numeric_verified:"):
#         chunk_id = cited_chunk_id.removeprefix("numeric_verified:").strip()
#         record = next(
#             (
#                 v
#                 for v in records
#                 if v.get("source_chunk_id") == chunk_id
#                 and v.get("status") == "VERIFIED"
#             ),
#             None,
#         )
#         return (record, None) if record else (None, "xbrl_no_verification_record")

#     ref = cited_chunk_id.removeprefix("xbrl:").strip()
#     m = _XBRL_REF_RE.match(ref)
#     if not m:
#         return None, "xbrl_ref_unparseable"
#     record = next(
#         (
#             v
#             for v in records
#             if v["concept"] == m["concept"] and v["fiscal_year"] == int(m["fy"])
#         ),
#         None,
#     )
#     return (record, None) if record else (None, "xbrl_no_verification_record")


# def xbrl_claim_verdict(
#     cited_chunk_id: str,
#     claim_text: str,
#     numeric_verifications: Optional[list[dict]],
#     tolerance_pct: float = 1.0,
# ) -> tuple[str, bool]:
#     record, err = _find_record(cited_chunk_id, numeric_verifications)
#     if record is None:
#         return err or "xbrl_no_verification_record", False

#     label, passed = _STATUS_TO_VERDICT.get(record["status"], ("unknown_status", False))
#     if not passed:
#         return label, False

#     fact = record.get("path_b_value")
#     if fact is None:
#         return label, passed  # no XBRL value to compare against

#     # Claim's own number must match the fact it cites (LLM can misquote).
#     # Prefer number nearest the concept keyword (same fix as Path A).
#     keywords = _CONCEPT_KEYWORDS.get(record["concept"], [])
#     extracted = extract_number_near_keywords(_normalize(claim_text), keywords)
#     if extracted is not None:
#         claim_value = extracted.value
#     else:
#         values = _claim_values(claim_text)
#         if len(values) == 0:
#             # No number in the claim at all — it's a reference/attribution
#             # sentence ("this figure is also reported as..."), not a number
#             # claim. Skip the number check; status verdict already passed above.
#             return label, passed
#         if len(values) > 1:
#             # Multiple figures with no keyword anchor = truly ambiguous.
#             return "claim_number_ambiguous", False
#         claim_value = values[0]

#     # Claim may quote this fact, a same-concept VERIFIED peer year, or the
#     # difference between two of them (a derived "changed by $X" claim).
#     peers = [
#         r["path_b_value"]
#         for r in (numeric_verifications or [])
#         if r.get("concept") == record["concept"]
#         and r.get("status") == "VERIFIED"
#         and r.get("path_b_value") is not None
#     ]
#     base = {fact, *peers}
#     allowed = base | {abs(a - b) for a, b in combinations(base, 2)}

#     def _close(x: float, ref: float) -> bool:
#         if ref == 0:
#             return abs(x) <= 100_000  # same absolute floor as numeric_verifier
#         return abs(x - ref) / abs(ref) * 100 <= tolerance_pct

#     if not any(_close(claim_value, ref) for ref in allowed):
#         return "claim_number_mismatch", False
#     return label, True


# def derived_change_lines(numeric_verifications: Optional[list[dict]]) -> list[str]:
#     """Deterministic year-over-year change lines, computed only from VERIFIED
#     XBRL values. Used (a) in the synthesis prompt so the LLM never does its
#     own arithmetic and (b) as extra premise text in answer_verifier so the
#     number gate can ground a derived figure."""
#     by_concept: dict[str, dict[int, float]] = {}
#     for v in numeric_verifications or []:
#         if v.get("status") == "VERIFIED" and v.get("path_b_value") is not None:
#             by_concept.setdefault(v["concept"], {})[v["fiscal_year"]] = v["path_b_value"]

#     lines: list[str] = []
#     for concept, by_year in by_concept.items():
#         years = sorted(by_year)
#         for y0, y1 in zip(years, years[1:]):
#             a, b = by_year[y0], by_year[y1]
#             diff = b - a
#             direction = (
#                 "increase" if diff > 0 else "decrease" if diff < 0 else "no change"
#             )
#             line = (
#                 f"{concept} change FY{y0} to FY{y1}: {direction} of "
#                 f"${abs(diff) / 1e6:,.0f} million "
#                 f"(from ${a / 1e6:,.0f} million to ${b / 1e6:,.0f} million)"
#             )
#             if a:
#                 line += f", {diff / a * 100:+.2f}%"
#             lines.append(line)
#     return lines