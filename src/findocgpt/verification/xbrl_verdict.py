"""Map an xbrl-cited (or numeric_verified-routed) claim to the numeric
verifier's real status, AND check the claim's own number matches the fact."""

from __future__ import annotations

import re
from typing import Optional

from findocgpt.verification.numeric_verifier import (
    _CONCEPT_KEYWORDS,
    _DOLLAR_RE,
    _SCALE_WORDS,
    extract_number_near_keywords,
)

_XBRL_REF_RE = re.compile(r"^(?P<concept>[a-z_]+)\s+FY(?P<fy>\d{4})$")

_STATUS_TO_VERDICT = {
    "VERIFIED": ("numeric_verified", True),
    "CONFLICTING_EVIDENCE": ("numeric_conflicting", False),
    "UNVERIFIED": ("single_source_xbrl", False),
    "INSUFFICIENT_EVIDENCE": ("insufficient_evidence", False),
}


def _normalize(text: str) -> str:
    return text.replace("\u202f", " ").replace("\u00a0", " ")


def _claim_values(claim_text: str) -> list[float]:
    values = []
    for m in _DOLLAR_RE.finditer(_normalize(claim_text)):
        if "$" not in m.group(0) and not m.group("scale"):
            continue
        num = float(m.group("number").replace(",", ""))
        values.append(num * _SCALE_WORDS.get((m.group("scale") or "").lower(), 1))
    return values


def _find_record(
    cited_chunk_id: str, numeric_verifications: Optional[list[dict]]
) -> tuple[Optional[dict], Optional[str]]:
    """Returns (record, error_label). Two citation shapes:
    - 'xbrl:<concept> FY<year>'  -> lookup by concept+year
    - 'numeric_verified:<chunk>' -> lookup by source_chunk_id (synthesis
      override dropped concept/year from the string, record still has them)
    """
    records = numeric_verifications or []

    if cited_chunk_id.startswith("numeric_verified:"):
        chunk_id = cited_chunk_id.removeprefix("numeric_verified:").strip()
        record = next(
            (
                v
                for v in records
                if v.get("source_chunk_id") == chunk_id
                and v.get("status") == "VERIFIED"
            ),
            None,
        )
        return (record, None) if record else (None, "xbrl_no_verification_record")

    ref = cited_chunk_id.removeprefix("xbrl:").strip()
    m = _XBRL_REF_RE.match(ref)
    if not m:
        return None, "xbrl_ref_unparseable"
    record = next(
        (
            v
            for v in records
            if v["concept"] == m["concept"] and v["fiscal_year"] == int(m["fy"])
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
    record, err = _find_record(cited_chunk_id, numeric_verifications)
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

    if fact == 0:
        ok = abs(claim_value) <= 100_000  # same absolute floor as numeric_verifier
    else:
        ok = abs(claim_value - fact) / abs(fact) * 100 <= tolerance_pct
    if not ok:
        return "claim_number_mismatch", False
    return label, True
