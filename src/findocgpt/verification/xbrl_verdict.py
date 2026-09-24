"""Map an xbrl-cited claim to the numeric verifier's real status."""
from __future__ import annotations

import re
from typing import Optional

from findocgpt.verification.numeric_verifier import _DOLLAR_RE, _SCALE_WORDS

_XBRL_REF_RE = re.compile(r"^(?P<concept>[a-z_]+)\s+FY(?P<fy>\d{4})$")

_STATUS_TO_VERDICT = {
    "VERIFIED": ("numeric_verified", True),
    "CONFLICTING_EVIDENCE": ("numeric_conflicting", False),
    "UNVERIFIED": ("single_source_xbrl", False),
    "INSUFFICIENT_EVIDENCE": ("insufficient_evidence", False),
}


def _claim_values(claim_text: str) -> list[float]:
    text = claim_text.replace("\u202f", " ").replace("\u00a0", " ")
    values = []
    for m in _DOLLAR_RE.finditer(text):
        if "$" not in m.group(0) and not m.group("scale"):
            continue
        num = float(m.group("number").replace(",", ""))
        values.append(num * _SCALE_WORDS.get((m.group("scale") or "").lower(), 1))
    return values


def xbrl_claim_verdict(
    cited_chunk_id: str,
    claim_text: str,
    numeric_verifications: Optional[list[dict]],
    tolerance_pct: float = 1.0,
) -> tuple[str, bool]:
    ref = cited_chunk_id.removeprefix("xbrl:").strip()
    m = _XBRL_REF_RE.match(ref)
    if not m:
        return "xbrl_ref_unparseable", False

    record = next(
        (
            v
            for v in (numeric_verifications or [])
            if v["concept"] == m["concept"] and v["fiscal_year"] == int(m["fy"])
        ),
        None,
    )
    if record is None:
        return "xbrl_no_verification_record", False

    label, passed = _STATUS_TO_VERDICT.get(record["status"], ("unknown_status", False))

    # claim's own number must match the fact it cites (LLM could misquote)
    fact = record.get("path_b_value")
    if passed and fact:
        if not any(abs(v - fact) / abs(fact) * 100 <= tolerance_pct for v in _claim_values(claim_text)):
            return "claim_number_mismatch", False
    return label, passed