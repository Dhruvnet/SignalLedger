"""
Batch 8 DoD: run numeric_verifier + citation_checker against 5 hand-picked
claims (2 numeric, 3 prose), confirm both correctly flag one deliberately-
wrong claim injected among them. This file covers the 2 numeric claims;
test_citation_checker.py covers the 3 prose claims.

XBRL fetch is monkeypatched — no live SEC/data.sec.gov access in this
restricted dev environment (same caveat as Batches 4-7). This proves the
dual-path comparison + 4-way classification logic; it does NOT validate
against a real filer's real numbers (that's the deferred live-data
validation noted in PROGRESS.md).
"""

from datetime import date

import pytest

from findocgpt.ingestion.xbrl_client import XBRLDataError, XBRLFact
from findocgpt.verification import numeric_verifier as nv


def _fake_fact(value: float) -> XBRLFact:
    return XBRLFact(
        tag="RevenueFromContractWithCustomerExcludingAssessedTax",
        taxonomy="us-gaap",
        value=value,
        unit="USD",
        start=date(2023, 1, 1),
        end=date(2023, 12, 31),
        fiscal_year=2023,
        fiscal_period="FY",
        form="10-K",
        accession_number="0001234567-24-000001",
        filed=date(2024, 2, 1),
    )


# --- Claim 1: correct claim, both paths agree -> VERIFIED --------------- #

def test_verified_when_paths_agree(monkeypatch):
    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": lambda cik, fy: _fake_fact(391_035_000_000)})

    filing_text = (
        "Item 7. Management's Discussion and Analysis\n"
        "Total revenue for fiscal 2023 was $391.0 billion, an increase of 2%.\n"
    )

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_text=filing_text
    )

    assert result.status == nv.VerificationStatus.VERIFIED
    assert result.path_a is not None and result.path_b is not None
    assert result.delta_pct is not None and result.delta_pct < 1.0


# --- Claim 2: DELIBERATELY WRONG claim injected -> must be caught ------- #

def test_conflicting_evidence_catches_deliberately_wrong_claim(monkeypatch):
    """The filing text below asserts a revenue figure that is materially
    wrong versus the (fake) XBRL fact — this is the deliberately-injected
    bad claim the Batch 8 DoD requires the verifier to catch."""
    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": lambda cik, fy: _fake_fact(391_035_000_000)})

    filing_text = (
        "Item 7. Management's Discussion and Analysis\n"
        "Total revenue for fiscal 2023 was $250.0 billion, an increase of 2%.\n"
    )

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_text=filing_text
    )

    assert result.status == nv.VerificationStatus.CONFLICTING_EVIDENCE
    assert result.delta_pct is not None and result.delta_pct > 1.0


# --- Supporting edge-case coverage (not part of the 2 hand-picked claims) #

def test_unverified_when_xbrl_path_missing(monkeypatch):
    def _raise(cik, fy):
        raise XBRLDataError("no fact")

    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": _raise})
    filing_text = "Total revenue for fiscal 2023 was $391.0 billion.\n"

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_text=filing_text
    )
    assert result.status == nv.VerificationStatus.UNVERIFIED
    assert result.path_a is not None
    assert result.path_b is None


def test_insufficient_evidence_when_neither_path_found(monkeypatch):
    def _raise(cik, fy):
        raise XBRLDataError("no fact")

    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": _raise})
    filing_text = "Our products are sold in over 100 countries.\n"

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_text=filing_text
    )
    assert result.status == nv.VerificationStatus.INSUFFICIENT_EVIDENCE
    assert result.path_a is None
    assert result.path_b is None


def test_unknown_concept_raises():
    with pytest.raises(nv.NumericVerifierError):
        nv.verify_numeric_claim(
            concept="not_a_real_concept", cik="0000320193", fiscal_year=2023, filing_text="x"
        )
