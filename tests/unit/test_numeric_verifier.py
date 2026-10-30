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
    monkeypatch.setattr(
        nv, "_XBRL_FETCHERS", {"revenue": lambda cik, fy: _fake_fact(391_035_000_000)}
    )

    filing_text = (
        "Item 7. Management's Discussion and Analysis\n"
        "Total revenue for fiscal 2023 was $391.0 billion, an increase of 2%.\n"
    )
    filing_chunks = [{"chunk_id": "test-chunk-0001", "text": filing_text}]

    result = nv.verify_numeric_claim(
        concept="revenue",
        cik="0000320193",
        fiscal_year=2023,
        filing_chunks=filing_chunks,
    )

    assert result.status == nv.VerificationStatus.VERIFIED
    assert result.path_a is not None and result.path_b is not None
    assert result.delta_pct is not None and result.delta_pct < 1.0
    assert result.path_a.source_chunk_id == "test-chunk-0001"


# --- Claim 2: DELIBERATELY WRONG claim injected -> must be caught ------- #


def test_conflicting_evidence_catches_deliberately_wrong_claim(monkeypatch):
    """The filing text below asserts a revenue figure that is materially
    wrong versus the (fake) XBRL fact — this is the deliberately-injected
    bad claim the Batch 8 DoD requires the verifier to catch."""
    monkeypatch.setattr(
        nv, "_XBRL_FETCHERS", {"revenue": lambda cik, fy: _fake_fact(391_035_000_000)}
    )

    filing_text = (
        "Item 7. Management's Discussion and Analysis\n"
        "Total revenue for fiscal 2023 was $250.0 billion, an increase of 2%.\n"
    )
    filing_chunks = [{"chunk_id": "test-chunk-0002", "text": filing_text}]

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_chunks=filing_chunks
    )

    assert result.status == nv.VerificationStatus.CONFLICTING_EVIDENCE
    assert result.delta_pct is not None and result.delta_pct > 1.0
    assert result.path_a.source_chunk_id == "test-chunk-0002"


# --- Supporting edge-case coverage (not part of the 2 hand-picked claims) #


def test_unverified_when_xbrl_path_missing(monkeypatch):
    def _raise(cik, fy):
        raise XBRLDataError("no fact")

    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": _raise})
    filing_text = "Total revenue for fiscal 2023 was $391.0 billion.\n"
    filing_chunks = [{"chunk_id": "test-chunk-0003", "text": filing_text}]

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_chunks=filing_chunks
    )
    assert result.status == nv.VerificationStatus.UNVERIFIED
    assert result.path_a is not None
    assert result.path_b is None
    assert result.path_a.source_chunk_id == "test-chunk-0003"


def test_insufficient_evidence_when_neither_path_found(monkeypatch):
    def _raise(cik, fy):
        raise XBRLDataError("no fact")

    monkeypatch.setattr(nv, "_XBRL_FETCHERS", {"revenue": _raise})
    filing_text = "Our products are sold in over 100 countries.\n"
    filing_chunks = [{"chunk_id": "test-chunk-0004", "text": filing_text}]

    result = nv.verify_numeric_claim(
        concept="revenue", cik="0000320193", fiscal_year=2023, filing_chunks=filing_chunks
    )
    assert result.status == nv.VerificationStatus.INSUFFICIENT_EVIDENCE
    assert result.path_a is None
    assert result.path_b is None


def test_unknown_concept_raises():
    with pytest.raises(nv.NumericVerifierError):
        nv.verify_numeric_claim(
            concept="not_a_real_concept",
            cik="0000320193",
            fiscal_year=2023,
            filing_text="x",
        )


def test_verified_when_table_declares_unit_in_header_not_inline(monkeypatch):
    """Regression: AAPL FY2022 net income table declares 'in millions' once
    in the header, then gives bare numbers per row. Previously parsed
    $99,803 as literal dollars (99803.0) instead of 99,803 million,
    producing a false CONFLICTING_EVIDENCE against the real XBRL value."""
    monkeypatch.setattr(
        nv, "_XBRL_FETCHERS", {"net_income": lambda cik, fy: _fake_fact(99_803_000_000)}
    )

    filing_text = (
        "Earnings Per Share\n"
        "The following table shows the computation of basic and diluted "
        "earnings per share for 2022, 2021 and 2020 (net income in millions "
        "and shares in thousands):\n"
        "2022 | 2021 | 2020\n"
        "Numerator:\n"
        "Net income | $99,803 | $94,680 | $57,411\n"
    )
    filing_chunks = [{"chunk_id": "test-chunk-table-unit", "text": filing_text}]

    result = nv.verify_numeric_claim(
        concept="net_income", cik="0000320193", fiscal_year=2022, filing_chunks=filing_chunks
    )

    assert result.status == nv.VerificationStatus.VERIFIED
    assert result.path_a is not None
    assert result.path_a.value == 99_803_000_000.0
    


from findocgpt.verification.numeric_verifier import (
    _CONCEPT_KEYWORDS,
    extract_number_near_keywords_from_chunks,
)


def test_table_unit_header_far_above_row():
    padding = "Cost of revenue:\nProduct | 17,804 | 19,064 | 18,219\n" * 20
    text = (
        "INCOME STATEMENTS\n(In millions, except per share amounts)\n"
        + padding
        + "Net income | $72,361 | $72,738 | $61,271\n"
    )
    res = extract_number_near_keywords_from_chunks(
        [{"chunk_id": "a", "text": text}], _CONCEPT_KEYWORDS["net_income"]
    )
    assert res.value == 72_361_000_000.0


def test_table_row_beats_prose_tax_benefit_mention():
    prose = {
        "chunk_id": "a",
        "text": "We recorded a $3.3 billion net income tax benefit in the first quarter.",
    }
    table = {
        "chunk_id": "b",
        "text": "(In millions)\nNet income | $72,738 | $61,271 | 19%\n"
        "Net income tax benefit related to transfer | (3,291) | 0 | *",
    }
    res = extract_number_near_keywords_from_chunks(
        [prose, table], _CONCEPT_KEYWORDS["net_income"]
    )
    assert res.value == 72_738_000_000.0
    assert res.source_chunk_id == "b"
    
    
from datetime import date
from findocgpt.ingestion.xbrl_client import XBRLFact
from findocgpt.verification import numeric_verifier as nv


def _f(tag, val):
    return XBRLFact(tag, "us-gaap", val, "USD", date(2022, 1, 1), date(2022, 12, 31),
                    2022, "FY", "10-K", "acc", date(2023, 1, 31))


def test_closest_tag_wins(monkeypatch):
    monkeypatch.setattr(nv, "_fetch_xbrl_fact", lambda c, k, y: _f("NetIncomeLoss", 12556e6))
    monkeypatch.setattr(nv, "get_annual_value", lambda cik, tag, fy: _f(tag, 12587e6))
    chunks = [{"chunk_id": "c1", "text": "(in millions)\nNet income | $12,587 | $5,644 | $862"}]
    r = nv.verify_numeric_claim("net_income", "0001318605", 2022, filing_chunks=chunks)
    assert r.path_b.tag == "ProfitLoss" and r.status.value == "VERIFIED"


def test_net_income_loss_label_row():
    text = "(in millions)\nNet income (loss) | 5,644 | 862 | ( 775)"
    r = nv.extract_number_near_keywords(text, ["net income"], row_label_only=True)
    assert r is not None and r.value == 5644e6
    

def test_path_a_picks_target_year_column_oldest_first_table():
    from findocgpt.verification.numeric_verifier import extract_number_near_keywords

    text = (
        "(in millions, except per share data)\n"
        "Year Ended December 31,\n"
        "2021 | 2022 | 2023\n"
        "Total net sales | 469,822 | 513,983 | 574,785\n"
    )
    kws = ["total net sales"]
    assert extract_number_near_keywords(text, kws, row_label_only=True, target_year=2023).value == 574_785_000_000
    assert extract_number_near_keywords(text, kws, row_label_only=True, target_year=2022).value == 513_983_000_000
    # no target_year: old behavior (first number)
    assert extract_number_near_keywords(text, kws, row_label_only=True).value == 469_822_000_000