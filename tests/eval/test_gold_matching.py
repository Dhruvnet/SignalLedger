"""tests/eval/test_gold_matching.py -- cases taken from the real e2e_results rows."""
import pytest
from findocgpt.eval.gold_matching import (
    parse_chunk_id, parent_key, gold_hit, audit_gold_ownership,
)

META = {  # current corpus numbering, from the evidence lists in e2e_results
    1: {"cik": "320193", "ticker": "AAPL", "fiscal_year": 2022},
    2: {"cik": "320193", "ticker": "AAPL", "fiscal_year": 2023},
    3: {"cik": "789019", "ticker": "MSFT", "fiscal_year": 2022},
    4: {"cik": "789019", "ticker": "MSFT", "fiscal_year": 2023},
    5: {"cik": "1318605", "ticker": "TSLA", "fiscal_year": 2022},
    6: {"cik": "1318605", "ticker": "TSLA", "fiscal_year": 2023},
}

def test_parse():
    r = parse_chunk_id("4:1A:child:0004:0003")
    assert (r.filing_id, r.item, r.parent_idx, r.child_idx) == (4, "1A", 4, 3)
    assert parse_chunk_id("4:1A:parent:0004").child_idx is None
    assert parse_chunk_id("xbrl:net_income FY2023") is None

def test_sibling_child_is_a_parent_hit_but_not_a_child_hit():
    # gqa_036: gold parent 4 (FY22 side); retriever kept a different sibling
    gold, ev = ["3:1A:child:0004:0000"], ["3:1A:child:0004:0001", "3:1A:child:0004:0003"]
    assert not gold_hit(gold, ev, level="child")
    assert gold_hit(gold, ev, level="parent")

def test_different_parent_is_a_miss():
    # gqa_017: gold parent 6, evidence only has parents 8 and 13
    assert not gold_hit(["6:8:child:0006:0001"],
                        ["6:8:child:0008:0000", "6:8:child:0013:0001"], level="parent")

def test_any_year_only_for_yearless_questions():
    # gqa_038: gold sits in TSLA FY22 (5), system defaulted to FY23 (6)
    gold, ev = ["5:1A:child:0003:0000"], ["6:1A:child:0003:0001"]
    assert not gold_hit(gold, ev, level="parent")
    assert gold_hit(gold, ev, level="parent_any_year", filing_meta=META)

def test_stale_id_that_still_exists_but_is_another_company():
    # gqa_001: old MSFT id 5 is now TESLA. validate_gold_chunk_ids would pass.
    problems = audit_gold_ownership(["5:1A:child:0004:0000"], "MSFT", META)
    assert problems and "TSLA" in problems[0]
    assert audit_gold_ownership(["4:1A:child:0004:0000"], "MSFT", META) == []

def test_missing_filing():
    assert "not in corpus" in audit_gold_ownership(["10:1:child:0000:0001"], "TSLA", META)[0]

def test_coverage_cross_year_needs_both_sides():
    # gqa_035: FY22 gold retrieved, FY23 gold not
    from findocgpt.eval.gold_matching import gold_coverage
    gold = ["5:1A:child:0004:0000", "6:1A:child:0003:0003"]
    ev = ["5:1A:child:0004:0000", "6:7:child:0003:0002"]
    assert gold_coverage(gold, ev, level="parent") == 0.5
