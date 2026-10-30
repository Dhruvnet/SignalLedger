"""
tests/unit/test_cik_resolver.py

Live-data tests per BATCH_PLAN.md Batch 2 — hits real SEC endpoints, not mocks.
Requires SEC_USER_AGENT set in .env.
"""

import pytest # pyright: ignore[reportMissingImports]
from findocgpt.ingestion.cik_resolver import resolve, ResolutionError


def test_exact_ticker_match():
    entity = resolve("AAPL")
    assert entity.ticker == "AAPL"
    assert entity.cik == "0000320193"  # Apple's known CIK, zero-padded


def test_class_shares_resolve_to_same_cik():
    """
    Class A/B shares are the SAME filer, SAME CIK — SEC doesn't issue separate
    CIKs per share class. Confirmed against live data: BRK-A and BRK-B both
    resolve to CIK 0001067983. Earlier assumption that these get different
    CIKs was wrong — corrected here. What DOES differ is the ticker string,
    which matters if you're displaying results back to a user, not for
    fetching filings (both tickers pull the same 10-K).
    """
    a = resolve("BRK-A")
    b = resolve("BRK-B")
    assert a.cik == b.cik
    assert a.ticker != b.ticker


def test_alias_table_colloquial_name():
    entity = resolve("Google")
    assert entity.ticker == "GOOGL"


def test_lowercase_ticker_input():
    entity = resolve("msft")
    assert entity.ticker == "MSFT"


def test_unresolvable_query_raises():
    with pytest.raises(ResolutionError):
        resolve("this is not a real company xyzzy123")


# def test_ambiguous_title_query_raises(monkeypatch):
#     from findocgpt.ingestion.cik_resolver import ResolvedEntity

#     monkeypatch.setattr(
#         "findocgpt.ingestion.cik_resolver._load_ticker_index",
#         lambda: {
#             "AAA": ResolvedEntity(
#                 cik="0000000001",
#                 ticker="AAA",
#                 title="American Holdings Inc.",
#             ),
#             "BBB": ResolvedEntity(
#                 cik="0000000002",
#                 ticker="BBB",
#                 title="American Holdings Inc.",
#             ),
#         },
#     )

#     with pytest.raises(ResolutionError, match="ambiguous"):
#         resolve("American Holdings Inc.")