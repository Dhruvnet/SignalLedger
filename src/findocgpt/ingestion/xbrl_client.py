"""
src/findocgpt/ingestion/xbrl_client.py

XBRL numeric fact extraction from SEC's companyconcept / companyfacts APIs.

Known bug this exists to prevent (DESIGN_v5.md §2, §8 item 3): naively taking
the last entry (or last N entries) of a concept's "units" array to get the
"latest" annual figure actually pulls whatever fact was most recently *filed*
— which is very often a quarterly (10-Q) datapoint with a ~90-day period, not
the annual (10-K) figure with a ~365-day period. XBRL "duration" concepts
(Revenues, NetIncomeLoss, etc.) mix quarterly and annual facts in the same
array with no structural separation; the only reliable signal is the actual
(end - start) period length. Fixed here with an explicit period-length filter
(~350-380 days) applied before any "latest" selection happens.

Second real-world wrinkle handled here: the revenue concept tag itself isn't
stable across companies or time. ASC 606 adoption (~2018) moved most filers
from `Revenues` to `RevenueFromContractWithCustomerExcludingAssessedTax` (or
...IncludingAssessedTax), and some older/smaller filers still use
`SalesRevenueNet`. There's no single canonical tag — this module tries an
ordered fallback list and reports which tag actually resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Optional

from findocgpt.ingestion.sec_client import get_json, SECClientError

_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
_COMPANYCONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik10}/{taxonomy}/{tag}.json"

# Annual (10-K) duration periods run roughly 350-380 days depending on fiscal
# calendar quirks (52/53-week fiscal years, leap years). Quarterly periods run
# ~80-100 days. This gap is wide and reliable — the filter below is the fix
# for the "stale quarterly data" bug described in the module docstring.
MIN_ANNUAL_PERIOD_DAYS = 350
MAX_ANNUAL_PERIOD_DAYS = 380

# Ordered fallback list, most-current convention first. Tried in order; the
# first tag with a usable fact for the requested fiscal year wins.
REVENUE_TAG_FALLBACKS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
]

NET_INCOME_TAG_FALLBACKS = [
    "NetIncomeLoss",
    "ProfitLoss",
]

INTEREST_INCOME_TAG_FALLBACKS = [
    "InvestmentIncomeInterest",
    "InterestIncomeOther",
    "InterestAndOtherIncome",
    "InterestIncomeExpenseNet",
]

INTEREST_CAPITALIZED_TAG_FALLBACKS = [
    "InterestCostsCapitalized",
]

OPERATING_CASH_FLOW_TAG_FALLBACKS = [
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
]

_DEFAULT_FORMS = ("10-K", "10-K/A")


class XBRLClientError(Exception):
    """Base error for XBRL fetch/parse failures."""


class XBRLDataError(XBRLClientError):
    """Raised when no usable fact exists for a concept/fiscal-year combo,
    after exhausting the tag fallback list (if any)."""


@dataclass(frozen=True)
class XBRLFact:
    tag: str
    taxonomy: str
    value: float
    unit: str
    start: Optional[date]   # None for instant (balance-sheet) concepts
    end: date
    fiscal_year: int        # SEC's own "fy" field, for cross-checking
    fiscal_period: str      # SEC's own "fp" field, e.g. "FY", "Q4"
    form: str
    accession_number: str
    filed: date


def _cik10(cik: str) -> str:
    """Zero-pad to the 10-digit form required by data.sec.gov endpoints."""
    return str(int(cik)).zfill(10)


@lru_cache(maxsize=256)
def fetch_company_concept(cik: str, tag: str, taxonomy: str = "us-gaap") -> Optional[dict]:
    """Fetch a single XBRL concept for a company (lighter than the full
    companyfacts blob — this is the endpoint the tag-fallback loop uses).

    Returns None (not an exception) if the company simply doesn't report this
    tag — a 404 here is an expected, common outcome when walking a fallback
    list, not an error condition.
    """
    url = _COMPANYCONCEPT_URL.format(cik10=_cik10(cik), taxonomy=taxonomy, tag=tag)
    try:
        return get_json(url)
    except SECClientError as exc:
        if getattr(exc, "status_code", None) == 404:
            return None
        raise


@lru_cache(maxsize=32)
def fetch_company_facts(cik: str) -> dict:
    """Fetch the full companyfacts blob (every tag the company has ever
    reported). Heavier than fetch_company_concept — useful for exploring what
    tags a company actually uses, not for the hot path of a known concept."""
    url = _COMPANYFACTS_URL.format(cik10=_cik10(cik))
    return get_json(url)


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _period_days(entry: dict) -> Optional[int]:
    """None for instant (balance-sheet) facts, which have no 'start'."""
    if "start" not in entry:
        return None
    return (_parse_date(entry["end"]) - _parse_date(entry["start"])).days


def _is_annual_duration(entry: dict) -> bool:
    days = _period_days(entry)
    if days is None:
        return False
    return MIN_ANNUAL_PERIOD_DAYS <= days <= MAX_ANNUAL_PERIOD_DAYS


def _candidate_units(concept_json: dict) -> list[dict]:
    """Facts live under units.USD (occasionally another currency/unit key —
    fall back to whatever's present if USD is absent, e.g. a few filers use
    'USD-per-shares' style keys for EPS-adjacent concepts)."""
    units = concept_json.get("units", {})
    if "USD" in units:
        return units["USD"]
    if not units:
        return []
    first_key = next(iter(units))
    return units[first_key]


def get_annual_value(
    cik: str,
    tag: str,
    fiscal_year: int,
    taxonomy: str = "us-gaap",
    forms: tuple[str, ...] = _DEFAULT_FORMS,
) -> XBRLFact:
    """Get a single tag's annual (10-K) value for a fiscal year.

    Core fix lives here: candidates are filtered by period length BEFORE
    "latest" selection — never by array position. Duration concepts
    (Revenues, NetIncomeLoss, ...) are filtered to ~350-380 day periods;
    instant concepts (Assets, ...) have no period length and are filtered
    purely by end-date year + form instead.

    Raises XBRLDataError if the tag doesn't exist for this company, or exists
    but has no fact matching this fiscal year + form + (for duration
    concepts) annual period length.
    """
    concept_json = fetch_company_concept(cik, tag, taxonomy)
    if concept_json is None:
        raise XBRLDataError(f"CIK {cik}: tag '{taxonomy}:{tag}' not reported by this filer.")

    entries = _candidate_units(concept_json)
    if not entries:
        raise XBRLDataError(f"CIK {cik}: tag '{taxonomy}:{tag}' has no unit data.")

    is_duration = any("start" in e for e in entries)

    candidates = []
    for e in entries:
        if e.get("form") not in forms:
            continue
        end_year = _parse_date(e["end"]).year
        if end_year != fiscal_year:
            continue
        if is_duration and not _is_annual_duration(e):
            continue  # the actual bug fix: reject quarterly/partial periods
        candidates.append(e)

    if not candidates:
        raise XBRLDataError(
            f"CIK {cik}: tag '{taxonomy}:{tag}' has no annual fact for FY{fiscal_year} "
            f"matching forms {forms}. (Found {len(entries)} total facts for this tag, "
            f"none passed the period-length + form + year filter.)"
        )

    # Multiple candidates can survive (e.g. an original 10-K plus a later
    # 10-K/A restating the same figure). Prefer the most recently filed —
    # that's the most authoritative/corrected version — as an explicit,
    # loggable tie-break rather than an implicit array-order assumption.
    best = max(candidates, key=lambda e: e["filed"])

    return XBRLFact(
        tag=tag,
        taxonomy=taxonomy,
        value=float(best["val"]),
        unit="USD" if "USD" in concept_json.get("units", {}) else next(iter(concept_json.get("units", {"?": None}))),
        start=_parse_date(best["start"]) if "start" in best else None,
        end=_parse_date(best["end"]),
        fiscal_year=best.get("fy", fiscal_year),
        fiscal_period=best.get("fp", "FY"),
        form=best["form"],
        accession_number=best["accn"],
        filed=_parse_date(best["filed"]),
    )


def _get_with_fallback(
    cik: str,
    fiscal_year: int,
    tag_fallbacks: list[str],
    forms: tuple[str, ...] = _DEFAULT_FORMS,
) -> XBRLFact:
    errors = []
    for tag in tag_fallbacks:
        try:
            return get_annual_value(cik, tag, fiscal_year, forms=forms)
        except XBRLDataError as exc:
            errors.append(str(exc))
            continue

    raise XBRLDataError(
        f"CIK {cik}, FY{fiscal_year}: none of {tag_fallbacks} resolved. "
        f"Attempts: {' | '.join(errors)}"
    )


def get_revenue(cik: str, fiscal_year: int, forms: tuple[str, ...] = _DEFAULT_FORMS) -> XBRLFact:
    """Revenue with the full tag-fallback chain applied. `.tag` on the result
    tells you which convention this filer actually uses — worth logging per
    company, since it varies and matters for reproducibility."""
    return _get_with_fallback(cik, fiscal_year, REVENUE_TAG_FALLBACKS, forms)


def get_net_income(cik: str, fiscal_year: int, forms: tuple[str, ...] = _DEFAULT_FORMS) -> XBRLFact:
    return _get_with_fallback(cik, fiscal_year, NET_INCOME_TAG_FALLBACKS, forms)

def get_interest_income(cik: str, fiscal_year: int, forms: tuple[str, ...] = _DEFAULT_FORMS) -> XBRLFact:
    return _get_with_fallback(cik, fiscal_year, INTEREST_INCOME_TAG_FALLBACKS, forms)

def get_interest_capitalized(
    cik: str, fiscal_year: int, forms: tuple[str, ...] = _DEFAULT_FORMS
) -> XBRLFact:
    return _get_with_fallback(cik, fiscal_year, INTEREST_CAPITALIZED_TAG_FALLBACKS, forms)

def get_operating_cash_flow(
    cik: str, fiscal_year: int, forms: tuple[str, ...] = _DEFAULT_FORMS
) -> XBRLFact:
    return _get_with_fallback(cik, fiscal_year, OPERATING_CASH_FLOW_TAG_FALLBACKS, forms)