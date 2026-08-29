"""
scripts/capture_judge_pairs.py

Step 1 of judge calibration (DESIGN.md §9.3). Runs the real DriftAgent
across ingested company pairs exactly like run_eval.py's citation-accuracy
path, but with a logging wrapper around the entailment checker so every
individual (premise, hypothesis) -> judge_label decision gets captured --
not just the aggregate citation_accuracy number.

Appends new, deduplicated pairs to data/eval_sets/judge_calibration_pool.jsonl.
Safe to run multiple times: each run's claims differ somewhat (drift agent
output isn't fully deterministic even at temperature=0/seed=42, observed
live across repeated runs this session) so repeated runs are a legitimate
way to grow the pool toward the 20-30 minimum DESIGN.md §9.3 asks for, not
a hack -- duplicates (same premise+hypothesis, hashed) are skipped, not
double-counted.

human_label is left null on every new record. Labeling happens separately
via scripts/label_judge_pairs.py -- this script's only job is collecting
candidate pairs, not asking you to label them mid-run.

Usage:
    python scripts/capture_judge_pairs.py
    python scripts/capture_judge_pairs.py --company AAPL --years 2022 2023
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from findocgpt.agents.drift_agent import DriftAgent
from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.verification.citation_checker import (
    EntailmentChecker,
    EntailmentResult,
    LLMJudgeEntailmentChecker,
)

DEFAULT_POOL_PATH = "data/eval_sets/judge_calibration_pool.jsonl"


def _pair_id(*parts: str) -> str:
    """Stable dedup key -- same (premise(s), hypothesis) always hashes the
    same way, so rerunning this script never double-adds a pair the pool
    already has."""
    joined = "\x1f".join(parts)  # unit separator, won't collide with real text
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


class LoggingEntailmentChecker:
    """Wraps a real EntailmentChecker and records every call it makes.
    Implements the same Protocol (check, check_comparison) so it drops
    straight into DriftAgent(entailment_checker=...) with zero changes to
    drift_agent.py -- every judge decision the agent makes internally
    (both the per-claim check() calls from check_citations_batch AND the
    inline check_comparison() calls for new/removed findings) gets captured
    here, not just the ones that end up in the final report."""

    def __init__(self, inner: EntailmentChecker, source_context: dict):
        self._inner = inner
        self._source_context = source_context
        self.records: list[dict] = []

    def check(self, premise: str, hypothesis: str) -> EntailmentResult:
        result = self._inner.check(premise, hypothesis)
        self.records.append(
            {
                "id": _pair_id(premise, hypothesis),
                "kind": "single",
                "premise": premise,
                "hypothesis": hypothesis,
                "judge_label": result.label.value,
                "judge_confidence": result.confidence,
                "human_label": None,
                "source": self._source_context,
            }
        )
        return result

    def check_comparison(
        self, prior_premise: str, current_premise: str, hypothesis: str
    ) -> EntailmentResult:
        result = self._inner.check_comparison(prior_premise, current_premise, hypothesis)
        self.records.append(
            {
                "id": _pair_id(prior_premise, current_premise, hypothesis),
                "kind": "comparison",
                "prior_premise": prior_premise,
                "current_premise": current_premise,
                "hypothesis": hypothesis,
                "judge_label": result.label.value,
                "judge_confidence": result.confidence,
                "human_label": None,
                "source": self._source_context,
            }
        )
        return result


def _build_evidence_pack(
    pg: PostgresStore, cik: str, years: list[int], max_chunks_per_year: int = 5
) -> tuple[dict, dict]:
    """Same evidence-pack construction as run_eval.py's private helper --
    duplicated here (not imported) since scripts/ isn't a package and
    run_eval.py isn't meant to be imported from. Keep in sync if that
    function's query changes."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.content, f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f ON f.id = c.filing_id
            WHERE f.cik = %s
              AND f.fiscal_year = ANY(%s)
              AND c.chunk_type = 'child'
              AND c.section_title ILIKE ANY(ARRAY['%%Risk Factors%%', '%%Cybersecurity%%'])
            ORDER BY f.fiscal_year, c.chunk_id
            """,
            (cik, years),
        )
        rows = cur.fetchall()

    chunks_by_year: dict[int, list[dict]] = {year: [] for year in years}
    for row in rows:
        year = row["fiscal_year"]
        if year not in chunks_by_year or len(chunks_by_year[year]) >= max_chunks_per_year:
            continue
        chunks_by_year[year].append(
            {"chunk_id": row["chunk_id"], "text": row["content"], "fiscal_year": year}
        )

    chunks = [chunk for year in sorted(years) for chunk in chunks_by_year[year]]
    pack = {"chunks": chunks}
    state = {
        "query": f"Compare risk disclosures for CIK {cik} across {years}",
        "resolved_cik": cik,
        "resolved_years": years,
        "evidence_pack": pack,
    }
    return pack, state


def _load_existing_ids(pool_path: Path) -> set[str]:
    if not pool_path.exists():
        return set()
    ids = set()
    with pool_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            ids.add(json.loads(line)["id"])
    return ids


def capture_for_pair(
    pg: PostgresStore, cik: str, years: list[int], call_llm, source_context: dict
) -> list[dict]:
    pack, state = _build_evidence_pack(pg, cik, years)
    if not pack["chunks"]:
        print(f"  No evidence chunks for CIK {cik} {years} -- skipping.")
        return []

    real_checker = LLMJudgeEntailmentChecker(call_llm=call_llm)
    logging_checker = LoggingEntailmentChecker(real_checker, source_context)
    agent = DriftAgent(call_llm=call_llm, entailment_checker=logging_checker)

    result_state = agent.run(state)
    if result_state.get("partial_result"):
        print(f"  PARTIAL_RESULT for CIK {cik} {years}: {result_state.get('partial_result_reason')}")

    return logging_checker.records


def main(pool_path: str, company: str | None, years: list[int] | None) -> int:
    try:
        call_llm = build_groq_call_llm()
    except GroqClientError as exc:
        print(f"Cannot capture pairs: {exc}", file=sys.stderr)
        return 2

    path = Path(pool_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_ids(path)
    print(f"Pool currently has {len(existing_ids)} pairs at {path}")

    new_records: list[dict] = []

    with PostgresStore() as pg:
        if company and years:
            with pg._cursor() as cur:
                cur.execute("SELECT DISTINCT cik FROM ingested_filings WHERE ticker = %s", (company,))
                row = cur.fetchone()
            if row is None:
                print(f"No ingested filings for ticker {company}", file=sys.stderr)
                return 2
            print(f"=== Capturing: CIK {row['cik']}, years {sorted(years)} ===")
            records = capture_for_pair(
                pg, row["cik"], sorted(years), call_llm,
                source_context={"cik": row["cik"], "years": sorted(years)},
            )
            new_records.extend(records)
        else:
            with pg._cursor() as cur:
                cur.execute(
                    """
                    SELECT cik, array_agg(DISTINCT fiscal_year ORDER BY fiscal_year) AS years
                    FROM ingested_filings GROUP BY cik HAVING COUNT(DISTINCT fiscal_year) >= 2
                    """
                )
                multi_year = cur.fetchall()
            for row in multi_year:
                pair_years = row["years"][-2:]
                print(f"=== Capturing: CIK {row['cik']}, years {pair_years} ===")
                records = capture_for_pair(
                    pg, row["cik"], pair_years, call_llm,
                    source_context={"cik": row["cik"], "years": pair_years},
                )
                new_records.extend(records)

    added = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in new_records:
            if record["id"] in existing_ids:
                continue
            handle.write(json.dumps(record) + "\n")
            existing_ids.add(record["id"])
            added += 1

    print(f"\nAdded {added} new unique pairs (skipped {len(new_records) - added} duplicates).")
    print(f"Pool total: {len(existing_ids)} pairs.")
    unlabeled = len(existing_ids) - sum(
        1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        and json.loads(line).get("human_label") is not None
    ) if path.exists() else 0
    print(f"Run scripts/label_judge_pairs.py to hand-label the unlabeled ones.")
    if len(existing_ids) < 20:
        print(
            f"Pool still under DESIGN.md §9.3's 20-30 minimum -- rerun this script "
            f"(claims vary run to run) or ingest more company pairs to grow it further."
        )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=DEFAULT_POOL_PATH)
    parser.add_argument("--company", default=None, help="ticker, e.g. AAPL")
    parser.add_argument("--years", type=int, nargs="+", default=None)
    args = parser.parse_args()
    sys.exit(main(args.pool, args.company, args.years))
