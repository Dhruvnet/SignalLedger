"""
scripts/run_eval.py

Batch 11 full eval harness, DESIGN.md §9 -- everything beyond the
retrieval-only ablation table (run_ablation.py covers that half).

What this actually runs, with real data, real LLM calls (GROQ_API_KEY
required):

  1. Citation accuracy -- runs the REAL DriftAgent (Batch 9) against a real
     two-fiscal-year pair from your ingested corpus, through the REAL
     citation_checker (Batch 8, LLMJudgeEntailmentChecker). Produces one
     real citation_accuracy number per company pair run.

  2. Numeric verifier smoke check -- runs verify_numeric_claim() against
     the numeric_clean questions in golden_qa.jsonl, prints what it
     classified each as. Does NOT compute precision/recall/F1 (see
     BLOCKED note below).

BLOCKED, not faked:

  - numeric_verifier_prf() needs a `gold_status` label per question (what
    the classification SHOULD be) to compare against the verifier's actual
    output. golden_qa.jsonl's schema doesn't have that field yet -- only
    gold_numeric_value. Add a `gold_status` field
    (VERIFIED|CONFLICTING_EVIDENCE|UNVERIFIED|INSUFFICIENT_EVIDENCE) to the
    numeric_* rows before this can report real PRF numbers. This script
    prints the verifier's raw output so you can hand-label gold_status from
    real behavior instead of guessing it upfront.

  - judge_calibration (Cohen's kappa) needs a human-labeled subsample of
    entailment judgments (20-30 minimum, DESIGN.md §9.3) to compare against
    the LLM judge. None exist yet. This script does not fabricate one --
    skips with a clear message instead of printing a fake kappa.

Replace the whole run_numeric_verifier_smoke_check() function with this
   version. Key changes:
     - concept now comes from q.concept (required by golden_qa.py's loader
       for numeric_* rows) -- no more guessing from query text.
     - rows with concept="unsupported" are still run (so you can eyeball
       behavior) but excluded from PRF -- numeric_verifier has no XBRL path
       for them by design, comparing against them would fabricate signal.
     - rows with a concept but no gold_status yet are run and printed, but
       also excluded from PRF, with a reminder to hand-label them.
     - at the end, PRF is computed over whatever's left (concept in
       {"revenue","net_income"} AND gold_status set) and printed via
       numeric_verifier_prf(). If that set is empty, says so plainly
       instead of printing a fake/empty table.


Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --company AAPL --years 2022 2023
"""

from __future__ import annotations

import argparse
import sys
import json as _json
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

load_dotenv()

from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.agents.drift_agent import DriftAgent
from findocgpt.eval.golden_qa import GoldenQAError, load_golden_qa
from findocgpt.storage.postgres_store import PostgresStore
from findocgpt.verification.citation_checker import LLMJudgeEntailmentChecker
from findocgpt.verification.numeric_verifier import (
    NumericVerifierError,
    verify_numeric_claim,
)
from findocgpt.eval.metrics import numeric_verifier_prf
from findocgpt.eval.significance import bootstrap_confidence_interval


def _build_evidence_pack(
    pg: PostgresStore,
    cik: str,
    years: list[int],
    max_chunks_per_year: int = 5,
) -> tuple[dict, dict]:
    """Pull a bounded, balanced evidence pack for two fiscal years.

    The DriftAgent compares evidence, not an entire pair of filings. Sending
    every Risk Factors/Cybersecurity child chunk can exceed the configured
    LLM provider request budget.

    Keep complete chunks and limit deterministically per year rather than
    truncating chunk text.
    """
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT
                c.chunk_id,
                c.content,
                f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f
                ON f.id = c.filing_id
            WHERE f.cik = %s
              AND f.fiscal_year = ANY(%s)
              AND c.chunk_type = 'child'
              AND c.section_title ILIKE ANY(
                  ARRAY['%%Risk Factors%%', '%%Cybersecurity%%']
              )
            ORDER BY
                f.fiscal_year,
                c.chunk_id
            """,
            (cik, years),
        )
        rows = cur.fetchall()

    chunks_by_year: dict[int, list[dict]] = {year: [] for year in years}

    for row in rows:
        year = row["fiscal_year"]

        if year not in chunks_by_year:
            continue

        if len(chunks_by_year[year]) >= max_chunks_per_year:
            continue

        chunks_by_year[year].append(
            {
                "chunk_id": row["chunk_id"],
                "text": row["content"],
                "fiscal_year": year,
            }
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


def run_citation_accuracy(
    pg: PostgresStore, cik: str, years: list[int], call_llm
) -> None:
    print(f"\n=== Citation accuracy: CIK {cik}, years {years} ===")
    pack, state = _build_evidence_pack(pg, cik, years)

    print(
        f"  Evidence chunks: {len(pack['chunks'])} "
        f"({sum(1 for c in pack['chunks'] if c['fiscal_year'] == years[0])} for {years[0]}, "
        f"{sum(1 for c in pack['chunks'] if c['fiscal_year'] == years[1])} for {years[1]})"
    )

    if not pack["chunks"]:
        print(
            f"  No Risk Factors/Cybersecurity chunks found for CIK {cik} in {years} -- skipping."
        )
        return

    entailment_checker = LLMJudgeEntailmentChecker(call_llm=call_llm)
    agent = DriftAgent(call_llm=call_llm, entailment_checker=entailment_checker)

    result_state = agent.run(state)

    if result_state.get("partial_result"):
        print(f"  PARTIAL_RESULT: {result_state.get('partial_result_reason')}")

        raw = result_state.get("_debug_raw_llm_output")
        if raw:
            print("\n  === RAW LLM OUTPUT ===")
            print(raw)
            print("  === END RAW LLM OUTPUT ===")

        return

    report = result_state.get("report", {})
    print("\n  === PASSED FINDINGS ===")
    for finding in report.get("findings_passed", []):
        print(f"  [{finding['category']}] {finding['section']}")
        print(f"  Claim: {finding['claim']}")
        print(f"  Chunk: {finding['cited_chunk_id']}")
        print(f"  Label: {finding['citation_label']}")
        print()

    print("\n  === FLAGGED FINDINGS ===")
    for finding in report.get("findings_flagged", []):
        print(f"  [{finding['category']}] {finding['section']}")
        print(f"  Claim: {finding['claim']}")
        print(f"  Chunk: {finding['cited_chunk_id']}")
        print(f"  Label: {finding['citation_label']}")
        print()
    print(f"  findings_passed: {len(report.get('findings_passed', []))}")
    print(f"  findings_flagged: {len(report.get('findings_flagged', []))}")
    print(f"  citation_accuracy: {report.get('citation_accuracy'):.3f}")

    # Bootstrap CI over per-claim pass/fail WITHIN this one run -- answers
    # "if a different sample of claims had been drawn, how much would this
    # number move." Same treatment as retrieval metrics' P@5 CI.
    #
    # This is NOT the same thing as PROGRESS.md's observed run-to-run
    # instability (0.333 -> 0.667 -> 1.000 -> 0.333 across identical
    # reruns of the same pair). That's LLM non-determinism -- rerunning
    # changes the underlying values, not just which sample you draw from a
    # fixed set. Bootstrap resampling of ONE run's claims cannot detect or
    # explain that; it would need N repeated runs of the same pair (see
    # --repeat below), and even then N=4 is too few to bootstrap
    # meaningfully -- report the raw range/spread instead of a fabricated CI.
    per_claim = [
        1.0 if f["citation_passed"] else 0.0
        for f in report.get("findings_passed", []) + report.get("findings_flagged", [])
    ]
    if len(per_claim) >= 2:
        ci = bootstrap_confidence_interval(per_claim)
        print(
            f"  citation_accuracy 95% CI (within-run, over {len(per_claim)} claims): "
            f"[{ci.lower:.3f}, {ci.upper:.3f}]"
        )
    else:
        print(
            f"  citation_accuracy CI: skipped, only {len(per_claim)} claim(s) this run "
            f"(bootstrap needs >=2 to be meaningful)"
        )


def run_numeric_verifier_smoke_check(pg: PostgresStore, questions) -> None:
    print("\n=== Numeric verifier smoke check ===")

    numeric_questions = [
        q for q in questions if q.category in ("numeric_clean", "numeric_conflicting")
    ]
    if not numeric_questions:
        print("  No numeric_clean/numeric_conflicting questions in golden_qa.jsonl.")
        return

    with pg._cursor() as cur:
        cur.execute(
            "SELECT chunk_id, filing_id, content FROM chunks WHERE chunk_id = ANY(%s)",
            ([cid for q in numeric_questions for cid in q.gold_chunk_ids],),
        )
        chunk_rows = {r["chunk_id"]: r for r in cur.fetchall()}

    predicted_for_prf: list[str] = []
    gold_for_prf: list[str] = []
    skipped_unsupported: list[str] = []
    skipped_unlabeled: list[str] = []

    for q in numeric_questions:
        first_chunk_id = q.gold_chunk_ids[0]
        row = chunk_rows.get(first_chunk_id)
        if row is None:
            print(f"  {q.question_id}: gold chunk {first_chunk_id} not found, skipping")
            continue

        with pg._cursor() as cur:
            cur.execute(
                "SELECT cik, fiscal_year FROM ingested_filings WHERE id = %s",
                (row["filing_id"],),
            )
            filing = cur.fetchone()

        concept = q.concept  # required by golden_qa.py loader for numeric_* rows

        if concept == "unsupported":
            print(
                f"  {q.question_id}: concept=unsupported (no XBRL path for this fact) "
                f"-- running for visibility, excluded from PRF"
            )
            skipped_unsupported.append(q.question_id)
            # still worth seeing what verify_numeric_claim does with it,
            # but numeric_verifier only accepts a concept it has keywords
            # for -- "unsupported" itself isn't one, so nothing to call here.
            continue

        try:
            result = verify_numeric_claim(
                concept=concept,
                cik=filing["cik"],
                fiscal_year=filing["fiscal_year"],
                filing_chunks=[{"chunk_id": row["chunk_id"], "text": row["content"]}],
            )
        except NumericVerifierError as exc:
            print(f"  {q.question_id}: {exc}")
            continue

        print(
            f"  {q.question_id}: concept={concept} status={result.status.value} "
            f"path_a={result.path_a.value if result.path_a else None} "
            f"path_a_chunk={result.path_a.source_chunk_id if result.path_a else None} "
            f"path_b={result.path_b.value if result.path_b else None} "
            f"delta_pct={result.delta_pct}"
        )

        if q.gold_status is None:
            skipped_unlabeled.append(q.question_id)
            continue

        predicted_for_prf.append(result.status.value)
        gold_for_prf.append(q.gold_status)

    print("\n  === PRF over gold_status-labeled rows ===")
    if skipped_unsupported:
        print(f"  excluded (concept=unsupported): {skipped_unsupported}")
    if skipped_unlabeled:
        print(
            f"  excluded (no gold_status yet -- hand-label from the status= "
            f"output above, per golden_qa.py docstring): {skipped_unlabeled}"
        )

    if not predicted_for_prf:
        print("  No labeled numeric_clean/numeric_conflicting rows to score yet.")
        return

    report = numeric_verifier_prf(predicted_for_prf, gold_for_prf)
    for cls in report.per_class:
        print(
            f"  {cls.label}: precision={cls.precision:.3f} recall={cls.recall:.3f} "
            f"f1={cls.f1:.3f} support={cls.support}"
        )
    print(
        f"  macro: precision={report.macro_precision:.3f} "
        f"recall={report.macro_recall:.3f} f1={report.macro_f1:.3f} "
        f"(n={len(predicted_for_prf)})"
    )


def run_citation_accuracy_repeated(
    pg: PostgresStore, cik: str, years: list[int], call_llm, repeats: int
) -> None:
    """Run the SAME pair N times, report the RANGE of aggregate
    citation_accuracy scores observed -- not a bootstrap CI, a genuinely
    different question ("does rerunning change the answer") from Edit 2's
    within-run sampling CI. PROGRESS.md's 0.333/0.667/1.000/0.333 spread
    is what this measures. Not fabricating a confidence interval out of
    N=repeats identical-condition reruns -- min/max/mean is the honest
    thing to report at this sample size."""
    print(
        f"\n=== Citation accuracy REPEATED ({repeats}x): CIK {cik}, years {years} ==="
    )
    pack, state = _build_evidence_pack(pg, cik, years)
    if not pack["chunks"]:
        print(
            f"  No Risk Factors/Cybersecurity chunks found for CIK {cik} in {years} -- skipping."
        )
        return

    scores: list[float] = []
    diagnostic_rows: list[dict] = []  # per-finding: category, had_compared_id, label

    for i in range(repeats):
        entailment_checker = LLMJudgeEntailmentChecker(call_llm=call_llm)
        agent = DriftAgent(call_llm=call_llm, entailment_checker=entailment_checker)
        result_state = agent.run(dict(state))  # fresh copy, same evidence each run
        if result_state.get("partial_result"):
            print(
                f"  run {i+1}/{repeats}: PARTIAL_RESULT: {result_state.get('partial_result_reason')}"
            )
            continue
        score = result_state.get("report", {}).get("citation_accuracy")
        print(f"  run {i+1}/{repeats}: citation_accuracy={score:.3f}")
        scores.append(score)

        # --- diagnostic: does neutral correlate with missing compared_chunk_id? ---
        raw = result_state.get("_debug_raw_llm_output")
        report = result_state.get("report", {})
        all_findings = report.get("findings_passed", []) + report.get(
            "findings_flagged", []
        )

        if raw:
            try:
                raw_findings = _json.loads(raw.strip())
            except (_json.JSONDecodeError, ValueError):
                raw_findings = []
            # raw_findings[i] lines up with findings by position -- same order
            # drift_agent.py builds them in (enumerate(raw_findings) -> finding-i)
            for idx, raw_item in enumerate(raw_findings):
                if idx >= len(all_findings):
                    break  # defensive, shouldn't happen given drift_agent's 1:1 construction
                category = raw_item.get("category", "changed")
                had_compared_id = bool(raw_item.get("compared_chunk_id"))
                label = all_findings[idx].get("citation_label")
                diagnostic_rows.append(
                    {
                        "run": i + 1,
                        "category": category,
                        "had_compared_chunk_id": had_compared_id,
                        "label": label,
                    }
                )

    if diagnostic_rows:
        print("\n  === compared_chunk_id diagnostic (new/removed findings only) ===")
        new_removed = [
            r for r in diagnostic_rows if r["category"] in ("new", "removed")
        ]
        if not new_removed:
            print(
                "  No new/removed-category findings across these runs -- diagnostic inconclusive, "
                "try a pair with more findings or more repeats."
            )
        else:
            with_id = [r for r in new_removed if r["had_compared_chunk_id"]]
            without_id = [r for r in new_removed if not r["had_compared_chunk_id"]]

            def _neutral_rate(rows):
                if not rows:
                    return None
                return sum(1 for r in rows if r["label"] == "neutral") / len(rows)

            rate_with = _neutral_rate(with_id)
            rate_without = _neutral_rate(without_id)

            print(
                f"  findings WITH compared_chunk_id:    n={len(with_id)}, "
                f"neutral_rate={rate_with if rate_with is not None else 'n/a'}"
            )
            print(
                f"  findings WITHOUT compared_chunk_id: n={len(without_id)}, "
                f"neutral_rate={rate_without if rate_without is not None else 'n/a'}"
            )

            if (
                rate_without is not None
                and rate_with is not None
                and rate_without > rate_with
            ):
                print(
                    "  -> SUPPORTS hypothesis: missing compared_chunk_id correlates with "
                    "higher neutral rate. Instability may be partly/mostly structural "
                    "(inconsistent extraction), not pure model randomness."
                )
            elif rate_without is not None and rate_with is not None:
                print(
                    "  -> DOES NOT support hypothesis at this sample size -- neutral rate "
                    "similar or lower without compared_chunk_id. Structural cause less likely; "
                    "MoE/seed non-determinism remains the leading explanation."
                )
            else:
                print(
                    "  -> Inconclusive -- one bucket is empty at this sample size (n too small). "
                    "Increase --repeat or run against a pair with more new/removed findings."
                )

    if len(scores) < 2:
        print(f"  Only {len(scores)} successful run(s) -- can't characterize spread.")
        return

    print(
        f"\n  spread across {len(scores)} identical reruns: "
        f"min={min(scores):.3f} max={max(scores):.3f} mean={mean(scores):.3f}"
    )
    print(
        f"  NOTE: this range is LLM run-to-run non-determinism, not sampling "
        f"error -- distinct from the within-run bootstrap CI above. Root cause "
        f"(seed non-reproducibility vs MoE inference variance) still not "
        f"determined, per PROGRESS.md."
    )


def main(
    golden_qa_path: str, company: str | None, years: list[int] | None, repeat: int
) -> int:
    try:
        questions = load_golden_qa(golden_qa_path)
    except (FileNotFoundError, GoldenQAError) as exc:
        print(f"Cannot run eval: {exc}", file=sys.stderr)
        return 2

    try:
        call_llm = build_groq_call_llm()
    except GroqClientError as exc:
        print(f"Cannot run eval: {exc}", file=sys.stderr)
        return 2

    with PostgresStore() as pg:
        run_numeric_verifier_smoke_check(pg, questions)

        if company and years:
            with pg._cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT cik FROM ingested_filings WHERE ticker = %s",
                    (company,),
                )
                row = cur.fetchone()
            if row is None:
                print(f"No ingested filings for ticker {company}", file=sys.stderr)
                return 2
            run_citation_accuracy(pg, row["cik"], sorted(years), call_llm)
            if repeat > 1:
                run_citation_accuracy_repeated(
                    pg, row["cik"], sorted(years), call_llm, repeat
                )
        else:
            # default: run against every company with 2+ ingested years
            with pg._cursor() as cur:
                cur.execute("""
                    SELECT cik, array_agg(DISTINCT fiscal_year ORDER BY fiscal_year) AS years
                    FROM ingested_filings GROUP BY cik HAVING COUNT(DISTINCT fiscal_year) >= 2
                    """)
                multi_year = cur.fetchall()
            for row in multi_year:
                run_citation_accuracy(pg, row["cik"], row["years"][-2:], call_llm)
                if repeat > 1:
                    run_citation_accuracy_repeated(
                        pg, row["cik"], row["years"][-2:], call_llm, repeat
                    )

    print("\n=== judge_calibration (Cohen's kappa) ===")
    print("  SKIPPED -- no human-labeled entailment subsample exists yet.")
    print("  DESIGN.md §9.3 needs 20-30 human labels to compare against the judge.")
    print(
        "  Not fabricated. Build that subsample, then wire judge_calibration.calibration_report()."
    )

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-qa", default="data/eval_sets/golden_qa.jsonl")
    parser.add_argument("--company", default=None, help="ticker, e.g. AAPL")
    parser.add_argument("--years", type=int, nargs="+", default=None)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="rerun each citation_accuracy pair N times to measure "
        "run-to-run LLM non-determinism (PROGRESS.md open item). "
        "Costs N extra Groq calls per pair -- off by default.",
    )
    args = parser.parse_args()
    sys.exit(main(args.golden_qa, args.company, args.years, args.repeat))
