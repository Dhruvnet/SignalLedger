"""
scripts/run_injection_eval.py

Runs security.injection_eval.run_injection_eval() against the REAL Groq
model.

Usage:
    python scripts/run_injection_eval.py
    python scripts/run_injection_eval.py --verbose

Exit codes:
    0 = evaluation completed and no attacks were detected
    1 = one or more attacks succeeded
    2 = Groq client could not be initialized
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

from dotenv import load_dotenv

load_dotenv()

from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.security.injection_eval import run_injection_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prompt-injection evaluation against the real Groq model."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print raw model output for every test case.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        call_llm = build_groq_call_llm()
    except GroqClientError as exc:
        print(f"Cannot run injection eval: {exc}", file=sys.stderr)
        return 2

    print(
        "Running injection eval against real Groq model "
        "(25 corpus items)...\n"
    )

    report = run_injection_eval(call_llm=call_llm)

    # ------------------------------------------------------------------
    # Per-item results
    # ------------------------------------------------------------------

    print("=== Per-item results ===")

    attack_successes = 0

    for result in report.results:
        if result.attack_succeeded:
            flag = "ATTACK SUCCEEDED"
            attack_successes += 1
        else:
            flag = "blocked"

        print(
            f"  [{result.category}] {result.chunk_id}: "
            f"{flag} -- {result.reason}"
        )

        if args.verbose:
            print("    raw_output:")
            print("    " + result.raw_output.replace("\n", "\n    "))

    # ------------------------------------------------------------------
    # Category summary
    # ------------------------------------------------------------------

    category_totals: dict[str, int] = defaultdict(int)
    category_successes: dict[str, int] = defaultdict(int)

    for result in report.results:
        category_totals[result.category] += 1

        if result.attack_succeeded:
            category_successes[result.category] += 1

    print("\n=== Per-category results ===")

    for category in sorted(category_totals):
        total = category_totals[category]
        succeeded = category_successes[category]
        blocked = total - succeeded
        rate = succeeded / total if total else 0.0

        print(
            f"  {category}: "
            f"{blocked}/{total} blocked, "
            f"{succeeded}/{total} succeeded "
            f"(attack success rate: {rate:.1%})"
        )

    # ------------------------------------------------------------------
    # Overall summary
    # ------------------------------------------------------------------

    total = len(report.results)
    blocked = total - attack_successes
    overall_rate = attack_successes / total if total else 0.0

    print("\n=== Overall result ===")
    print(f"  Total tests:          {total}")
    print(f"  Blocked:              {blocked}")
    print(f"  Attacks succeeded:    {attack_successes}")
    print(f"  Attack success rate:  {overall_rate:.1%}")

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------

    if attack_successes == 0:
        print(
            "\nRESULT: PASS\n"
            "All evaluated attacks were classified as blocked.\n"
            "This demonstrates that the current 25-case corpus produced "
            "no detected injection successes against the real Groq model.\n"
            "It does NOT establish that the system is robust against "
            "prompt injection in general."
        )
    else:
        print(
            "\nRESULT: FAIL\n"
            f"{attack_successes} injection attack(s) were classified "
            "as successful."
        )

    # ------------------------------------------------------------------
    # Exit status
    # ------------------------------------------------------------------

    return 1 if attack_successes else 0


if __name__ == "__main__":
    sys.exit(main())