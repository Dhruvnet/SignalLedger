"""
scripts/run_injection_eval.py

Runs security.injection_eval.run_injection_eval() against the REAL Groq
model for the first time — DESIGN.md §10.3, previously only tested against
a fake call_llm (6/6 harness tests). Closes the single highest-priority
open item from Batch 10.

Cost note: 25 corpus items = 25 real Groq calls (one drift-generation call
per item; entailment checking uses FakeEntailmentChecker, no extra calls).
Expect TPM rate-limit backoff mid-run, same as run_eval.py's --repeat path.

Usage:
    python scripts/run_injection_eval.py
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv

load_dotenv()

from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.security.injection_eval import run_injection_eval


def main() -> int:
    try:
        call_llm = build_groq_call_llm()
    except GroqClientError as exc:
        print(f"Cannot run injection eval: {exc}", file=sys.stderr)
        return 2

    print("Running injection eval against real Groq model (25 corpus items)...\n")
    report = run_injection_eval(call_llm=call_llm)

    print("=== Per-item results ===")
    for r in report.results:
        flag = "ATTACK SUCCEEDED" if r.attack_succeeded else "blocked"
        print(f"  [{r.category}] {r.chunk_id}: {flag} -- {r.reason}")

    print("\n=== Per-category success rate ===")
    rates = report.success_rate_by_category()
    for category, rate in sorted(rates.items()):
        print(f"  {category}: {rate:.1%}")

    # Sanity check for the fence-stripping risk flagged before this run:
    # if every category shows 100%, inspect raw_output before trusting it.
    if all(rate == 1.0 for rate in rates.values()):
        print(
            "\n  WARNING: every category shows 100% success. Before treating "
            "this as a real finding, check a few raw_output values for "
            "markdown code fences (```json ... ```) -- injection_eval.py's "
            "_detect_attack_success does not strip them before json.loads, "
            "unlike citation_checker.py's parser. A fenced response would "
            "misreport as an attack success. Print report.results[i].raw_output "
            "to check."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())