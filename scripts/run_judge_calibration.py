"""
scripts/run_judge_calibration.py

Step 3, final step of DESIGN.md §9.3. Reads the pool file, pulls every pair
that has BOTH a judge_label (from capture_judge_pairs.py) and a human_label
(from label_judge_pairs.py), and computes real Cohen's kappa via
findocgpt.eval.judge_calibration.calibration_report() -- that module was
already fully implemented and tested (tests/eval/test_judge_calibration.py)
but had never been wired to real data; this is that wiring.

Usage:
    python scripts/run_judge_calibration.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from findocgpt.eval.judge_calibration import calibration_report

DEFAULT_POOL_PATH = "data/eval_sets/judge_calibration_pool.jsonl"
MIN_LABELS = 20  # DESIGN.md §9.3's stated floor


def main(pool_path: str, allow_under_minimum: bool) -> int:
    path = Path(pool_path)
    if not path.exists():
        print(f"No pool file at {path} -- run scripts/capture_judge_pairs.py first.", file=sys.stderr)
        return 2

    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    labeled = [r for r in records if r.get("human_label") is not None]

    print(f"Pool: {len(records)} total pairs, {len(labeled)} human-labeled.")

    if len(labeled) < MIN_LABELS and not allow_under_minimum:
        print(
            f"Only {len(labeled)} labeled pairs -- DESIGN.md §9.3 asks for {MIN_LABELS}-30 "
            f"minimum before reporting kappa as a real number. Run "
            f"scripts/label_judge_pairs.py to label more, or rerun this script with "
            f"--allow-under-minimum to see a preliminary number anyway (label it as "
            f"preliminary if you report it)."
        )
        return 1

    human_labels = [r["human_label"] for r in labeled]
    judge_labels = [r["judge_label"] for r in labeled]

    report = calibration_report(human_labels, judge_labels)

    print(f"\n=== Judge Calibration Report (n={report.n}) ===")
    print(f"Percent agreement: {report.percent_agreement:.3f}")
    print(f"Cohen's kappa:     {report.cohens_kappa:.3f}")
    print(f"\nConfusion matrix (human_label, judge_label) -> count:")
    for (human, judge), count in sorted(report.confusion.items()):
        marker = "" if human == judge else "  <-- disagreement"
        print(f"  ({human:>10}, {judge:>10}) : {count}{marker}")

    if len(labeled) < MIN_LABELS:
        print(f"\nNote: n={len(labeled)} is under the {MIN_LABELS}-30 minimum -- treat this as preliminary.")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=DEFAULT_POOL_PATH)
    parser.add_argument(
        "--allow-under-minimum", action="store_true",
        help="Compute kappa even with fewer than 20 labeled pairs (preliminary only)",
    )
    args = parser.parse_args()
    sys.exit(main(args.pool, args.allow_under_minimum))
