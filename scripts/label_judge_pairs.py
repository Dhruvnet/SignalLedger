"""
scripts/label_judge_pairs.py

Step 2 of judge calibration. Interactive CLI over the pool file built by
capture_judge_pairs.py. Shows each unlabeled pair's premise(s) + hypothesis,
asks YOU to decide entail/neutral/contradict.

Deliberately blind: the judge's own label is NOT shown before you answer --
seeing it first would anchor your judgment toward agreeing with it, which
would make kappa measure your agreement with the judge's framing rather
than your independent read of the text. The judge's label is only shown
after you've committed to yours, for your own curiosity.

Saves after every single answer (not batched at the end) so a Ctrl+C
mid-session loses at most the one pair in progress, never earlier work.

Usage:
    python scripts/label_judge_pairs.py
    python scripts/label_judge_pairs.py --limit 10   # label 10 this session, stop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_POOL_PATH = "data/eval_sets/judge_calibration_pool.jsonl"

_LABEL_MAP = {
    "e": "entail",
    "n": "neutral",
    "c": "contradict",
    "s": None,  # skip, leave unlabeled for now
}


def _load_pool(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _save_pool(path: Path, records: list[dict]) -> None:
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    tmp_path.replace(path)  # atomic on POSIX and Windows


def _print_pair(record: dict) -> None:
    print("\n" + "=" * 70)
    if record["kind"] == "single":
        print("PREMISE (cited chunk):")
        print(record["premise"])
    else:
        print("PRIOR_PREMISE (last year's excerpt):")
        print(record["prior_premise"])
        print("\nCURRENT_PREMISE (this year's excerpt):")
        print(record["current_premise"])
    print("\nHYPOTHESIS (the claim):")
    print(record["hypothesis"])
    print("=" * 70)


def main(pool_path: str, limit: int | None) -> int:
    path = Path(pool_path)
    if not path.exists():
        print(f"No pool file at {path} -- run scripts/capture_judge_pairs.py first.", file=sys.stderr)
        return 2

    records = _load_pool(path)
    unlabeled = [r for r in records if r.get("human_label") is None]
    already_labeled = len(records) - len(unlabeled)

    print(f"Pool: {len(records)} total, {already_labeled} already labeled, {len(unlabeled)} remaining.")
    if not unlabeled:
        print("Nothing left to label. Run scripts/run_judge_calibration.py.")
        return 0

    labeled_this_session = 0
    for record in unlabeled:
        if limit is not None and labeled_this_session >= limit:
            break

        _print_pair(record)
        print(f"[{already_labeled + labeled_this_session + 1}/{len(records)}] "
              f"(e)ntail / (n)eutral / (c)ontradict / (s)kip / (q)uit: ", end="")
        answer = input().strip().lower()

        if answer == "q":
            break
        if answer not in _LABEL_MAP:
            print("Unrecognized input, treating as skip.")
            continue

        label = _LABEL_MAP[answer]
        if label is None:
            continue  # skip -- stays unlabeled, will show again next run

        record["human_label"] = label
        labeled_this_session += 1
        _save_pool(path, records)  # save immediately, not batched
        print(f"Saved. (judge said: {record['judge_label']})")

    remaining = sum(1 for r in records if r.get("human_label") is None)
    print(f"\nLabeled {labeled_this_session} this session. {remaining} still unlabeled.")
    total_labeled = len(records) - remaining
    if total_labeled < 20:
        print(f"Total labeled ({total_labeled}) still under DESIGN.md §9.3's 20-30 minimum.")
    else:
        print(f"Total labeled ({total_labeled}) meets the minimum -- run scripts/run_judge_calibration.py.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=DEFAULT_POOL_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Stop after labeling this many this session")
    args = parser.parse_args()
    sys.exit(main(args.pool, args.limit))
