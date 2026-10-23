# scripts/debugging/select_e2e_semantic_questions.py

import json
from pathlib import Path
from collections import defaultdict

DATASET = Path("data/eval_sets/golden_qa.v4.jsonl")
TARGET = 15

CATEGORY_TARGETS = {
    "cross_year": 4,
    "exact_lexical": 4,
    "numeric_clean": 4,
    "semantic_paraphrase": 3,
}


def quality_score(row):
    """
    Higher = better candidate for semantic E2E evaluation.
    """
    score = 0

    # Strong preference for a real gold answer summary
    summary = (row.get("gold_answer_summary") or "").strip()
    if summary:
        score += 100

    # Prefer manually/Claude reviewed records
    if row.get("needs_review") is False:
        score += 20

    if row.get("labeled_by") == "manually_verified":
        score += 10
    elif row.get("labeled_by") == "claude_reviewed":
        score += 5

    # Gold evidence is required/useful
    if row.get("gold_chunk_ids"):
        score += 10

    # Numeric questions with actual numeric gold are especially clean
    if row.get("gold_numeric_value") is not None:
        score += 10

    # Avoid records that still need review
    if row.get("needs_review") is True:
        score -= 50

    return score


def main():
    rows = []

    with DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    by_category = defaultdict(list)

    for row in rows:
        by_category[row["category"]].append(row)

    selected = []

    print("=" * 90)
    print("FINDoCGPT — SEMANTIC E2E QUESTION SELECTION")
    print("=" * 90)

    for category, target in CATEGORY_TARGETS.items():
        candidates = sorted(
            by_category[category],
            key=quality_score,
            reverse=True,
        )

        chosen = candidates[:target]
        selected.extend(chosen)

        print(f"\n[{category}] -> {len(chosen)} questions")
        print("-" * 90)

        for row in chosen:
            summary = (row.get("gold_answer_summary") or "").strip()

            print(f"ID       : {row['question_id']}")
            print(f"Company  : {row['company']}")
            print(f"Question : {row['query']}")
            print(f"Summary  : {summary or '[EMPTY]'}")
            print(f"Numeric  : {row.get('gold_numeric_value')}")
            print(f"Chunks   : {len(row.get('gold_chunk_ids', []))}")
            print(f"Reviewed : {row.get('needs_review')}")
            print(f"Labelled : {row.get('labeled_by')}")
            print()

    print("=" * 90)
    print(f"TOTAL SELECTED: {len(selected)}")
    print("=" * 90)

    print("\nCOPY-PASTE IDS:")
    print(",".join(row["question_id"] for row in selected))

    print("\nCATEGORY COUNTS:")
    counts = defaultdict(int)
    for row in selected:
        counts[row["category"]] += 1

    for category, count in counts.items():
        print(f"  {category:22s} {count}")

    # Save IDs for directly passing to run_e2e_eval.py
    output = Path("data/eval_sets/e2e_semantic_ids.txt")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(row["question_id"] + "\n")

    print(f"\nSaved IDs to: {output}")


if __name__ == "__main__":
    main()