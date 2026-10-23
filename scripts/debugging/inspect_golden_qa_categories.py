import json
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# CONFIG
# ============================================================

GOLDEN_QA_PATH = Path("data/eval_sets/golden_qa.v4.jsonl")


# ============================================================
# HELPERS
# ============================================================

def value_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    if isinstance(value, (int, float)):
        return "number"
    return "string"


def short_value(value, max_len=120):
    text = json.dumps(value, ensure_ascii=False)

    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


# ============================================================
# LOAD
# ============================================================

if not GOLDEN_QA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find golden QA file: {GOLDEN_QA_PATH}"
    )

records = []

with GOLDEN_QA_PATH.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        line = line.strip()

        if not line:
            continue

        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"[WARNING] Invalid JSON on line {line_no}: {e}")


if not records:
    raise RuntimeError("No records found.")


# ============================================================
# GROUP BY CATEGORY
# ============================================================

categories = defaultdict(list)

for record in records:
    category = record.get("category", "<MISSING CATEGORY>")
    categories[category].append(record)


# ============================================================
# GLOBAL SUMMARY
# ============================================================

print("=" * 90)
print("GOLDEN QA CATEGORY INVENTORY")
print("=" * 90)

print(f"\nTotal questions: {len(records)}")
print(f"Total categories: {len(categories)}")

print("\nCategories:")
for category, items in sorted(categories.items()):
    print(f"  {category:<30} {len(items)}")


# ============================================================
# CATEGORY DETAILS
# ============================================================

for category, items in sorted(categories.items()):

    print("\n")
    print("=" * 90)
    print(f"CATEGORY: {category}")
    print(f"QUESTIONS: {len(items)}")
    print("=" * 90)

    # --------------------------------------------------------
    # Keys
    # --------------------------------------------------------

    key_presence = Counter()
    key_types = defaultdict(Counter)

    for item in items:
        for key, value in item.items():
            key_presence[key] += 1
            key_types[key][value_type(value)] += 1

    print("\nKEYS:")
    print("-" * 90)

    for key in sorted(key_presence):

        present = key_presence[key]
        missing = len(items) - present
        types = ", ".join(
            f"{t}={count}"
            for t, count in key_types[key].items()
        )

        status = "ALWAYS" if missing == 0 else "OPTIONAL"

        print(
            f"  {key:<28} "
            f"{status:<8} "
            f"present={present:<4} "
            f"missing={missing:<4} "
            f"types=[{types}]"
        )

    # --------------------------------------------------------
    # Useful categorical values
    # --------------------------------------------------------

    print("\nUNIQUE VALUES:")
    print("-" * 90)

    # Fields where unique values are actually useful
    candidate_fields = [
        "company",
        "cik",
        "fiscal_years",
        "expect_answerable",
        "needs_review",
        "labeled_by",
        "gold_numeric_value",
        "gold_numeric_tolerance_pct",
    ]

    for field in candidate_fields:

        values = []

        for item in items:
            if field in item:
                value = item[field]

                # Convert lists/dicts into JSON strings
                if isinstance(value, (list, dict)):
                    value = json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True
                    )

                values.append(value)

        if not values:
            continue

        counter = Counter(values)

        print(f"\n  {field}:")
        for value, count in counter.most_common():

            print(
                f"    {count:>4}x  "
                f"{short_value(value)}"
            )

    # --------------------------------------------------------
    # Numeric field population
    # --------------------------------------------------------

    print("\nNUMERIC FIELD POPULATION:")
    print("-" * 90)

    for field in [
        "gold_numeric_value",
        "gold_numeric_tolerance_pct",
    ]:

        present = 0
        null = 0
        values = []

        for item in items:

            if field not in item:
                continue

            value = item[field]

            if value is None:
                null += 1
            else:
                present += 1
                values.append(value)

        if present or null:
            print(
                f"  {field:<32} "
                f"populated={present:<4} "
                f"null={null:<4}"
            )

            if values:
                print(
                    f"    values: "
                    f"{values[:15]}"
                    + (" ..." if len(values) > 15 else "")
                )

    # --------------------------------------------------------
    # Gold chunk statistics
    # --------------------------------------------------------

    print("\nGOLD CHUNK STATISTICS:")
    print("-" * 90)

    chunk_counts = []

    for item in items:
        chunks = item.get("gold_chunk_ids")

        if isinstance(chunks, list):
            chunk_counts.append(len(chunks))

    if chunk_counts:
        print(f"  Questions with gold_chunk_ids: {len(chunk_counts)}")
        print(f"  Min chunks: {min(chunk_counts)}")
        print(f"  Max chunks: {max(chunk_counts)}")
        print(
            f"  Average chunks: "
            f"{sum(chunk_counts) / len(chunk_counts):.2f}"
        )
    else:
        print("  No gold_chunk_ids found.")

    # --------------------------------------------------------
    # Answerability
    # --------------------------------------------------------

    print("\nANSWERABILITY:")
    print("-" * 90)

    answerability = Counter(
        item.get("expect_answerable", "<MISSING>")
        for item in items
    )

    for value, count in answerability.items():
        print(f"  {value}: {count}")

    # --------------------------------------------------------
    # Review status
    # --------------------------------------------------------

    print("\nREVIEW STATUS:")
    print("-" * 90)

    review_status = Counter(
        item.get("needs_review", "<MISSING>")
        for item in items
    )

    for value, count in review_status.items():
        print(f"  {value}: {count}")

    # --------------------------------------------------------
    # Representative example
    # --------------------------------------------------------

    print("\nREPRESENTATIVE EXAMPLE:")
    print("-" * 90)

    example = items[0]

    print(
        json.dumps(
            example,
            indent=2,
            ensure_ascii=False
        )
    )


# ============================================================
# GLOBAL FIELD SUMMARY
# ============================================================

print("\n")
print("=" * 90)
print("GLOBAL FIELD SUMMARY")
print("=" * 90)

global_keys = Counter()

for record in records:
    global_keys.update(record.keys())

for key, count in global_keys.most_common():
    print(
        f"  {key:<32} "
        f"{count}/{len(records)} records"
    )


print("\nDONE.")