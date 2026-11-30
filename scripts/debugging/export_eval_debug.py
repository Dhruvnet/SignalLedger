import json
from pathlib import Path
from collections import Counter

SOURCE = Path("docs/e2e_results_v6.jsonl")
OUTPUT = Path("docs/eval_debug_compact.txt")

FIELDS = [
    "question_id",
    "category",
    "company",
    "split",
    "gradable",
    "query",
    "answered",
    "verified",
    "gold_in_evid",
    "gold_evid_coverage",
    "cite_hit",
    "cite_coverage",
    "answer_ok",
    "strict_pass",
    "failure_stage",
    "gold_chunk_ids",
    "evidence_chunk_ids",
    "citations",
    "unverified_markers",
    "partial_result",
    "partial_result_reason",
    "error",
    "error_type",
    "gold_answer_summary",
    "answer",
    "judge",
    "verification_report",
    "numeric_verifications",
    "conflicts",
    "secs",
]

rows = []

with SOURCE.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        record = json.loads(line)

        # Keep failed records only
        if record.get("strict_pass") is True:
            continue

        compact = {
            key: record[key]
            for key in FIELDS
            if key in record
        }

        rows.append(compact)

OUTPUT.write_text(
    "\n\n" + ("\n\n" + "=" * 90 + "\n\n").join(
        json.dumps(row, indent=2, ensure_ascii=False)
        for row in rows
    ),
    encoding="utf-8",
)

print(f"Total failed records: {len(rows)}")
print(f"Saved to: {OUTPUT}")

print("\nFailure breakdown:")
for stage, count in Counter(
    row.get("failure_stage", "unknown") for row in rows
).most_common():
    print(f"{stage}: {count}")
