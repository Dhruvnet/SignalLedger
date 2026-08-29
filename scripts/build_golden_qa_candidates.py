"""
scripts/build_golden_qa_candidates.py

Helps fill out data/eval_sets/golden_qa.jsonl toward DESIGN.md §9.2's
100-150 question target, stratified across the 9 query_type categories --
plain random sampling (sample_chunks.py) doesn't guarantee you get enough
cross_year pairs, numeric-looking chunks, etc.

This does NOT write golden_qa.jsonl for you. It prints grouped candidates
with enough context to write the query + gold_answer_summary yourself.
"filing has 2 years", "chunk looks numeric" etc are heuristics to point you
at good candidates faster, not a labeling shortcut.

Usage:
    python scripts/build_golden_qa_candidates.py --category cross_year
    python scripts/build_golden_qa_candidates.py --category numeric --n 15
    python scripts/build_golden_qa_candidates.py --category cross_company
    python scripts/build_golden_qa_candidates.py --list-categories
"""

from __future__ import annotations

import argparse
import re

from dotenv import load_dotenv

load_dotenv()

from findocgpt.storage.postgres_store import PostgresStore

_NUMERIC_RE = re.compile(r"\$\s?[\d,]+(\.\d+)?\s?(million|billion|thousand)?", re.IGNORECASE)

CATEGORIES = [
    "exact_lexical",
    "semantic_paraphrase",
    "cross_year",
    "cross_company",
    "multi_hop",
    "numeric_clean",
    "numeric_conflicting",
    "unanswerable",
    "injection_adversarial",
    "ambiguous_company",
]


def _print_rows(rows, preview_chars: int = 160) -> None:
    for i, row in enumerate(rows, start=1):
        preview = " ".join(row["content"].split())[:preview_chars]
        print(f"{i:>3}. {row['chunk_id']}  [{row.get('ticker','?')} FY{row.get('fiscal_year','?')}]  {row['section_title']}")
        print(f"     {preview}...")
        print()


def cross_year(pg: PostgresStore, n: int) -> None:
    """Companies with 2+ ingested fiscal years -- needed for drift/cross_year
    questions. Prints one section per company-year pair so you can hand-pick
    a matching Item 1A/1C section across both years."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT ticker, array_agg(DISTINCT fiscal_year ORDER BY fiscal_year) AS years
            FROM ingested_filings
            GROUP BY ticker
            HAVING COUNT(DISTINCT fiscal_year) >= 2
            """
        )
        multi_year = cur.fetchall()

    if not multi_year:
        print("No company has 2+ ingested fiscal years yet -- cross_year questions need this. Ingest another year first.")
        return

    for company in multi_year:
        print(f"=== {company['ticker']}: years {company['years']} ===")
        with pg._cursor() as cur:
            cur.execute(
                """
                SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
                FROM chunks c
                JOIN ingested_filings f ON f.id = c.filing_id
                WHERE f.ticker = %s AND c.chunk_type = 'child'
                  AND c.section_title ILIKE ANY(ARRAY['%%Risk Factors%%', '%%Cybersecurity%%'])
                ORDER BY f.fiscal_year, random()
                LIMIT %s
                """,
                (company["ticker"], n),
            )
            rows = cur.fetchall()
        _print_rows(rows)


def cross_company(pg: PostgresStore, n: int) -> None:
    """Same section/topic across different companies -- for cross_company
    comparison questions."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f ON f.id = c.filing_id
            WHERE c.chunk_type = 'child' AND c.section_title ILIKE '%%Risk Factors%%'
            ORDER BY f.ticker, random()
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    _print_rows(rows)


def numeric(pg: PostgresStore, n: int) -> None:
    """Chunks containing dollar figures -- candidates for numeric_clean /
    numeric_conflicting rows. You still need to manually cross-check the
    figure against XBRL companyfacts to know if it's clean or conflicting."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f ON f.id = c.filing_id
            WHERE c.chunk_type = 'child' AND c.content ~ '\\$\\s?[0-9]'
            ORDER BY random()
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    _print_rows(rows)


def multi_hop(pg: PostgresStore, n: int) -> None:
    """MD&A and Notes-to-Financials sections tend to reference other
    sections ('see Note 8', 'refer to Item 7A') -- good multi_hop seeds."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f ON f.id = c.filing_id
            WHERE c.chunk_type = 'child'
              AND (c.content ILIKE '%%refer to%%' OR c.content ILIKE '%%see note%%' OR c.content ILIKE '%%discussed in%%')
            ORDER BY random()
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    _print_rows(rows)


def generic(pg: PostgresStore, n: int) -> None:
    """Fallback: plain random sample, same as sample_chunks.py. Use for
    exact_lexical / semantic_paraphrase / ambiguous_company -- these don't
    need special SQL targeting, just distinctive content (see notes from
    earlier batches on what makes a good label)."""
    with pg._cursor() as cur:
        cur.execute(
            """
            SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
            FROM chunks c
            JOIN ingested_filings f ON f.id = c.filing_id
            WHERE c.chunk_type = 'child'
            ORDER BY random()
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    _print_rows(rows)


DISPATCH = {
    "cross_year": cross_year,
    "cross_company": cross_company,
    "numeric_clean": numeric,
    "numeric_conflicting": numeric,
    "multi_hop": multi_hop,
    "exact_lexical": generic,
    "semantic_paraphrase": generic,
    "ambiguous_company": generic,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--list-categories", action="store_true")
    args = parser.parse_args()

    if args.list_categories or not args.category:
        print("Categories (DESIGN.md §9.2):")
        for c in CATEGORIES:
            note = "" if c in DISPATCH else "  (no SQL helper -- unanswerable & injection_adversarial are hand-authored, not pulled from the corpus)"
            print(f"  {c}{note}")
        return

    if args.category not in DISPATCH:
        print(
            f"'{args.category}' has no corpus-pull helper -- unanswerable questions "
            "(ask about something not in the filings) and injection_adversarial "
            "(reuse data/eval_sets/injection_corpus.jsonl from Batch 10) are written "
            "by hand, not sampled."
        )
        return

    with PostgresStore() as pg:
        DISPATCH[args.category](pg, args.n)


if __name__ == "__main__":
    main()