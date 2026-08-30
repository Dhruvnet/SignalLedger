"""
scripts/dump_candidates.py
Dumps FULL untruncated chunk text for candidate golden_qa rows.
"""
from dotenv import load_dotenv
load_dotenv()
from findocgpt.storage.postgres_store import PostgresStore

pg = PostgresStore()

def show(title, sql, params=()):
    print(f"\n===== {title} =====\n")
    with pg._cursor() as cur:
        cur.execute(sql, params)
        for row in cur.fetchall():
            print(f"--- {row['chunk_id']} [{row.get('ticker','?')} FY{row.get('fiscal_year','?')}] {row['section_title']} ---")
            print(row["content"])
            print()

# 1. numeric
show("NUMERIC", """
    SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
    FROM chunks c JOIN ingested_filings f ON f.id = c.filing_id
    WHERE c.chunk_type = 'child' AND c.content ~ '\\$\\s?[0-9]'
    ORDER BY random() LIMIT 10
""")

# 2. cross_year (per year)
with pg._cursor() as cur:
    cur.execute("""SELECT ticker, array_agg(DISTINCT fiscal_year ORDER BY fiscal_year) AS years
                    FROM ingested_filings GROUP BY ticker HAVING COUNT(DISTINCT fiscal_year)>=2""")
    companies = cur.fetchall()
print("\n===== CROSS_YEAR =====\n")
for co in companies:
    for year in co["years"]:
        with pg._cursor() as cur:
            cur.execute("""
                SELECT c.chunk_id, c.section_title, c.content
                FROM chunks c JOIN ingested_filings f ON f.id=c.filing_id
                WHERE f.ticker=%s AND f.fiscal_year=%s AND c.chunk_type='child'
                  AND c.section_title ILIKE ANY(ARRAY['%%Cybersecurity%%','%%Risk Factors%%'])
                ORDER BY random() LIMIT 2
            """, (co["ticker"], year))
            for row in cur.fetchall():
                print(f"--- {row['chunk_id']} [{co['ticker']} FY{year}] {row['section_title']} ---")
                print(row["content"])
                print()

# 3. multi_hop
show("MULTI_HOP", """
    SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
    FROM chunks c JOIN ingested_filings f ON f.id=c.filing_id
    WHERE c.chunk_type='child' AND (c.content ILIKE '%%refer to%%' OR c.content ILIKE '%%see note%%')
    ORDER BY random() LIMIT 8
""")

# 4. general
show("GENERAL", """
    SELECT c.chunk_id, c.section_title, c.content, f.ticker, f.fiscal_year
    FROM chunks c JOIN ingested_filings f ON f.id=c.filing_id
    WHERE c.chunk_type='child'
    ORDER BY random() LIMIT 15
""")