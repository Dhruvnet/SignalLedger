import json, os, sys
import psycopg
from dotenv import load_dotenv

load_dotenv()
specs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out_path = sys.argv[2]
rows_out, bad = [], 0
CIK_TO_TICKER = {
    "1318605": "TSLA", "320193": "AAPL", "1067983": "BRK-B",
}

with psycopg.connect(os.environ["POSTGRES_DSN"], connect_timeout=5) as conn:
    for s in specs:
        s["company"] = s.get("company") or CIK_TO_TICKER[str(s["cik"]).lstrip("0")]
        anchors = s.get("anchors") or (
            [{"fy": s["fiscal_year"], "text": s["gold_anchor"]}]
            if s.get("gold_anchor") else []
        )
        ids = []
        for a in anchors:
            hits = conn.execute(
                "SELECT c.chunk_id FROM chunks c "
                "JOIN ingested_filings f ON f.id = c.filing_id "
                "WHERE c.chunk_type='child' AND f.ticker=%s "
                "AND f.fiscal_year=%s AND c.content ILIKE %s "
                "ORDER BY c.chunk_id",
                (s["company"], a["fy"], f"%{a['text']}%"),
            ).fetchall()
            if not hits:
                bad += 1
                print(f"MISSING {s['id']} FY{a['fy']}: {a['text']!r}")
            ids += [h[0] for h in hits]
        rows_out.append({
            "question_id": s["id"],
            "query": s["query"],
            "category": s["category"],
            "ticker": s["company"],
            "company": s["company"],
            "cik": s["cik"],
            "fiscal_years": sorted({a["fy"] for a in anchors}) or [s.get("fiscal_year")],
            "gold_chunk_ids": ids,
            "gold_answer_summary": s.get("summary", ""),
            "concept": s.get("concept"),
            "gold_status": None,
            "gold_numeric_value": s.get("gold_numeric_value"),
            "gold_numeric_tolerance_pct": s.get("tol_pct", 0.5),
            "labeled_by": "you",
            "notes": s.get("notes", ""),
        })

with open(out_path, "w") as f:
    for r in rows_out:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows_out)} rows, {bad} missing anchors -> {out_path}")