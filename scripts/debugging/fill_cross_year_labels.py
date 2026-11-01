"""
scripts/fill_cross_year_labels.py

Hand-labeled gold references for the 38 cross_year rows of golden_qa.v4.jsonl.
Every number and fact below was read from the gold chunk text in the label
sheet (docs/label_sheet_v5.csv), NOT from any pipeline answer.

Two modes:
  # 1) labels only (4 columns + review_note). Feed straight to apply_labels.py
  python scripts/fill_cross_year_labels.py --labels-only docs/label_sheet_v5_cross_year_labels.csv

  # 2) merge into your full sheet (keeps chunk text, fills the 3 blank columns)
  python scripts/fill_cross_year_labels.py --sheet docs/label_sheet_v5.csv --out docs/label_sheet_v5_filled.csv

Numbers are written as fully expanded raw values with unit "raw", so rows that
mix dollars, percents and counts work with the single-unit sheet format.
Rows with an empty numeric list get only a summary. Those summaries are kept SHORT on purpose:
text_ok() requires 60% of the summary's 5+ letter words to appear in the answer, so a long
summary makes an unfair test. Numeric rows keep a longer summary (used only as judge reference).

Rows with a non-empty REVIEW note have a part of the question whose answer is
NOT visible in the (truncated) gold chunk text. Check them before trusting.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal

SCALE = {"raw": Decimal(1), "pct": Decimal(1), "K": Decimal(10) ** 3,
         "M": Decimal(10) ** 6, "B": Decimal(10) ** 9}

# qid -> (values [(number_as_written, scale)], summary, review_note)
LABELS: dict[str, tuple[list[tuple[str, str]], str, str]] = {
    "g2_151": (
        [("85200", "M"), ("78129", "M"), ("60345", "M"), ("56054", "M")],
        "Services net sales rose from $78,129M (FY2022) to $85,200M (FY2023), up 9%. Services gross margin rose from $56,054M to $60,345M, while the Services gross margin percentage fell from 71.7% to 70.8%.",
        "Percentages (71.7, 70.8) left out of required numbers on purpose; an answer giving margin only as a percent will fail.",
    ),
    "g3_199": (
        [("111.6", "B"), ("22", "pct")],
        "Microsoft Cloud revenue increased 22% to $111.6 billion in fiscal 2023.",
        "Gold chunk has only the FY2023 figure and the growth rate; the FY2022 base is not in it.",
    ),
    "g3_200": (
        [],
        "Fiscal 2022: Activision Blizzard acquisition agreed, expected to close in fiscal 2023 pending regulatory approvals. Fiscal 2023: still pending regulatory approvals; merger agreement extended through October 18, 2023.",
        "",
    ),
    "g3_361": (
        [("1.7", "B"), ("1.9", "B")],
        "Google Cloud swung from an operating loss of $1.9 billion in 2022 to operating income of $1.7 billion in 2023, an improvement of $3.6 billion, driven by higher revenues and lower costs from the server useful-life change, partly offset by higher compensation expense.",
        "",
    ),
    "g4_001": (
        [("394328", "M"), ("383285", "M")],
        "Total net sales were $394,328M in fiscal 2022 and $383,285M in fiscal 2023, a decrease of 3%, or about $11.0 billion.",
        "",
    ),
    "g4_002": (
        [("90.2", "B"), ("76.6", "B")],
        "Apple repurchased 569 million shares for $90.2 billion in fiscal 2022 and 471 million shares for $76.6 billion in fiscal 2023 (excluding excise tax), so repurchases decreased.",
        "",
    ),
    "g4_003": (
        [("74200", "M"), ("72559", "M")],
        "Greater China net sales were $74,200M in fiscal 2022 and $72,559M in fiscal 2023, a decrease of 2% or $1.6 billion; the weaker renminbi accounted for more than the entire decline.",
        "",
    ),
    "g4_004": (
        [("29292", "M"), ("28300", "M")],
        "iPad net sales were $29,292M in fiscal 2022 (down 8%) and $28,300M in fiscal 2023 (down 3%): a decline in both years, smaller in 2023.",
        "",
    ),
    "g4_005": (
        [("78129", "M"), ("85200", "M")],
        "Services net sales were $78,129M in fiscal 2022 (up 14%) and $85,200M in fiscal 2023 (up 9%, or $7.1 billion).",
        "",
    ),
    "g4_006": (
        [("221000", "raw")],
        "At June 30, 2022 Microsoft employed approximately 221,000 people full-time (122,000 in the U.S. and 99,000 internationally). The fiscal 2020 headcount is stated in the FY2020 filing.",
        "REVIEW: FY2020 headcount is NOT visible in the truncated gold chunk text (chunk 1:1:child:0004:0000). Open it, add that number to gold_values.",
    ),
    "g4_007": (
        [("72738", "M"), ("72361", "M")],
        "Net income was $72,738M in fiscal 2022 and $72,361M in fiscal 2023, a slight decrease of $377M (about 0.5%).",
        "",
    ),
    "g4_008": (
        [("45", "pct"), ("29", "pct")],
        "Azure and other cloud services revenue grew 45% in fiscal 2022 and 29% in fiscal 2023, so growth slowed.",
        "Small numbers: a stray 45 or 29 elsewhere in an answer could give a false pass.",
    ),
    "g4_009": (
        [],
        "FY2020: stand-alone selling price estimated from a range of amounts, market conditions and observable inputs. FY2023: stand-alone selling price judgments for distinct performance obligations flagged as a critical audit matter.",
        "",
    ),
    "g4_010": (
        [("189", "M"), ("943", "M")],
        "Fiscal 2020: gaming revenue increased $189 million (2%), driven by Xbox content and services up $943 million (11%) on higher engagement during stay-at-home guidelines, partly offset by Xbox hardware down 31% on lower console volume and price. The fiscal 2023 gaming discussion is in the FY2023 filing.",
        "REVIEW: the FY2023 gaming/Xbox figures are cut off in the gold chunk text (chunk 11:7:child:0001:0002). Add them to gold_values.",
    ),
    "g4_011": (
        [("17576", "M"), ("16398", "M"), ("12696", "M")],
        "Cash and cash equivalents were $17,576M (plus $131M of short-term marketable securities) at Dec 31, 2021, versus $16,398M of cash and cash equivalents plus $12,696M of short-term investments (total $29,094M) at Dec 31, 2023.",
        "Answers that give only totals (e.g. 29,094) and not the components will fail; adjust if you prefer totals.",
    ),
    "g4_012": (
        [("14.72", "raw")],
        "In 2023 Tesla deployed 14.72 GWh of energy storage products and 223 megawatts of solar energy systems. For 2022 the filing attributes higher cost of energy generation and storage revenue to increases in energy storage deployments of Megapack and Powerwall.",
        "REVIEW: the 2022 deployment figure (GWh) is not visible in the gold chunk text. Add it to gold_values.",
    ),
    "g4_013": (
        [],
        "Both filings warn unforeseen vehicle reliability issues, especially Model 3 and Model Y, could overburden servicing capacity and parts inventory; fiscal 2021 also covers warranty reserve estimates.",
        "",
    ),
    "g4_014": (
        [],
        "Alphabet describes heavy Google Cloud investment amid competitors and uncertain profitability, and says AI products and services could create regulatory action and legal liability.",
        "REVIEW: all gold chunks are from one filing (id 21). The question compares two fiscal years, so the gold set may be missing the other year's chunk.",
    ),
    "g4_015": (
        [("44.6", "raw")],
        "Fiscal 2022: Meta's advertising revenue was adversely affected by reduced marketer spending from limits on ad targeting and measurement (regulation such as GDPR, ePrivacy and CPRA, and Apple iOS changes); ad impressions rose 18% while the average price per ad fell 16%. Fiscal 2023: worldwide annual ARPU was $44.60, up 13% from 2022.",
        "",
    ),
    "g4_016": (
        [("16120", "M")],
        "Fiscal 2022 (December 2022): Family daily active people were 2.96 billion (up 5%) and monthly active people 3.74 billion (up 4%); ad impressions rose 18% and average price per ad fell 16%. Fiscal 2023: Reality Labs loss from operations was $16,120M, up 18% ($2.40 billion) from $13,717M in 2022.",
        "",
    ),
    "g4_017": (
        [("3859", "M")],
        "Fiscal 2022: industry-wide component shortages and supply constraints hurt results, lowering product gross margin by 2.1 points on higher supply-constraint costs, with some easing late in the year. Fiscal 2023: End-to-End Security revenue was $3,859M, up from $3,699M in fiscal 2022.",
        "",
    ),
    "g4_018": (
        [("51557", "M"), ("34868", "M")],
        "Total revenue was $51,557M in fiscal 2022. Total remaining performance obligations at July 29, 2023 (fiscal 2023 year-end) were $34,868M, up from $31,539M.",
        "",
    ),
    "g4_019": (
        [],
        "Fiscal 2022: Automotive, Mobility and Ford Credit segments, new five-segment model (Ford Blue, Model e, Pro, Next, Credit) from January 2023. Fiscal 2023: Ford+ plan transformation needs cohesive business model, investment, capital discipline.",
        "",
    ),
    "g4_020": (
        [],
        "Fiscal 2022: loss of government incentives could harm results; Inflation Reduction Act credits matter. Fiscal 2023: electric vehicle growth depends on lithium, cobalt, nickel, graphite, manganese supply and offtake agreements.",
        "",
    ),
    "g4_021": (
        [("11", "B"), ("13", "B"), ("10", "B")],
        "Fiscal 2022: GM expected capital spending and battery cell joint-venture investments of about $11.0 billion to $13.0 billion per year through 2025, under a capital allocation program targeting 20% or higher ROIC-adjusted growth, an $18.0 billion average automotive cash balance, then returning cash to shareholders. Fiscal 2023: the board added $10.0 billion to repurchase capacity (aggregate $11.4 billion) and approved a $10.0 billion accelerated share repurchase; on Dec 1, 2023 GM advanced $10.0 billion and received about 215 million shares valued at $6.8 billion.",
        "",
    ),
    "g4_022": (
        [("0.8", "B"), ("1.1", "B")],
        "2022 filing: the Chevrolet Bolt EV recall for battery fire risk was expanded to all 2017-2022 Bolt EV and EUV models, with warranty accruals of $812M and $1.2 billion in 2021 largely offset by a $1.9 billion receivable from LG. 2023: the UAW strike began Sept 15, 2023, stopping some vehicle production and parts distribution, with an estimated unfavorable impact of about $0.8 billion on net income attributable to stockholders and $1.1 billion on GMNA EBIT-adjusted; a new labor agreement was ratified Nov 16, 2023.",
        "Required numbers cover only the strike; the Bolt side is checked by the judge via the summary.",
    ),
    "g4_023": (
        [("1.36", "B")],
        "Fiscal 2022: NVIDIA and SoftBank terminated the Arm share purchase agreement on Feb 8, 2022 because of significant regulatory challenges; NVIDIA expected a $1.36 billion charge writing off the prepayment. Fiscal 2023: new U.S. government license requirements affect exports of A100 and H100 chips and related systems to China (including Hong Kong and Macau) and Russia, requiring NVIDIA to transition certain operations out of China; it offered alternative A800 products.",
        "",
    ),
    "g4_024": (
        [("2.17", "B")],
        "Fiscal 2022: NVIDIA said it was difficult to estimate the impact of cryptocurrency mining on demand and introduced LHR GeForce GPUs and CMP products to steer GeForce toward gamers. Fiscal 2023: inventory provisions for excess inventory and purchase obligations totaled $2.17 billion.",
        "",
    ),
    "g4_025": (
        [("2.3", "M"), ("2.1", "M")],
        "Walmart employed more than 2.3 million associates worldwide at the end of fiscal 2021 (1.6 million in the U.S., 0.7 million international) and approximately 2.1 million at the end of fiscal 2023 (1.6 million U.S., 0.5 million international), a decrease.",
        "Question text says fiscal 2021 to fiscal 2023 while the golden row lists years 2021 and 2022; verify the row's fiscal_years.",
    ),
    "g4_026": (
        [("2.3", "M"), ("2.1", "M")],
        "Walmart employed approximately 2.3 million associates worldwide at the end of fiscal 2022 (1.7 million in the U.S., 0.6 million international) and approximately 2.1 million at the end of fiscal 2023 (1.6 million U.S., 0.5 million international), a decrease.",
        "",
    ),
    "g4_027": (
        [("1.3", "raw"), ("2.2", "raw")],
        "Sam's Club eCommerce sales contributed approximately 2.2% to comparable sales in fiscal 2021 and approximately 1.3% in fiscal 2022.",
        "Small decimals: a stray 1.3 or 2.2 elsewhere in an answer could give a false pass.",
    ),
    "g4_028": (
        [("3.3", "B")],
        "Fiscal 2022 filing: the opioid MDL (over 2,150 cases as of March 4, 2022) had a Nov 23, 2021 jury finding of liability against defendants including Walmart, an abatement phase set for May 10, 2022, plus a DOJ civil complaint, securities class actions and derivative suits. Fiscal 2023 filing: a Settlement Framework with states and tribes, $3.3 billion of opioid-related legal settlement charges, an Aug 17, 2022 abatement judgment of about $0.7 billion over fifteen years under appeal to the Sixth Circuit, and no accrual for opioid matters outside the settlement.",
        "",
    ),
    "g4_029": (
        [("20", "B"), ("1", "B")],
        "Fiscal 2022: Adobe agreed on Sept 15, 2022 to acquire Figma for about $20 billion (half cash, half stock), with a $1 billion reverse termination fee if regulatory clearance failed, and expected to close in 2023. Fiscal 2023: Adobe and Figma mutually terminated the merger on Dec 17, 2023, and Adobe paid Figma a $1 billion termination fee on Dec 20, 2023.",
        "",
    ),
    "g4_030": (
        [("1525000", "raw"), ("611", "raw")],
        "As of Dec 31, 2022 Amazon operated 611 physical stores in North America and 32 internationally (about 22.9 million leased and 0.7 million owned square feet of store space in North America). As of Dec 31, 2023 it employed approximately 1,525,000 full-time and part-time employees.",
        "Answers that give only a combined 643 stores or only square footage will fail the 611 check.",
    ),
    "g4_031": (
        [("80096", "M"), ("22841", "M"), ("84946", "M")],
        "2022: AWS net sales were $80,096M (up 29%) and AWS operating income was $22,841M. 2023: net cash provided by operating activities was $84,946M.",
        "",
    ),
    "g4_032": (
        [("6653858", "K")],
        "Consolidated net sales were $6,653,858 thousand (about $6.65 billion) in fiscal 2023, up from $6,200,957 thousand in 2022. The gold chunk for bottle/can net pricing only defines the term (invoice price less promotional allowances).",
        "REVIEW: the 2022 bottle/can net pricing figure is NOT in the gold chunk (it only defines the term). Find the real chunk, fix gold_chunk_ids, add the number.",
    ),
    "g4_033": (
        [("141700", "raw"), ("131900", "raw")],
        "Johnson & Johnson had approximately 141,700 employees worldwide in fiscal 2022 and approximately 131,900 in fiscal 2023, a decrease.",
        "",
    ),
    "g4_034": (
        [("28.2", "B"), ("5.9", "B"), ("95", "raw")],
        "Fiscal 2022: Oracle agreed on Dec 20, 2021 to acquire Cerner and commenced a tender offer at $95.00 per share in cash on Jan 19, 2022; the acquisition completed June 8, 2022, after the May 31, 2022 year-end. Fiscal 2023: Cerner contributed $5.9 billion to total revenues; the total purchase price was $28.2 billion, with goodwill of $18,618M and intangible assets of $11,972M, and $1.6 billion of assumed senior notes were repaid.",
        "",
    ),
}


def expand(values: list[tuple[str, str]]) -> str:
    out = []
    for num, scale in values:
        v = Decimal(num) * SCALE[scale]
        out.append(str(int(v)) if v == v.to_integral_value() else format(v.normalize(), "f"))
    return ";".join(out)


def labels_rows() -> list[dict]:
    rows = []
    for qid, (vals, summary, note) in LABELS.items():
        rows.append({
            "question_id": qid,
            "gold_values": expand(vals),
            "unit": "raw" if vals else "",
            "gold_answer_summary": summary,
            "review_note": note,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-only", metavar="OUT_CSV")
    ap.add_argument("--sheet", help="your full label sheet to fill in")
    ap.add_argument("--out", help="output path for --sheet mode")
    ap.add_argument("--overwrite", action="store_true", help="replace non-empty cells too")
    args = ap.parse_args()

    rows = labels_rows()
    if args.labels_only:
        with open(args.labels_only, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} labels -> {args.labels_only}")
        return 0

    if not (args.sheet and args.out):
        ap.error("use --labels-only OUT, or --sheet IN --out OUT")
    by_id = {r["question_id"]: r for r in rows}
    with open(args.sheet, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        sheet = list(rd)
    if "review_note" not in fields:
        fields.append("review_note")
    filled = 0
    for r in sheet:
        lab = by_id.get(r["question_id"].strip())
        if not lab:
            continue
        for col in ("gold_values", "unit", "gold_answer_summary"):
            if args.overwrite or not (r.get(col) or "").strip():
                r[col] = lab[col]
        r["review_note"] = lab["review_note"]
        filled += 1
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sheet)
    print(f"filled {filled} of {len(sheet)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())