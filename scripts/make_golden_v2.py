import json, re
from dotenv import load_dotenv
load_dotenv()
from findocgpt.storage.postgres_store import PostgresStore

F = {
    1: ("MSFT", "0000789019", 2020), 5: ("TSLA", "0001318605", 2021),
    7: ("TSLA", "0001318605", 2022), 9: ("MSFT", "0000789019", 2022),
    11: ("MSFT", "0000789019", 2023), 13: ("TSLA", "0001318605", 2023),
    15: ("AAPL", "0000320193", 2023), 17: ("AAPL", "0000320193", 2022),
}
CAT = {"L": "exact_lexical", "P": "semantic_paraphrase", "N": "numeric_clean"}

# (chunk_id, kind, question, answer, evidence_quote, numeric_value_usd, concept)
R = [
("1:8:child:0001:0001","L","In Microsoft's fiscal year 2020 10-K, how does Microsoft determine the SSP when a product or service is not sold separately?","Uses information that may include market conditions and other observable inputs","we determine the SSP using information that may include market conditions and other observable inputs",None,None),
("1:8:child:0002:0003","L","On what date each year does Microsoft test goodwill for impairment in its fiscal year 2020 10-K?","May 1","on an annual basis (May 1 for us)",None,None),
("1:8:child:0002:0003","P","Over how many years does Microsoft amortize its intangible assets in fiscal year 2020?","One to 20 years","ranging from one to 20 years",None,None),
("1:8:child:0004:0003","N","What impairment charge did Microsoft record in fiscal year 2020 after closing its Microsoft Store physical locations?","$186 million","we recorded an impairment charge of $186 million to Property and Equipment",186000000,"unsupported"),
("1:8:child:0004:0003","N","What was the size of Microsoft's GitHub acquisition described in its fiscal year 2020 10-K?","$7.5 billion stock transaction","in a $7.5 billion stock transaction",7500000000,"unsupported"),
("1:1:child:0001:0000","N","How much is Microsoft investing in new climate technologies over four years under its January 2020 sustainability strategy (fiscal year 2020)?","$1 billion","we are investing $1 billion over the next four years in new technologies",1000000000,"unsupported"),
("5:8:child:0007:0000","N","What net foreign currency transaction gain did Tesla record for the year ended December 31, 2021?","$97 million","we recorded a net foreign currency transaction gain of $97 million",97000000,"unsupported"),
("5:8:child:0007:0000","L","In Tesla's fiscal year 2021 10-K, for what periods does Tesla typically provide a warranty on energy generation and storage systems?","10 to 25 years","periods typically between 10 to 25 years",None,None),
("5:8:child:0006:0003","P","How does Tesla treat interest expense on debt while it is constructing significant capital assets (fiscal year 2021)?","It is capitalized during the period of significant construction","Interest expense on outstanding debt is capitalized during the period of significant capital asset construction",None,None),
("5:1A:child:0001:0002","P","Which raw materials does Tesla say affect the cost of battery cells in its fiscal year 2021 risk factors?","Lithium, nickel, cobalt and other metals","raw materials such as lithium, nickel, cobalt and/or other metals",None,None),
("5:8:child:0011:0000","N","How much aggregate principal of debt did Tesla's subsidiaries issue in the 2016 cash equity financing deals (fiscal year 2021 10-K)?","$502 million","our subsidiaries issued $502 million in aggregate principal amount of debt",502000000,"unsupported"),
("5:1A:child:0004:0004","P","What might Tesla be required to pay if found to have infringed third-party intellectual property, per its fiscal year 2021 10-K?","Substantial damages and/or license royalties","to pay substantial damages and/or license royalties",None,None),
("7:1A:child:0002:0003","L","In Tesla's fiscal year 2022 10-K, are its key employees bound by employment agreements for a specific term?","No, none is bound by an employment agreement for any specific term","None of our key employees is bound by an employment agreement for any specific term",None,None),
("7:8:child:0005:0001","L","What original maturity does Tesla require for investments to count as cash equivalents in fiscal year 2022?","Three months or less","All highly liquid investments with an original maturity of three months or less at the date of purchase are considered cash equivalents",None,None),
("7:8:child:0011:0000","N","How many shares were reserved and available for issuance under Tesla's 2019 Plan as of December 31, 2022?","148.0 million shares","148.0 million shares were reserved and available for issuance under the 2019 Plan",148000000,"unsupported"),
("7:8:child:0005:0002","P","How long can payments from financing partners take to clear, affecting Tesla's accounts receivable in fiscal year 2022?","Up to approximately two weeks","which can take up to approximately two weeks based on the contractual payment terms",None,None),
("7:8:child:0014:0002","N","What were the total assets of Tesla's consolidated variable interest entities as of December 31, 2022?","$4,828 million","Total assets | $4,828 | $5,054",4828000000,"unsupported"),
("9:7:child:0004:0000","L","What likelihood threshold does Microsoft use to measure the tax benefit of an uncertain tax position in its fiscal year 2022 10-K?","Greater than 50% likelihood of being realized","greater than 50% likelihood of being realized upon ultimate settlement",None,None),
("9:1:child:0004:0001","P","In Microsoft's fiscal year 2022 10-K, which engineering group focuses on cloud platform and application security, identity and network access?","Security, Compliance, Identity, and Management","focuses on cloud platform and application security, identity and network access",None,None),
("9:1:child:0005:0000","L","In Microsoft's fiscal year 2022 10-K, which agreement is designed for small and medium organizations to subscribe to cloud services via the web?","Microsoft Online Subscription Agreement","A Microsoft Online Subscription Agreement is designed for small and medium organizations",None,None),
("9:1A:child:0000:0001","P","What does Microsoft say it must do to compete with platforms that have large content and application marketplaces (fiscal year 2022)?","Successfully enlist developers to write applications for its platform","we must successfully enlist developers to write applications for our platform",None,None),
("11:8:child:0008:0003","L","In Microsoft's fiscal year 2023 audit discussion of revenue recognition, which stand-alone pricing judgment is listed for performance obligations?","Determination of stand-alone selling prices for each distinct performance obligation","Determination of stand-alone selling prices for each distinct performance obligation",None,None),
("11:8:child:0001:0003","L","In Microsoft's fiscal year 2023 10-K, what OEM-related costs are included in cost of revenue?","Costs to include software on PCs sold by original equipment manufacturers","costs incurred to include software on PCs sold by original equipment manufacturers",None,None),
("11:8:child:0000:0003","N","What was Microsoft's net income for the year ended June 30, 2023 in its stockholders' equity statement?","$72,361 million","Net income | 72,361 | 72,738 | 61,271",72361000000,"net_income"),
("11:8:child:0000:0003","N","What was Microsoft's stock-based compensation expense in fiscal year 2023?","$9,611 million","Stock-based compensation expense | 9,611 | 7,502 | 6,118",9611000000,"unsupported"),
("11:8:child:0004:0002","N","How much goodwill did Microsoft allocate in the Nuance purchase price (fiscal year 2023 10-K)?","$16,326 million","Goodwill (a) | $16,326",16326000000,"unsupported"),
("11:8:child:0007:0000","N","How much of Microsoft's $60.0 billion share repurchase program remained as of June 30, 2023?","$22.3 billion","As of June 30, 2023, $22.3 billion remained of this $60.0 billion share repurchase program",22300000000,"unsupported"),
("13:1A:child:0001:0003","P","In Tesla's fiscal year 2023 risk factors, what limitation does Tesla cite when evaluating long-term quality and reliability of its products?","A limited frame of reference","we currently have a limited frame of reference by which to evaluate certain aspects of their long-term quality",None,None),
("13:8:child:0008:0000","N","What were Tesla's solar energy systems, net, as of December 31, 2023?","$5,229 million","Solar energy systems, net (2) | $5,229 | $5,489",5229000000,"unsupported"),
("13:1:child:0001:0000","P","Through which channels does Tesla market and sell its solar and energy storage products (fiscal year 2023)?","Website, stores and galleries, and channel partners","through our website, stores and galleries, as well as through our network of channel partners",None,None),
("13:8:child:0011:0002","N","How much of Tesla's unrecognized tax benefits would affect its effective tax rate if recognized, as of December 31, 2023?","$901 million","Unrecognized tax benefits of $901 million, if recognized, would affect our effective tax rate",901000000,"unsupported"),
("13:8:child:0011:0002","L","For which years is Tesla currently under IRS examination, per its fiscal year 2023 10-K?","2015 to 2018","for the years 2015 to 2018",None,None),
("13:1:child:0000:0002","L","What robotic humanoid product is Tesla developing, per its fiscal year 2023 10-K?","Optimus","such as through Optimus, a robotic humanoid in development",None,None),
("15:8:child:0004:0000","N","How much did Apple pay to taxing authorities for employees' tax obligations on vested RSUs in 2023?","$5.6 billion","$5.6 billion, $6.4 billion and $6.8 billion in 2023, 2022 and 2021",5600000000,"unsupported"),
("15:8:child:0004:0000","N","What was Apple's share-based compensation expense in 2023?","$10,833 million","Share-based compensation expense | $10,833 | $9,038 | $7,906",10833000000,"unsupported"),
("15:1:child:0001:0000","L","Where does Apple say its SEC reports are available free of charge in its fiscal year 2023 10-K?","investor.apple.com/investor-relations/sec-filings/default.aspx","investor.apple.com/investor-relations/sec-filings/default.aspx",None,None),
("15:7:child:0000:0002","N","What were Apple's iPhone net sales in fiscal year 2023?","$200,583 million","iPhone (1) | $200,583 | (2)% | $205,489",200583000000,"unsupported"),
("15:7:child:0000:0002","N","What were Apple's Services net sales in fiscal year 2023?","$85,200 million","Services (2) | 85,200 | 9% | 78,129",85200000000,"unsupported"),
("15:1A:child:0004:0002","P","Which derivative instruments does Apple use to hedge foreign exchange exposure (fiscal year 2023)?","Foreign currency forward and option contracts","such as foreign currency forward and option contracts",None,None),
("15:1A:child:0002:0001","P","Why can Apple's own digital content be costly to produce, per its fiscal year 2023 risk factors?","Intense and increasing competition for talent, content and subscribers","due to intense and increasing competition for talent, content and subscribers",None,None),
("17:1:child:0000:0000","L","When does Apple's fiscal year end, per its fiscal year 2022 10-K?","The last Saturday of September","the 52- or 53-week period that ends on the last Saturday of September",None,None),
("17:8:child:0005:0002","L","As of what date did the auditors assess Apple's internal control over financial reporting in the fiscal year 2022 10-K?","September 24, 2022","internal control over financial reporting as of September 24, 2022",None,None),
("17:8:child:0000:0001","N","What was Apple's net income for fiscal year 2022?","$99,803 million","Net income | $99,803 | $94,680 | $57,411",99803000000,"net_income"),
("17:8:child:0000:0001","N","What was Apple's total comprehensive income for fiscal year 2022?","$88,531 million","Total comprehensive income | $88,531 | $95,249 | $57,453",88531000000,"unsupported"),
("17:8:child:0002:0002","N","How much commercial paper did Apple hold in its fiscal year 2022 investment table at cost?","$2,639 million","Commercial paper | 2,639",2639000000,"unsupported"),
]


def norm(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


rows, bad = [], 0
with PostgresStore() as pg:
    recs = pg.get_chunks_by_ids([r[0] for r in R])
    for cid, kind, q, ans, ev, val, concept in R:
        rec = recs.get(cid)
        fid = int(cid.split(":")[0])
        if rec is None:
            print("MISSING chunk:", cid); bad += 1; continue
        if norm(ev) not in norm(rec.content):
            print("QUOTE NOT FOUND:", cid, "|", ev[:70]); bad += 1; continue
        t, cik, fy = F[fid]
        row = {
            "question_id": f"g2_{len(rows) + 1:03d}", "query": q, "category": CAT[kind],
            "company": t, "cik": cik, "fiscal_years": [fy], "gold_chunk_ids": [cid],
            "gold_answer_summary": ans, "gold_numeric_value": val,
            "gold_numeric_tolerance_pct": 1.0 if val else None,
            "labeled_by": "claude_manual_evidence_verified", "needs_review": False, "notes": ev,
        }
        if kind == "N":
            row["concept"] = concept
        rows.append(row)

with open("data/eval_sets/golden_qa.v2.jsonl", "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} rows, {bad} rejected")
