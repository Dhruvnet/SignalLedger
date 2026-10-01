from findocgpt.eval.e2e_scoring import *

def test_behavior():
    assert observed_behavior({"status":"ERROR","answer":None})=="error"
    assert observed_behavior({"answer":"Not found in the provided filings.","citations":[]})=="abstain"
    assert observed_behavior({"answer":None,"partial_result":True})=="gave_up"
    assert observed_behavior({"answer":"Rev $1 [chunk_id: 1:1A:child:0001:0000]","citations":["x"]})=="answer"
    assert score_behavior("abstain","gave_up")=="gave_up"   # not credited
    assert score_behavior("abstain","answer")=="hallucinated_answer"
    assert score_behavior("answer","abstain")=="false_abstain"
    assert score_behavior("unspecified","answer") is None
    assert expected_behavior({"category":"cross_company"})=="unspecified"

def test_abstention_summary():
    rows=[{"behavior_score":s} for s in ["correct_abstain","hallucinated_answer","false_abstain","answered","gave_up"]]
    s=abstention_summary(rows)
    assert s["abstain_recall"]==0.5 and s["abstain_precision"]==0.5

def test_retrieval_parent_level():
    g=["5:1A:child:0004:0000","5:7:child:0002:0000"]
    r=retrieval_scores(g,["5:1A:child:0004:0003"],[])
    assert r["gold_cov_evidence"]==0.5 and r["gold_all_in_evidence"] is False
    assert r["gold_cov_cited"]==0.0
    assert retrieval_scores([],[],[])["gold_cov_evidence"] is None

def test_numeric():
    assert numeric_match("Net sales were $383.3 billion [chunk_id: 4:7:child:0001:0000].",383285e6,1.0)
    assert numeric_match("Net sales were $383,285 million.",383285e6,1.0)
    assert numeric_match("Net sales 383,285",383285e6,1.0)          # bare, comma
    assert not numeric_match("Net sales were $300 billion.",383285e6,1.0)
    assert not numeric_match("In fiscal 2023 it grew.",383285e6,1.0) # year ignored
    assert numeric_match("x",None,None) is None

def test_stats():
    assert percentile([1,2,3,4,5],50)==3 and percentile([],50) is None
    lo,hi=wilson_interval(0,13); assert lo==0.0 and 0.2<hi<0.3
    s=slice_rates([{"c":"a","ok":True},{"c":"a","ok":False},{"c":"b","ok":None}],"c","ok")
    assert s["a"]["n"]==2 and "b" not in s

def test_stamps_and_judge():
    a={"code_hash":"1","config_hash":"2","golden_hash":"3","corpus":{},"models":{}}
    assert stamps_match(a,{**a,"git_sha":"zzz"}) and not stamps_match(a,{**a,"code_hash":"9"})
    ok=judge_correctness(lambda s,u:'noise {"verdict":"partial","reason":"r"}',"q","ref","a")
    assert ok["verdict"]=="partial"
    assert judge_correctness(lambda s,u:"garbage","q","r","a")["verdict"]=="judge_error"