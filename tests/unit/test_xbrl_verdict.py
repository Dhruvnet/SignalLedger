from findocgpt.verification.xbrl_verdict import xbrl_claim_verdict, _resolve_xbrl_ref


def test_change_suffix_resolves():
    assert _resolve_xbrl_ref("revenue_change FY2022") == ("revenue", 2022)


def test_shared_chunk_picks_record_by_claim_text():
    nvs = [
        {"concept": "revenue", "fiscal_year": 2022, "status": "VERIFIED",
         "source_chunk_id": "c1", "path_b_value": 81462e6},
        {"concept": "net_income", "fiscal_year": 2022, "status": "VERIFIED",
         "source_chunk_id": "c1", "path_b_value": 12587e6},
    ]
    label, ok = xbrl_claim_verdict(
        "numeric_verified:c1", "Net income for fiscal 2022 was $12,587 million.", nvs)
    assert ok, label