from findocgpt.verification.conflict_check import find_conflicts


def _c(i, text, year=2021):
    return {"chunk_id": f"1:7:child:000{i}:0000", "parent_chunk_id": f"p{i}",
            "fiscal_year": year, "text": text}


def test_cost_vs_revenue_not_a_conflict():
    a = _c(1, "Cost of energy generation and storage revenue increased by $942 million, "
              "or 48%, in the year ended December 31, 2021 as compared to the year ended "
              "December 31, 2020, primarily due to deployments of Megapack and Powerwall.")
    b = _c(2, "Energy generation and storage revenue increased by $795 million, or 40%, "
              "in the year ended December 31, 2021 as compared to the year ended "
              "December 31, 2020, primarily due to deployments of Megapack and Powerwall.")
    assert find_conflicts([a, b]) == []


def test_subscribers_not_money():
    a = _c(1, "Office Consumer products and cloud services revenue increased $140 million "
              "or 2% driven by Microsoft 365 Consumer subscriber growth during fiscal year.", 2023)
    b = _c(2, "Office Consumer products and cloud services revenue increased 2% and "
              "Microsoft 365 Consumer subscribers increased to 67.0 million during fiscal year.", 2023)
    assert find_conflicts([a, b]) == []


def test_real_number_conflict_still_caught():
    a = _c(1, "Total revenue was $50 billion for the year ended June 30, 2023 driven by "
              "cloud growth and strong enterprise demand.", 2023)
    b = _c(2, "Total revenue was $60 billion for the year ended June 30, 2023 driven by "
              "cloud growth and strong enterprise demand.", 2023)
    out = find_conflicts([a, b])
    assert len(out) == 1 and out[0]["type"] == "number"