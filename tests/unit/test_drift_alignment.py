from _drift_helpers import bow, ch
from findocgpt.agents.drift_alignment import AlignConfig, detect_drift, units_by_item

CFG = AlignConfig(match_threshold=0.6, absorb_threshold=0.88, pair_overlap=0.25,
                  absorb_overlap=0.5, unchanged_ratio=0.93)


def ch(cid, text, item="1A", year=2022):
    return {"chunk_id": cid, "text": text, "item_key": item, "fiscal_year": year}


def test_sentence_cut_by_chunk_boundary_is_rebuilt_and_cites_both_chunks():
    chunks = [
        ch("1:1A:child:0000:0000", "Our business faces many risks that could harm results. Supply chain delays may"),
        ch("1:1A:child:0000:0001", "affect our ability to deliver vehicles on time. Another sentence here about competition and pricing pressure."),
    ]
    units = units_by_item(chunks)["1A"]
    assert len(units) == 3
    assert "may affect our ability" in units[1].text
    assert units[1].chunk_ids == ("1:1A:child:0000:0000", "1:1A:child:0000:0001")


def test_abbreviation_does_not_split_a_sentence():
    chunks = [ch("1:1A:child:0000:0000", "We sell vehicles in the U.S. Government agencies regulate vehicle safety standards closely.")]
    assert len(units_by_item(chunks)["1A"]) == 1


def test_page_wrap_and_noise_lines_do_not_make_fragments():
    chunks = [ch("1:1A:child:0000:0000", "Our supply chain depends on\nTable of Contents\n123\nsingle suppliers for key components worldwide.")]
    units = units_by_item(chunks)["1A"]
    assert [u.text for u in units] == ["Our supply chain depends on single suppliers for key components worldwide."]


def test_new_removed_changed_and_unchanged():
    p1 = "Our vehicles may contain defects that could lead to recalls and warranty expenses."
    p2 = "The company relies on a single supplier for battery cells in several regions."
    p3 = "Competition from other manufacturers could reduce our market share and pricing power significantly."
    c3 = "Competition from established manufacturers could reduce our market share and pricing power materially in future years."
    c4 = "Regulators opened an investigation into driver assistance marketing claims recently."
    prior = [ch("1:1A:child:0000:0000", f"{p1} {p2} {p3}")]
    current = [ch("2:1A:child:0000:0000", f"{p1} {c3} {c4}", year=2023)]
    det = detect_drift(prior, current, bow, CFG)
    assert det.coverage["unchanged"] == 1
    assert sorted(b.category for b in det.blocks) == ["changed", "new", "removed"]


def test_near_duplicate_prior_sentence_is_absorbed_not_removed():
    x = "Our operating results may fluctuate significantly from quarter to quarter and year to year."
    x2 = x.replace("significantly", "materially")
    prior = [ch("1:1A:child:0000:0000", f"{x2} {x}")]
    current = [ch("2:1A:child:0000:0000", x, year=2023)]
    det = detect_drift(prior, current, bow, CFG)
    assert det.coverage["absorbed_prior"] == 1
    assert det.blocks == []


def test_section_present_in_one_year_is_one_section_level_block():
    a = "Our vehicles may contain defects that could lead to recalls and warranty expenses."
    s1 = "We maintain a cybersecurity risk management program integrated into overall risk management."
    s2 = "Our board of directors oversees risks from cybersecurity threats through its audit committee."
    prior = [ch("1:1A:child:0000:0000", a)]
    current = [ch("2:1A:child:0000:0000", a, year=2023), ch("2:1C:child:0000:0000", f"{s1} {s2}", item="1C", year=2023)]
    det = detect_drift(prior, current, bow, CFG)
    assert len(det.blocks) == 1
    assert (det.blocks[0].section_level, det.blocks[0].item, det.blocks[0].category) == (True, "1C", "new")