from findocgpt.agents.drift_alignment import align, build_candidates, split_units


def test_split_units_drops_toc_and_page_noise():
    units = split_units("Table of Contents\nPage 4\nCybersecurity incidents could harm operations.", chunk_id="c", section="1C")
    assert [unit.text for unit in units] == ["Cybersecurity incidents could harm operations."]


def test_year_only_sentence_change_is_ignored():
    prior = split_units("As of December 31, 2022, the policy applies to all vendors.", chunk_id="p", section="1A")
    current = split_units("As of December 31, 2023, the policy applies to all vendors.", chunk_id="c", section="1A")
    assert build_candidates(align(prior, current)) == []


def test_insert_delete_and_reword_are_citeable_candidates():
    prior = split_units("Operational risk may disrupt services. Cyber incidents could harm operations.", chunk_id="p", section="1A")
    current = split_units("Vendor dependence may disrupt services. Cyber incidents involving vendors could harm operations.", chunk_id="c", section="1A")
    candidates = build_candidates(align(prior, current))
    assert {candidate.category for candidate in candidates} <= {"new", "removed", "changed"}
    assert all(candidate.current_chunk_id == "c" or candidate.prior_chunk_id == "p" for candidate in candidates)
