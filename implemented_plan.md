# Drift Agent Restoration: Changes, Rationale, and Status

Repo: `findocgpt`. Scope: the `query_type == "drift"` path only (e.g. "How did Tesla's risk factors change between 2022 and 2023?"). The rest of the pipeline (entity resolution, query decomposition, year resolution, QA retrieval, numeric verification, QA synthesis, QA answer verifier) is untouched.

No database reset or re-ingestion is needed. All drift code reads the existing `chunks` table.

Last updated: 2026-10-29, after Phase 2.1 was applied and Tesla FY22→FY23 and NVIDIA FY22→FY23 were rerun.

## Status legend

- **[in repo, ran]** Code is in the repo and was executed on a real query. Output was inspected.
- **[in repo, tested]** Covered by passing unit tests. (Only Phase 1 tests were ever confirmed passing: 28 passed.)
- **[proposed, not confirmed applied]** Exact edits were written in chat. Not confirmed applied or run.
- **[open]** Still to do or still unknown.

## Where things stand

| Phase | What | Status |
|---|---|---|
| 1 | Deterministic sentence-level alignment replaces LLM-discovered drift | [in repo, tested]. Biased output, ~259 s latency. Superseded by Phase 2 |
| 2 | Embedding alignment, stitched sections, block-level report, one LLM call, code-side quote check | [in repo, ran] on Tesla and NVDA |
| 2.1 | Page-number fix, block size cap, stricter quote check, query-relevance ranking, honest status labels, `partial_result` | [in repo, ran]. Code present in the pasted `drift_alignment.py` and `drift_agent.py`; effects visible in both reruns. Unit tests not confirmed run |
| 2.2 | Rescue pass for reworded removed+new pairs, numeric-only bucket, prompt tightening, drift timing logs | [proposed, not confirmed applied] |
| 3 | Gold-set calibration and measured numbers for resume | [open]. Blocked on `nearest` data and the gold set |

**Verdict after the Phase 2.1 rerun: not final.** Honesty of labels improved. Detection accuracy did not. Latency got worse. The "tuning" step did nothing: `configs/agents.yaml` `drift:` values are identical to the code defaults, so no threshold was ever changed.

---

## Phase 1: What was in the repo

| File | Symbols | Old behavior | Phase 1 behavior |
|---|---|---|---|
| `agents/drift_alignment.py` | `Unit`, `Alignment`, `DriftCandidate`, `split_units`, `units_from_chunks`, `align`, `build_candidates` | No alignment module | Sentence units per chunk, lexical (Jaccard / SequenceMatcher) alignment, `new` / `removed` / `changed` candidates |
| `agents/drift_agent.py` | `DriftAgent.run`, `DriftFinding`, `DriftConfig`, `load_drift_config`, `_describe`, `_flag`, `_clean_json` | One LLM saw truncated top-k chunks and found differences itself, then a small other-year retrieval "checked" absence | Code finds candidates; one LLM call plus one judge call **per candidate** |
| `agents/state.py` | `FinDocState`, `new_state` | No candidate/coverage state | Added `drift_candidates`, `drift_coverage` |
| `storage/postgres_store.py` | `get_chunks_for_filings_by_item` | Separate id lookups or vector retrieval | One ordered read-only query for child chunks by filing ids and item keys |
| `agents/supervisor.py` | `_record_to_chunk_dict`, `make_retrieval_node`, `build_graph` | Drift used ranked retrieval, then numeric verification | Drift loads full Item 1A/1C sections, skips numeric verification, runs evidence guard then drift agent |
| `agents/synthesis.py` | `_build_answer_from_drift_report`, `synthesis_node` | Missing drift report could fall through to generic QA synthesis | Drift never falls through; failures return an explicit partial answer |
| `agents/answer_verifier.py` | drift branch | Drift detected only if report had findings | Uses `query_type == "drift"` |
| `agents/output_guard.py` | drift check | Used report contents | Uses `query_type == "drift"` |
| `verification/citation_checker.py` | `_COMPARISON_JUDGE_SYSTEM_PROMPT` | Premises meant to establish absence from a whole filing | Clarified that premises are aligned spans. Unused by drift after Phase 2; left as is |
| `configs/agents.yaml` | `agents.drift_agent.tools`, `drift:` block | Bound `get_prior_year_filing` | Only `get_evidence_pack`; added threshold keys |
| `tests/unit/*` | drift agent, alignment, supervisor, synthesis tests | Tested LLM-discovered findings | Tested candidates, citations, invalid JSON, year-only changes, injection |

Phase 1 test run: `pytest tests/unit/test_drift_agent.py tests/unit/test_drift_alignment.py tests/unit/test_supervisor.py tests/unit/test_synthesis.py` → 28 passed. Passing tests show wiring works. They say nothing about output quality.

---

## Diagnosis of Phase 1 (Tesla FY2022 vs FY2023)

Run: 64 child chunks loaded, 396 prior / 398 current units, 352 aligned, 24 candidates reported, `passed=24 flagged=0`.

| Observation | Evidence | Conclusion |
|---|---|---|
| Drift stage took ~259 s | Trace: drift_agent 17:24:39 → 17:28:58. Other stages under 3 s | Latency is entirely the drift stage |
| 48 drift LLM calls | 24 describe + 24 judge calls, about 5.4 s each. Provider is the 8000 TPM tier | Rate-limit bound. Fix is fewer calls, not faster calls |
| Biased result | All 24 findings `removed`; all cite chunks `0000:*` and `0001:*` | Candidates tie at `delta_score = 1.0`; stable sort plus `[:24]` returns the first 24 unmatched units in document order. Rest of the section never examined |
| Judge verified nothing | 24 of 24 labelled `entail` | For `removed`, `current_text = ""`. The judge only checked that the claim paraphrased one sentence. It never tested absence |
| Fragment "sentences" | "than currently available cells." and a claim ending mid-sentence at "…inventory" | Sentences were cut at chunk boundaries or page-wrap line breaks (`splitlines()`), creating fake removals |
| False removal risk | COVID risk factor removed, but COVID-related supply-chain wording survives in FY2023 | Lexical-only absence is unreliable |
| Item 1C absent | Query decomposer set `section_hint=1A`; 24-cap hid any 1C findings | New Item 1C (FY2023) never surfaced |

Further bugs found by code review of Phase 1:

| Bug | Location | Effect |
|---|---|---|
| `prior_text or current_text` passed to the injection check | `drift_agent.run` | If prior text is non-empty, current text is never screened |
| `load_drift_config()` never called | `supervisor.build_graph` | YAML thresholds were dead config |
| `section_hint` ignored | `supervisor` loader hard-coded `["1A","1C"]` | Item-specific questions load both items |
| Dead drift branches | `supervisor._run`, `tasks` | Unreachable after the early `return` in the drift loader |
| Evidence-guard quarantine drops or scrubs chunks | `evidence_guard`, `chunk_sanitizer.quarantine_chunks` | A dropped chunk makes its sentences look like fake `new` / `removed` findings |
| Summarizer cap reports `24 verified, 0 flagged` | `synthesis` coverage line | Reads like a validated comparison. It was not |

Chunker facts that shaped the redesign (`ingestion/chunker.py`): no overlap between chunks; children partition parents; parents partition the section. Child id shape `"{filing}:{item}:child:{parent}:{child}"`. Joining child chunks in id order rebuilds the section exactly, which makes stitching safe.

---

## Phase 2: Redesign [in repo, ran]

### Goals

1. Drift stage uses **one** LLM call (was 48).
2. Detection and verification are code. The model only phrases summaries.
3. Remove the 24-item sample. Every detected difference is reported.
4. No fake removals from fragments or reworded text.
5. Every finding is auditable: both-side chunk ids and excerpts, and the quote the summary rests on.

### Pipeline

1. **Stitch.** Per item, sort child chunks by `(parent_idx, child_idx)`, clean layout noise, collapse line wraps, join, then split into sentences. Each sentence records every chunk it spans.
2. **Split.** Boundary regex plus abbreviation guard (`U.S.`, `Inc.`, `e.g.`), minimum 6 words per sentence.
3. **Embed.** `embedder.embed_documents` (bge-small, 384-dim), deduplicated text, L2-normalised.
4. **Align 1:1.** Exact match (years normalised) is `unchanged`. Otherwise greedy by cosine ≥ `match_threshold`, gated by content-word Jaccard ≥ `pair_overlap`. A pair is `changed` if SequenceMatcher ratio < `unchanged_ratio` **or** non-year numbers differ.
5. **Absence test.** An unmatched sentence is `removed` / `new` only if nothing in the **whole other-year text** resembles it (best cosine below `absorb_threshold`, or between `match_threshold` and `absorb_threshold` with content overlap below `absorb_overlap`). Otherwise it is counted as reworded / moved / merged and not reported.
6. **Blocks.** Neighbouring same-category units (gap ≤ 1) merge into one block. A whole Item present in only one year becomes one `section_level` block.
7. **Rank.** Documented heuristic, not "materiality": base 1.0 (`changed`: 0.6 + mean delta) + `log1p(words)/2` + 0.15 × risk-keyword hits (capped at 10) + 3.0 for section-level blocks.
8. **Injection screen per block.** `contains_injection_signal` and `chunk_sanitizer.detect_injection` on both sides. Hostile blocks never reach the model.
9. **One LLM call.** Top `max_summaries` eligible blocks, each with category, section, and PRIOR / CURRENT excerpts (`excerpt_chars`). Prompt trimmed to `prompt_token_budget` (chars/3). Model returns `{id, summary, quote}` per block.
10. **Verify in code (`_verify`).** See Phase 2.1 for the current, stricter rules.
11. **Report.** Every block is listed (display cap 40) with category, section, chunk ids, excerpts, and a status: `quote_anchored`, `unverified`, `unsummarized`, or `withheld_injection`. Coverage counters included.

LLM calls for a drift request: entity extraction (1) + query decomposition (1) + drift summary (1) = 3, down from about 50.

### Why each design choice

| Choice | Reason |
|---|---|
| Embedding alignment | Lexical overlap cannot tell a reworded sentence from a deleted one |
| Absence tested against the whole other year | Phase 1 judged one sentence against `""`. Absence needs a global search |
| Stitching before sentence splitting | Chunk and page boundaries were creating fake sentences |
| Number-diff rule on high-cosine pairs | Embeddings rate "$10M" and "$12M" as near identical |
| Section-level blocks | A new Item (1C) is one finding, not 40 bullets |
| Report built by code, LLM only summarises | Recall no longer depends on a capped, model-selected sample |
| Quote-anchoring replaces the entailment judge | The judge passed 24/24 on one-sided premises and cost 24 calls. Verbatim quote check is deterministic and free |
| Label `quote_anchored`, not `entail` | The check proves the quote is real. It does not prove the summary is true |
| Per-block injection screen; evidence guard skipped for drift | Quarantine dropped chunks and created fake changes |
| `max_summaries` and token budget | Keeps the single call inside the 8000 TPM limit |

### Phase 2 file-by-file changes

| File | Change |
|---|---|
| `src/findocgpt/agents/drift_alignment.py` | **Replaced.** New: `Unit` (with `chunk_ids`), `Pair`, `AlignConfig`, `Block`, `Detection`, `DriftInputError`, `units_by_item`, `detect_drift`, helpers `norm`, `numbers`, `content_words`. Removed: `Alignment`, `DriftCandidate`, `split_units`, `units_from_chunks`, `align`, `build_candidates` |
| `src/findocgpt/agents/drift_agent.py` | **Replaced.** `DriftAgent(call_llm, embedder, config)`; new `DriftFinding`; `DriftConfig` with threshold keys; `load_drift_config` resolves `configs/agents.yaml` from repo root; `_summarize` (single call), `_verify`, `_hostile`. Removed: `_describe`, `_flag`, entailment checker dependency |
| `src/findocgpt/agents/supervisor.py` | `load_drift_config` imported. Loader honors `section_hint` when in `drift_sections`. Dead drift branches deleted. `build_graph` builds config once for both `DriftAgent` and the retrieval node |
| `src/findocgpt/agents/evidence_guard.py` | Early return for `query_type == "drift"` before quarantine |
| `src/findocgpt/agents/synthesis.py` | `_build_answer_from_drift_report` rewritten for block findings |
| `src/findocgpt/agents/answer_verifier.py` | `_verification_report_from_drift_report` maps block statuses to `label` / `passed`. Reshape only, no re-verification |
| `configs/agents.yaml` | `drift:` block with thresholds, `max_summaries`, `excerpt_chars`, `prompt_token_budget` |
| `tests/unit/*` | Drift alignment and agent tests replaced; two old-shape synthesis tests removed. Not confirmed run |

Behavior consequences:

- `drift_candidates` in state holds **blocks**.
- Tesla's question gets `section_hint=1A`, so Item 1C is not loaded.
- Removed from the report: `findings_passed`, `findings_flagged`, `citation_accuracy`, and the `entail` label.

---

## Phase 2.1: Applied and rerun [in repo, ran]

| ID | File | What changed | Why | Result in rerun |
|---|---|---|---|---|
| 2.1-A | `drift_alignment.py` | `_PAGE_FOOTER` regex strips `\d{1,3}\s*\n\s*Table of Contents` before line cleaning | Page numbers created fake `changed` pairs | **Worked.** No `24 Our…` style excerpts in either output |
| 2.1-B | `drift_alignment.py` | `_group(..., max_len=4)` caps units per block | Keep each block inside the excerpt window | Applied. NVDA block count rose 95 → 122 because blocks split. Block count is not a quality metric |
| 2.1-C | `drift_agent.py` | `_verify` rejects quotes crossing a sentence boundary; for `changed`, quote must touch a differing content word | Junk quotes passed the old check | **Worked, partly.** Unverified rose (Tesla 1 → 3, NVDA 0 → 2). That is the check rejecting weak quotes, not a regression. Still does not catch blended summaries |
| 2.1-D | `drift_agent.py` | Embed query plus all blocks; add `3.0 × normalised cosine` to salience; re-sort | Query topic was ignored | **Partly worked.** NVDA cyber query now surfaces the Feb 23 2022 incident removal, GFN breach, privacy/security blocks in the top 12. Still ranking only, no cutoff, so tax/Ethereum/export-control blocks also fill the list. Weight 3.0 is still a guess |
| 2.1-E | `answer_verifier.py` | `passed` only for `quote_anchored`; unsummarized label is `detected_not_summarized` | Report implied checks that never ran | **Worked.** Verification list shows `detected_not_summarized, passed: false` |
| 2.1-F | `synthesis.py` | Coverage line counts anchored / failed / no-summary separately and states that a found quote does not prove the summary | Same | **Worked.** Coverage line is honest |
| 2.1-G | `drift_agent.py` | `partial_result` set on failed quote checks or excerpt-only blocks | Same | **Worked.** `partial_result: true` with reasons |

**"Tuning" step:** none happened. `configs/agents.yaml` `drift:` matches the code defaults exactly (0.80 / 0.88 / 0.25 / 0.50 / 0.93 / 12 / 600 / 5000). Absorbed counts barely moved (Tesla 3 → 3, NVDA 21 → 19), consistent with no change.

---

## Real runs

| | Phase 2 Tesla | Phase 2 NVDA | After 2.1 Tesla | After 2.1 NVDA |
|---|---|---|---|---|
| Query | Item 1A risk-factor language | Cybersecurity disclosure | same | same |
| Chunks loaded (1A) | 62 | 58 | 62 | 58 |
| Sentences prior / current | 375 / 356 | 316 / 370 | 375 / 356 | 316 / 368 |
| Unchanged | 294 | 136 | 303 | 139 |
| Absorbed (reworded/moved) | 3 | 21 | 3 | 19 |
| Change blocks | 50 | 95 | 46 | 122 |
| `quote_anchored` / `unverified` | 11 / 1 | 12 / 0 | 9 / 3 | 10 / 2 |
| Unsummarized | 38 | 83 | 34 | 110 |
| Drift stage time | ~14.7 s | ~32.1 s | **42.4 s** | **54.9 s** |
| LLM calls in drift stage | 1 | 1 | 1 | 1 |
| `partial_result` | false | false | true | true |

Times for the after-2.1 columns come from the server `[TIMING]` log lines. Single run each. Run-to-run variance is unknown, so "regression" is probable, not proven.

### Problems still present after 2.1

| # | Problem | Evidence | Status |
|---|---|---|---|
| 5 | Reworded text reported as separate `removed` + `new` | Tesla: removed "Our products are also highly dependent on software… latent defects" vs new "While we attempt to identify and address or remedy defects… latent defects". Tesla debt covenants: removed "fixed charge coverage ratio" + new "maintain a certain amount of liquidity" + changed "debt agreements contain covenant restrictions" (one change, three blocks). NVDA: new "We have paid premiums and provided deposits…", COVID text split into removed and new blocks | Open. Fix proposed in 2.2-A |
| 6 | Quote anchoring does not catch blended or wrong claims | NVDA b9: summary names privacy, tax liabilities, litigation, indebtedness; quote covers privacy only. NVDA b8: summary says wording was "updated to include fines and criminal sanctions" but the cited quote sits in the **prior**-year chunk, so it already existed. NVDA b11: "Penalty language unchanged" inside a `changed` finding. NVDA b3: "Date and phrasing… modified" says nothing | Open. Prompt tightening in 2.2-C reduces it. Does not eliminate it |
| 8 | Ranking only, no relevance cutoff | NVDA cyber query: 110 of 122 blocks are excerpt-only, most off-topic | Open |
| 9 | "Risk Factors Summary" restatement reported as `new` | Seen in the earlier NVDA run | Open. Not checked in the latest run |
| 10 | Numeric-only updates ranked as findings | Tesla stock high/low $299.29 / $152.37, debt $4.68B | Open. Fix proposed in 2.2-B |
| 11 | Latency worsened | Tesla 14.7 → 42.4 s, NVDA 32.1 → 54.9 s | Open. Cause unknown. Timing logs proposed in 2.2-D |
| 13 | NVDA over-detection | Only 139 of 316 prior sentences identical (44%). Tesla is 81% | Suspect. Cause unknown: real rewrite, reflow, or thresholds too strict. Needs `nearest` values |

Closed since the earlier run: problem 4 (page numbers), problems 1-3 (labels, `partial_result`, stale trace string), problem 7 (block size, by cap), problem 12 (NVDA Feb 23 2022 incident paragraph now appears as a removed block at rank 8).

---

## Phase 2.2: Proposed edits [proposed, not confirmed applied]

Goal: shrink the list by fixing its causes (split rewrites, numeric noise), not by capping it.

| ID | File | Change | Why | Risk |
|---|---|---|---|---|
| 2.2-A | `drift_alignment.py` | New `AlignConfig` fields `rescue_threshold` (0.70) and `rescue_overlap` (0.20). After the absorb step, pair each `removed` unit with the best `new` unit in the same item if cosine ≥ 0.70 and content-word Jaccard ≥ 0.20 (greedy, 1:1). Rescued pairs become `changed` pairs. `rescued_pairs` added to coverage | Reworded text was shown as an unrelated removal plus an unrelated addition (problem 5) | Both numbers are guesses. Too low pairs unrelated sentences as "changed". Too high leaves the duplicates. Check new `changed` blocks by eye |
| 2.2-B | `drift_alignment.py`, `drift_agent.py` | `Pair.numeric_only` and `Block.numeric_only`. A pair is numeric-only when non-year figures differ and the text with figures stripped is still ≥ `unchanged_ratio` similar. Such blocks sort last, are excluded from the LLM call, and get rationale "numeric-only update; figures differ, wording does not". Coverage gets `numeric_only_blocks` | Stock price, debt totals and similar updates are not disclosure-language changes (problem 10) | A real change that happens to be mostly numbers (e.g. a threshold edit) gets de-prioritised. It is still listed, not dropped |
| 2.2-C | `drift_agent.py` | Prompt: describe only the sentence the quote comes from, never merge topics from different sentences, never write vague or self-contradicting summaries ("modified", "unchanged" on a changed item) | Blended and vague summaries (problem 6) | Reduces, does not eliminate. The code check still cannot detect a blended claim |
| 2.2-D | `drift_agent.py` | `[DRIFT-TIMING] detect / relevance / llm` log line; relevance embedding text slice 1500 → 600 chars | Find the source of the 42-55 s (problem 11) | None. Logging only plus a smaller embedding input |
| 2.2-E | `drift_agent.py` | `partial_result_reason` separates "over summary limit" from "numeric-only not summarized" | Reason text should not count numeric-only blocks as a summary-limit overflow | None |
| 2.2-F | `configs/agents.yaml` | Add `rescue_threshold: 0.70`, `rescue_overlap: 0.20` under `drift:` | Config is the source of truth for tunables | None |

Side effects to expect:

- `Block.as_dict()` gains a `numeric_only` key. Any unit test asserting exact dict equality will fail.
- `DriftConfig` and `load_drift_config` gain two fields.

### What to check after applying 2.2

1. Server log prints `[DRIFT-TIMING] detect=… relevance=… llm=…`. The largest number is the latency cause. If `llm` dominates, check which model the drift role actually uses (see Open item 11). If `detect` dominates, the cost is CPU embedding.
2. Tesla block count drops below 46. The debt-covenant trio collapses to one block.
3. Tesla stock high/low and total-debt blocks sort last as numeric-only.
4. If the Tesla "latent defects" pair still splits, its overlap is probably under 0.20. Get `nearest` values with `FINDOC_DRIFT_DUMP=out.json`.

---

## Superseded or dropped ideas

| Earlier idea | Outcome |
|---|---|
| Per-candidate LLM description and judge calls | Dropped. One batch call and a code quote check |
| Cap at 24, later 12 candidates | Dropped. Report uncapped; only LLM summaries capped |
| Balanced round-robin of new/removed/changed under a cap | Dropped |
| Quarantine-set `partial_result` in `evidence_guard` | Dropped. Drift skips quarantine, screens per block |
| Lexical-only absence with `delta_score` ranking | Dropped |
| Edit to `citation_checker` judge prompt | Left in place, unused by drift |
| Housekeeping scripts before the pipeline is right | Deferred on purpose. See Open items 2, 5, 6 |

---

## Open items

Ordered by what blocks a final pipeline.

1. **Threshold calibration is blocked on data.** `match_threshold`, `absorb_threshold`, `rescue_threshold` are untuned. Tuning needs each block's `nearest` value (best cosine to the other year). It is computed in `detect_drift` and held in `state["drift_candidates"]`. It is not in the API response. Route: set `FINDOC_DRIFT_DUMP=<path>`, restart, rerun; `drift_agent.run` writes the report and blocks to that file. Optional alternative: expose `drift_candidates` in the debug output.
2. **Latency regression unexplained.** Timing logs in 2.2-D find it. `configs/agents.yaml` sets the `drift_extraction` role model to `qwen/qwen3.8-27b`. Not verified that this model id exists on the provider, or that `groq_client.py` uses `llm.roles` for the drift call. Check `groq_client.py`.
3. **Gold set not built.** Hand-label from the 10-Ks (not from tool output): about 10 real changes and about 5 sentences that look removed but are reworded or moved. Tesla and NVDA pairs listed under problem 5 are starting negatives. Without it, no recall or false-removal number can be claimed.
4. **Query relevance is ranking only.** No cutoff. Topic queries still return every detected block. Decide whether to list low-relevance blocks separately or drop them.
5. **`scripts/run_eval.py` is broken for drift.** It targets the Phase 1 agent (`DriftAgent(call_llm=..., entailment_checker=...)` raises `TypeError`; reads `findings_passed`, `findings_flagged`, `citation_accuracy`, `_debug_raw_llm_output`). The numeric verifier part is unaffected. Delete the drift section or port it. Deferred until the pipeline is final.
6. **Phase 2 and 2.1 unit tests not confirmed run.** Two supervisor drift tests may need an embedder with meaningful cosines (`FakeEmbedder` hashes text). Deferred until the pipeline is final.
7. **Unseen consumers of the old report shape** may exist in `api/main.py`, `scripts/`, `src/findocgpt/eval/`. Grep for `findings_passed`, `findings_flagged`, `citation_accuracy`. Deferred.
8. **Injection defense moved** from evidence-guard quarantine to per-block withholding. `scripts/run_injection_eval_pipeline.py` has not been rerun on drift queries. Deferred.
9. **Ranking is a heuristic**, not materiality. Do not describe it as materiality.
10. **Quote anchoring proves the quote exists in the source**, not that the summary is true, not that the block is a real change, and not that the change direction is right (NVDA b8 quote came from the prior year while the summary claimed an addition).
11. **Only 12 blocks per run get a summary** (TPM limit). The rest are excerpt-only.
12. **Item 1C:** NVDA FY22 and FY23 10-Ks have no Item 1C (the rule applies to fiscal years ending on or after Dec 15, 2023). Tesla FY2023 has it, but the Tesla query's `section_hint=1A` means it is not loaded.

---

## Verification checklist (run in this order)

1. Apply Phase 2.2 edits. Restart API.
2. Rerun Tesla and NVDA. Read `[DRIFT-TIMING]`. Compare block counts and the duplicate pairs listed under problem 5.
3. Get `nearest` values (Open item 1). For each false pair, record its `nearest`. Real removals should sit low; false ones near 0.70-0.88 (expected, not measured).
4. Build the gold set (Open item 3).
5. Tune thresholds in `configs/agents.yaml` against the gold set. No code change needed.
6. Only then: `pytest tests/unit`, grep old-shape consumers, fix or delete `run_eval.py` drift section, rerun the injection eval on drift queries.
7. Fill in the measured table below.

Measured results:

| Metric | Phase 1 | Phase 2 | After 2.1 | After 2.2 + tuning |
|---|---|---|---|---|
| Drift-stage LLM calls | 48 | 1 | 1 | |
| Drift-stage time | ~259 s | ~14.7 s (Tesla), ~32.1 s (NVDA) | 42.4 s (Tesla), 54.9 s (NVDA) | |
| LLM calls per request | ~50 | 3 | 3 | |
| Recall on gold positives | not measured | not measured | not measured | |
| False removals on gold negatives | not measured | not measured (4+ visible by eye) | not measured (still visible by eye, see problem 5) | |
| Categories present in output | removed only | new, removed, changed | new, removed, changed | |
| Blocks with a quote-anchored summary | n/a | 11 of 50 (Tesla), 12 of 95 (NVDA) | 9 of 46 (Tesla), 10 of 122 (NVDA) | |
| Report labels match checks actually run | no | no | yes | |

---

## Notes for resume and interviews

State only what a measured run supports. Today's defensible claims: drift-stage LLM calls 48 → 1, drift-stage time ~259 s → ~40-55 s on two filing pairs (the earlier ~15-32 s figure was before Phase 2.1 and has not been reproduced), all three categories surface, report labels distinguish quote-anchored summaries from excerpt-only blocks. Not yet defensible: any recall or accuracy figure. A safe form once the gold set exists: "Reduced drift-stage LLM calls from 48 to 1 and latency from ~259 s to X s by moving detection into code (embedding sentence alignment) and replacing the LLM judge with verbatim-quote checks. On a hand-labelled Tesla FY22→FY23 set: recall R/N, false removals F/M." Avoid "verified" for summaries; say "quote-anchored and auditable". Be ready to explain: why absence needs a global search, why high cosine can hide a changed number, why page numbers broke the number-diff rule, why a verbatim quote check does not prove a summary (NVDA b8, b9), and why thresholds were not tuned without a gold set.