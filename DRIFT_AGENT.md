# Drift Agent

Year-over-year disclosure comparison for SEC 10-K filings in findocgpt.

Handles `query_type == "drift"` only, for example: "How did Tesla's Item 1A risk-factor language change between fiscal 2022 and fiscal 2023?" Entity resolution, query decomposition, year resolution and the QA pipeline (hybrid retrieval, numeric verification, LLM synthesis, entailment) are separate. See ARCHITECTURE.md for those.

Last updated: 2026-11-05.

**How this document was produced.** It was written from reading `configs/agents.yaml`, `agents/drift_agent.py`, `agents/drift_alignment.py`, `agents/synthesis.py`, `agents/answer_verifier.py` and `ingestion/embedder.py` in this revision, plus the previous version of this file. Nothing was executed. Statements are tagged where it matters:

- **Code**: read directly in the source listed above.
- **Docs**: carried over from the previous version of this file or from run output, not re-derived. This covers everything about `supervisor.py`, `year_resolution.py`, `query_decomposer.py`, `evidence_guard.py`, `output_guard.py`, `chunk_sanitizer.py`, `groq_client.py` and `api/main.py` (none re-read for this version), and all timings and counts in Observed behaviour.
- **Inference**: reasoned from the code, not measured.

## Contents

- Status
- End-to-end flow
- How drift differs from a normal query
- Stage 1: detection
- Stage 2: moved reclassification, ranking and grouping
- Stage 3: screening, group summaries and the quote check
- What the user receives
- Design choices
- Configuration
- Degraded modes
- Security
- Observed behaviour
- Known limitations
- Evaluation
- Roadmap
- Change history
- Files
- What this project does and does not claim

## Status: candidate-change finder, not a verified diff

The drift agent detects candidate changes between two filings, groups them by topic, ranks the groups with a heuristic, and has an LLM write a short title and summary per group. Detection, the "moved" reclassification, grouping, ranking, the injection screen, the summary check and the final answer text are all done in code. The LLM only phrases one title, one summary and one quote per group.

It is not validated for accuracy. No gold set exists, so no recall, precision or false-removal figure is claimed anywhere in this repo. See Known limitations for concrete failure modes and Evaluation for what is missing.

Since the previous version of this file the output unit changed from "top 10 blocks" to "topic groups, all listed". That change has had **no recorded evaluation run** in the material this document was built from. Treat every number in Observed behaviour as describing the old (block-based) output.

## End-to-end flow

```mermaid
flowchart TD
    A["POST /research: sanitize_query"] --> B["entity_resolution: company_query or LLM extraction -> CIK"]
    B -->|no CIK| X1["resolution_failed -> END"]
    B --> C["query_decomposer (LLM)<br/>drift only if comparison lists 2+ periods, else general<br/>any LLM or JSON failure -> general"]
    C --> D["year_resolution<br/>each stated year must be ingested<br/>no years stated -> two most recent ingested"]
    D -->|fewer than 2 years| X2["END: partial_result, answer = null"]
    D --> E["retrieval: load EVERY child chunk of Items 1A / 1C<br/>for every resolved year, no ranking"]
    E --> F["evidence_guard: returns immediately for drift"]
    F --> G["drift_agent: compares the last two resolved years"]
    G --> H["synthesis: answer text assembled in code, no LLM call"]
    G -->|missing side or alignment error| H2["synthesis: 'Could not compare the selected filings: reason'"]
    H --> I["answer_verifier: reshape group statuses into verification_report, no re-checking"]
    H2 --> I
    I --> J["output_guard: step 1 only. leak or injection echo -> SAFE_REFUSAL"]
    J --> K["response: answer, citations, verification, partial_result"]
```

Facts behind the diagram (all **Docs**, carried over; those files were not re-read):

- **Decomposer.** `query_type == "drift"` with fewer than two entries in `comparison` is downgraded to `general` and the `section_hint` becomes 1A. A drift-style question the model fails to parse becomes a normal QA answer. The user is not told. Drift sub-queries are generated but the drift retrieval path ignores them. `year_kind` is forced to `fiscal`.
- **Year resolution.** Drift needs two confirmed years. With no years stated it takes `pg.get_ingested_years(cik)[:2]`, which assumes newest-first ordering (unverified). A stated year that is not ingested triggers a background ingest only when `ENABLE_INGEST=1`, and the request ends with a retry message. The node does not reject more than two years and does not check that the two years are adjacent.
- **Retrieval.** `item_keys` is `[section_hint]` when the hint is one of the configured sections, otherwise all of them. It loads every child chunk for every resolved year, even if more than two were requested.
- **Fiscal year convention.** `fiscal_year` is the calendar year of the period end date. For a company whose fiscal year ends in January, "fiscal 2023" here means the period ending January 2023.

## How drift differs from a normal query

| Stage | General / numeric query | Drift query |
|---|---|---|
| Retrieval | Hybrid search, rerank, top-K | Whole sections, no ranking |
| evidence_guard | Quarantine and conflict check | Skipped (quarantine would punch holes that read as false additions and removals) |
| numeric_verification | Runs for numeric queries | Skipped |
| Synthesis | LLM, or code for fully XBRL-covered numeric queries | Code only, from the drift report |
| Entailment judge | Per prose claim | Not used. Replaced by the quote check |
| Relevance gate | LLM call | Not used |
| answer_verifier | Checks claims | Reshapes group statuses, no re-checking |
| output_guard | Steps 1 to 4 | Step 1 only |
| LLM calls | Decomposer, synthesis, relevance, judge | Entity extraction (only if no `company_query`), decomposer, group-summary batches (1 to ~7 for 40 groups, more on failure), plus splits on failure |
| partial_result | When something failed | Only when the run is degraded (see Degraded modes) |

## Stage 1: detection

Source: **Code** (`drift_alignment.py`, `detect_drift`).

```mermaid
flowchart TD
    A["child chunks per Item and year"] --> B["stitch by parent_idx, child_idx<br/>strip page footers, blank the 'Risk Factors Summary' bullet list"]
    B --> C["split into sentences<br/>abbreviation guard, 6 words minimum<br/>each sentence records every chunk it spans"]
    C --> D["embed with bge-small on CPU<br/>dedupe texts, L2-normalise"]
    D --> E{"identical after<br/>year normalisation?"}
    E -->|yes| U["unchanged"]
    E -->|no| F["greedy 1:1 pairing<br/>cosine >= match_threshold and Jaccard >= pair_overlap"]
    F --> G{"SequenceMatcher ratio < unchanged_ratio<br/>or non-year numbers differ?"}
    G -->|no| U
    G -->|yes| H["changed pair<br/>numeric_only if only figures differ"]
    F --> I["unmatched sentence"]
    I --> J{"anything in the whole other year<br/>(single sentence OR 2-sentence window)<br/>with cosine >= absorb_threshold and overlap ok?"}
    J -->|yes| K["reworded or moved: counted, not reported"]
    J -->|no| L["removed (prior side) or new (current side)"]
    L --> M["rescue pass: pair removed with new in same Item<br/>cosine >= rescue_threshold and Jaccard >= rescue_overlap"]
    M --> N["merge neighbouring same-category units<br/>gap <= 1, at most 4 units per block<br/>an Item present in one year only = one section-level block"]
    H --> N
    N --> O["blocks"]
```

Notes:

- **Why whole sections.** Absence cannot be shown from a ranked sample.
- **Why stitch first.** Chunk and page boundaries otherwise create fake sentences. The chunker has no overlap, so joining child chunks in id order rebuilds each section exactly.
- **Absence is tested against the whole other year**, not against one candidate sentence. Since the previous version, the test also compares each unmatched sentence against every **two-sentence window** of the other year (`SW_p`, `SW_c`), so a sentence that was split or merged is less likely to be reported as removed or new. Effect unmeasured.
- **The rescue pass had little effect in practice** (Tesla's block count went from 46 to 44, **Docs**). Its thresholds were never calibrated.
- **Cost.** Sentences are embedded on CPU on every request. `ingestion/embedder.py` contains a SQLite embedding cache, but as written it is attached to `EmbedderError`, not to `SentenceTransformerEmbedder`, so it is never used (see Known limitations 18). Treat embedding as uncached.
- **Items 1A and 1C.** Item 1C only became mandatory for fiscal years ending on or after 2023-12-15. Inference: a comparison that spans that boundary will report 1C as one section-level "new" block.
- **Footer stripping.** `_clean` removes the `N / Table of Contents` pattern and bare numeric / "page N" lines. `units_by_item` also computes a set of repeated lines (`_repeated_lines`, lines seen in 4+ chunks after digit normalisation) but **never passes it to `_clean`**, so generic footer removal (for example Apple's `Apple Inc. | 2023 Form 10-K | 16`) is not active. See Known limitations 2.
- **"Risk Factors Summary" blanking.** The regex blanks everything from the text `Risk Factors Summary` up to the next `Risk Factors Risks Related to Our Industry`. That end marker is specific to some filers' headings (it matches the Tesla-style layout). On filings that do not contain it, nothing is blanked and the summary bullet list is compared like any other text. If the start marker appears and the end marker only appears much later, the regex would blank everything between them (Inference, untested).

## Stage 2: moved reclassification, ranking and grouping

Source: **Code** (`drift_agent.py`, `drift_alignment._salience`).

### 2a. Moved reclassification

After detection, `_mark_moved` re-labels a non-section-level `removed` or `new` block as `moved` when at least 80% (`_MOVED_OVERLAP = 0.80`) of the block's content words appear anywhere in the **same Item of the other year**. The vocabulary is built from the raw chunk text of that Item (so it includes footers and the summary bullet list that the sentence splitter dropped).

Inference, not measured: this is a bag-of-words test against a vocabulary of thousands of words. A short removed or added sentence made of common risk vocabulary ("could adversely affect our business") can clear 80% without the sentence existing anywhere in the other year. Moved blocks are labelled as such in the answer and the summary prompt forbids calling them added or removed, so **a real addition or removal that is mislabelled `moved` is effectively hidden**. The agent logs `moved_blocks` in the coverage counts. Check that number and read the moved blocks before trusting any run.

### 2b. Ranking

Blocks are ranked by a heuristic, not by legal materiality:

```
score = 1.0 (changed: 0.6 + mean delta)
      + log1p(words) / 2
      + 0.15 x risk-keyword hits (cap 10)
      + 3.0 if section-level
      + _REL_WEIGHT x min-max normalised query-to-block cosine
```

`_REL_WEIGHT = 6.0`. Numeric-only blocks sort after every text block. The query and each block's first 600 characters (prior + current) are embedded together with `embed_documents`, so the query gets no BGE query prefix. Cosines are min-max normalised across the blocks of this request, so the least relevant block always gets 0 and the most relevant gets the full weight, whatever the absolute similarity. There is no cutoff, so relevance only reorders. After sorting, blocks are renamed `b0, b1, ...`.

### 2c. Grouping (new)

Text blocks (not numeric-only, not injection-flagged) are grouped by topic with a greedy, deterministic pass (`_group_blocks`):

- Same Item only. Section-level blocks always form their own closed group.
- Blocks are visited in document order (`_anchor` = position of the first unit). A block joins the open group whose centroid has the highest score, where `score = cosine(block, centroid) + 0.10 if document-adjacent (within group_gap sentences)`. It joins only if `score >= group_cosine`, and only if the group has fewer than `max_group_blocks` members. Otherwise it starts a new group.
- Block vectors are the first 600 characters of `prior_text + " " + current_text`, the same vectors used for the relevance term.
- Group salience is `max(member salience) + 0.5 * log1p(n members)`. Groups are sorted by that, descending, and named `g0, g1, ...`. A group id is its rank.

`group_cosine` is 0.55 in code but **0.70 in the shipped `configs/agents.yaml`**, whose comment says to tune until there are roughly 15 to 25 groups. The log line `[DRIFT-GROUPS] blocks=... groups=... sizes=[...]` shows what a run produced. No tuning result is recorded.

## Stage 3: screening, group summaries and the quote check

Source: **Code**.

```mermaid
flowchart TD
    A["blocks"] --> B{"injection screen on both sides<br/>contains_injection_signal or detect_injection"}
    B -->|hostile| W["withheld_injection group<br/>excerpts replaced by a placeholder"]
    B -->|clean, numeric-only| N["numeric-only list, never summarized"]
    B -->|clean, text| G["group_blocks -> groups, sorted by salience"]
    G --> L{"within first max_group_summaries (40) groups?"}
    L -->|no| UN["unsummarized: 'ranked below the summary limit'"]
    L -->|yes| P["token-budgeted batches<br/>3500 approx tokens (chars/4), at most 6 groups per batch<br/>one LLM call per batch"]
    P -->|call or parse error| S["split batch in half and retry each half<br/>single group still failing -> unsummarized with error"]
    P --> Q{"entry returned for this group?"}
    Q -->|no| UV["unverified: 'model returned no entry'"]
    Q -->|yes| V["_verify_group"]
    V -->|all checks pass| QA["quote_anchored"]
    V -->|any check fails| UV2["unverified: rationale holds the failed check"]
```

### The summary call

The system prompt tells the model: categories are chosen by code (`new`, `removed`, `changed`, `moved`), do not re-decide them, use only facts in the excerpts, write no figure that is not in them, never call a `moved` line added or removed, say "not found in the compared text" rather than asserting that a risk was dropped or added, and never write a vague summary like "wording modified". It returns strict JSON, one object per group: `{"id", "title" (max 8 words), "summary" (max 50 words), "quote" (8 to 25 consecutive words)}`. Excerpt text is covered by the shared instruction-hierarchy note. The model sees only blocks that passed the injection screen.

Per-block excerpt length in the prompt is `max(120, group_excerpt_chars // members // 2)` characters per side (1400 by default). A group of 8 gets 120 characters per side per block. A **section-level block alone in its group gets 700 characters per side**, so the summary of a whole new Item 1C is based on its first 700 characters only.

Batching is sequential. If a batch call raises or its JSON does not parse, the batch is split in half and each half retried; a single group that still fails becomes `unsummarized` with the error in `rationale`. Worst case that is about 2n-1 calls for a batch of n, which interacts with the provider's rate limits. If the call succeeds but omits a group id, there is no retry: that group becomes `unverified`. Every exception in `_summarize_groups` is caught, so an LLM outage produces an excerpt-only answer with `partial_result` set, not a 502 (rate-limit sleeps inside `groq_client.py` can still make the request slow).

### `_verify_group` / `_verify` (Code)

A group summary is `quote_anchored` only if all of these hold:

| Check | Rule |
|---|---|
| Title | Non-empty, at most 14 words (the prompt asks for 8) |
| Summary present | Non-empty string |
| Summary length | At most 60 words (the prompt asks for 50) |
| Quote present | A string. It is first **trimmed** by `_trim_quote`: cut at the first sentence end, else at most 25 words, ending at the last clause mark if that leaves at least 8 words, else dropping trailing function words |
| Quote length | At least 5 words after normalisation (the prompt asks for 8 to 25; trimming caps at 25) |
| Changed wording | The quote must contain a content word that differs between the joined prior and joined current excerpts of the **whole group** (verified as category `changed` for every group, whatever its members' categories) |
| Verbatim | After normalisation the quote appears in the joined prior or joined current excerpts |
| One block | The quote appears inside a single block's excerpt, not across two (`quote spans two different blocks` otherwise) |
| Figures | Every number in the summary and in the title appears in the shown excerpts |

What this proves: the quote exists in the filing text that was shown to the model, inside one block of the group. What it does not prove: that the summary or title follows from the quote, that the group is a true change, that a `moved` label is right, or that a reordering happened. Because every group is checked as `changed`, a quote from the prior side can anchor a summary about what the current side says, and in a mixed group the "changed wording" test can be satisfied by words from a different block than the quote's.

`_trim_quote` splits at the first `.`, `!` or `?` followed by whitespace and a capital or digit, so a quote containing `U.S. Government` is cut at `U.S.`. The result is still verbatim but can end awkwardly or fall under 5 words and fail.

## What the user receives

The answer is assembled in `synthesis._build_answer_from_drift_report` (plain text, no markdown). Layout:

```
Disclosure changes, fiscal 2022 to fiscal 2023: 18 topic groups covering 93 detected
differences, all listed. Auto-detected and ranked by heuristic relevance; a line marked
new or removed may be a rewording of text elsewhere. A quoted source shows the text exists
in the filing, not that the summary is accurate.

1. <title> [Item 1A | 3 new, 2 removed, 1 moved]
   <summary> Source: "<quote>" prior [chunk_id: ...]; current [chunk_id: ...]
   - removed: <excerpt, 180 chars> prior [chunk_id: ...]
   - new: <excerpt> current [chunk_id: ...]
   - changed: <prior excerpt only> prior [...]; current [...]
   (+N more in this group, full list in drift_report)

2. Item 1A changes [Item 1A | 2 new]
   Summary not shown [unverified: <rationale>]
   ...

Numeric-only updates (M): figures changed, wording did not.
   - <excerpt> prior [...]; current [...]

Compared X prior / Y current sentences; Z differences in G groups.
```

Behaviour that matters (**Code**):

- Every group is listed, in salience order. The 10-block cap and `_MAX_DRIFT_LISTED` from the previous version are gone.
- Each group shows at most 3 block excerpts (`_BLOCKS_EXPANDED_PER_GROUP = 3`, 180 characters each). The rest are only counted. The "(+N more ... full list in drift_report)" line points at `state["report"]["groups"][i]["blocks"]`; unless the HTTP layer exposes that, an API reader cannot get the list (**Docs**: `/research` returns only `answer`, `citations`, `verification`, `partial_result`, `partial_result_reason`).
- For a `changed` block the excerpt line prints `prior_excerpt or current_excerpt`, which is the **prior** text. The reader sees the old wording only and cannot see what it changed to, except through the group summary if one passed.
- The header says "all listed". That is true for groups and numeric-only updates and untrue for individual blocks beyond the third per group.
- Groups beyond `max_group_summaries` (40) print "Not summarized (ranked below the summary limit)". A failed summary prints "Not summarized (summary call failed: ...)" . An unverified summary prints the failure reason and no summary text.
- Withheld groups print "Text withheld: it failed the injection screen." and show no excerpts.
- `citations` is the deduplicated list of: for each anchored group, the first chunk of every block whose text contains the quote, plus the first prior and current chunk of every printed block excerpt, plus nothing from numeric-only updates. It is much larger than in the previous version.
- Each tag cites the **first** chunk of a block per side. A block or quote can span several chunks.
- Answer length is unbounded and unmeasured. With 15 to 25 groups, 3 excerpts each and up to ~16 numeric-only lines, expect a long plain-text answer.

### Group statuses

| Status | Meaning |
|---|---|
| `quote_anchored` | Group summary passed the quote check. The quote exists in the shown excerpts. The summary is not proven accurate |
| `unverified` | The summary failed the check, or the model returned no entry for the group. The summary is not shown |
| `unsummarized` | No summary attempted (past the 40-group limit) or the summary call failed after splitting. The reason is in `rationale` |
| `withheld_injection` | A block failed the injection screen and was not shown. Each hostile text block is its own group |

Block-level `summary_status` on `DriftFinding` is now only `in_group`, `numeric_only` or `withheld_injection`. Summaries live on the group.

### API contract

`answer_verifier` reshapes **one entry per group** (no cap) into `verification_report`:

| Field | verification_report | HTTP response (Docs: `VerificationItem`, not re-read) |
|---|---|---|
| `claim_id` (group id, `g0`...) | yes | yes |
| `cited_chunk_id` (first cited current chunk, else first prior) | yes | yes |
| `label` (`quote_anchored`, `unverified`, `detected_not_summarized`, `withheld_injection`) | yes | yes |
| `passed` (true only for `quote_anchored`) | yes | yes |
| `category` (the single category, or `"mixed"`) | yes | dropped |
| `prior_chunk_ids`, `current_chunk_ids` (cite lists if present, else all chunk ids of the group) | yes | dropped |
| `evidence_quote` | yes | dropped |
| `rationale` | yes (copied now) | dropped |

Numeric-only updates are not in `verification_report` at all. The full report is on `state["report"]` and `state["drift_findings"]`. Inference: both appear in the per-query trace under `data/traces/`. `answer_verifier.py` still contains a commented-out copy of the old block-based reshape; delete it.

## Design choices

| Choice | Reason |
|---|---|
| Whole-section loading | A ranked sample cannot show that language is absent from another year |
| Embedding alignment | Lexical overlap cannot tell a reworded sentence from a deleted one |
| Absence tested against the entire other year, including 2-sentence windows | Judging one sentence in isolation cannot establish absence; splits and merges otherwise look like removals |
| Stitch before sentence splitting | Chunk and page boundaries otherwise create fake sentences |
| Number-diff rule on high-cosine pairs | Embeddings rate "$10M" and "$12M" as near identical |
| Section-level blocks | A newly added Item is one finding, not dozens of bullets |
| `moved` category | Reduces false "added" / "removed" claims for text that exists elsewhere (but see 2a) |
| Topic groups, all listed | The top-10 cap hid most of the differences; one summary per topic keeps the output readable and the LLM call count bounded |
| Code detects, LLM only phrases | Recall does not depend on a model-selected sample |
| Final answer built in code | The model cannot add claims, citations or caveats to the answer |
| Quote anchoring instead of an entailment judge | Deterministic and free. The earlier judge passed 24/24 on one-sided premises |
| Label `quote_anchored`, not "verified" | The check proves the quote exists, nothing more |
| Token-budgeted batches with split-on-failure | One bad JSON response no longer loses every summary |
| `evidence_guard` skipped | Dropping chunks would create fake additions and removals. Injection defense moved to per-block withholding |

## Configuration

`configs/agents.yaml`, `drift:` block, read by `load_drift_config`. The rest of `agents.yaml` (`llm:`, `agents:`, `ablation:`) is not read by the drift code. If the file is missing, `DriftConfig()` defaults apply.

| Key | Default in code | Value in shipped yaml | Meaning |
|---|---|---|---|
| `sections` | `["1A", "1C"]` | same | Items loaded when `section_hint` is empty or not in this list |
| `match_threshold` | 0.80 | 0.80 | Minimum cosine to pair sentences |
| `absorb_threshold` | 0.88 | 0.88 | Cosine above which an unmatched sentence counts as reworded |
| `pair_overlap` | 0.25 | 0.25 | Minimum content-word Jaccard to pair |
| `absorb_overlap` | 0.50 | 0.50 | Overlap needed in the absorb band |
| `unchanged_ratio` | 0.93 | 0.93 | SequenceMatcher ratio at or above which a pair is unchanged |
| `rescue_threshold` | 0.70 | 0.70 | Cosine for pairing a removed and a new unit |
| `rescue_overlap` | 0.20 | 0.20 | Jaccard for the rescue pairing |
| `group_cosine` | **0.55** | **0.70** | Score a block needs to join an existing group. Higher = more, smaller groups |
| `group_gap` | 3 | 3 | Sentences apart that count as adjacent (+0.10) |
| `max_group_blocks` | 8 | 8 | Members per group |
| `max_group_summaries` | 40 | 40 | LLM cost cap. Groups beyond it are listed without a summary |
| `group_excerpt_chars` | 1400 | 1400 | Excerpt budget per group prompt |
| `summary_token_budget` | 3500 | 3500 | Approx tokens (chars/4) per LLM call. Also capped at 6 groups per call (hard-coded) |
| `max_summaries`, `summary_batch_size`, `excerpt_chars`, `prompt_token_budget` | 10 / 5 / 600 / 5000 | 10 / 5 / 600 / 5000 | **Legacy, read but unused.** Changing them does nothing. Remove from code and yaml |

Constants in code, not config:

| Constant | Value | Where |
|---|---|---|
| `_REL_WEIGHT` | 6.0 | `drift_agent.py` |
| `_MOVED_OVERLAP` | 0.80 | `drift_agent.py` |
| `_BLOCKS_EXPANDED_PER_GROUP` | 3 | `synthesis.py` |
| Printed block excerpt | 180 chars | `synthesis._short` |
| Report block excerpt | 300 chars per side | `drift_agent._display_excerpt` |
| Groups per LLM call | 6 | `drift_agent._summarize_groups` |
| Title / summary words | 14 / 60 | `drift_agent._verify_group`, `_verify` |
| Quote words | min 5, trimmed to 25 | `drift_agent._verify`, `_trim_quote` |
| `MIN_WORDS` per sentence | 6 | `drift_alignment.py` |
| `min_chunks` for repeated-line detection | 4 | `drift_alignment._repeated_lines` (result currently unused) |

All thresholds are untuned: none has been calibrated against labelled data.

**LLM model for summaries.** `agents.yaml` defines `llm.roles.drift_extraction` (currently `qwen/qwen3.8-27b`, `fallback_models: []`) and says it exists for drift summaries. Whether `call_llm` passed into `DriftAgent` actually resolves that role depends on `groq_client.py` and the wiring in `api/main.py` / scripts, neither of which was available for this version. Unverified. If it does, summary JSON compliance on that model is untested, and the model id should be confirmed available (the yaml itself says to re-check each session). The `entailment_judge` role and its kappa figure are irrelevant to drift, which does not use the judge.

Items 3 (Legal Proceedings) and 7 (MD&A) are not loaded. Adding them to `sections` is possible but untested. MD&A is large and number-heavy, so expect higher latency and many numeric-only blocks.

Debugging aids: `[DRIFT-GROUPS]` (block count, group count, group sizes), `[DRIFT-TIMING]` (detect, relevance-and-grouping, LLM seconds) and `[DRIFT-SUM]` (group ids sent but not returned) are logged at WARNING on every request. The old `FINDOC_DRIFT_DUMP=<path>` debug dump was part of the previous version; it is **not present** in `drift_agent.py` as read here. If you still need nearest-cosine data, `Block.nearest` is in `state["drift_candidates"]` (written to the trace).

## Degraded modes

| Situation | Behaviour |
|---|---|
| Decomposer LLM or JSON failure | Falls back to `general`. Drift never runs, no notice |
| `comparison` has fewer than 2 entries | Downgraded to `general` |
| No CIK | `resolution_failed`, graph ends |
| A stated year is not ingested | Optional background ingest, graph ends with a retry message, answer is null |
| Fewer than 2 confirmed years | Graph ends, answer is null, `partial_result` with a reason |
| More than 2 years confirmed | Not rejected. All years are loaded, only the last two are compared |
| One side has no chunks, or alignment raises | `drift_agent` sets `report = None`. Synthesis answers "Could not compare the selected filings: <reason>." |
| Block id assignment broken | Treated as a failed comparison (`_partial`) |
| A summary batch fails | Split in half and retried. A single group that still fails becomes `unsummarized` with the error. Others are unaffected. `partial_result` is set |
| Every summary call fails (LLM outage) | Excerpt-only answer, `partial_result`, no 502 |
| Hostile block | Its own `withheld_injection` group. `partial_result` is set |
| 0 anchored summaries of those requested, or fewer than half anchored | `partial_result` is set with the first failure reason |
| Numeric-only updates, groups past the summary limit, a few unverified groups | **Not** partial. Recorded in `coverage["notes"]` only, which the answer text does not print |
| Answer matches a leak marker or the "ignore previous instructions" regex | `output_guard` step 1 replaces the whole answer with `SAFE_REFUSAL` and clears the report and citations (**Docs**) |

## Security

- **Per-block injection screen (Code).** `contains_injection_signal` (from `provenance_wrapper`) and `chunk_sanitizer.detect_injection` run on both sides of every block. Hostile blocks never reach the model. The sanitizer normalises NFKC, zero-width characters and a hand-picked set of about 35 Cyrillic and Greek lookalikes, then applies about 17 English regexes (**Docs**).
- **Hostile numeric-only blocks** are included in the `len(hostile)` count used for the degraded message but not in `counts["withheld_injection"]`, so the two numbers can disagree. They are replaced by the placeholder text in the answer.
- **Instruction hierarchy.** The group prompt carries the shared note that excerpts are untrusted.
- **Output guard step 1 only (Docs).** Substring match on a fixed marker list plus one regex, over the final answer. It is all or nothing. The answer now includes much more raw filing text than before (up to 3 excerpts per group plus numeric-only lines), so the chance that a marker string occurs in legitimate filing text, and wipes the whole answer, is higher. Inference, untested.
- **Model output is not screened** beyond the quote check and output guard step 1. The title and summary are free text from the model.
- **Not covered:** self-entailing injections written as plain facts with no imperative language, non-English payloads, paraphrased leaks.
- **Untested end to end.** The injection evaluation has not been rerun on drift queries since defense moved to per-block withholding and then to group-based output.

## Observed behaviour

**Docs, not re-run, and describing the previous (block-based, top-10) output.** Five pairs FY2022 to FY2023 plus two FY2021 to FY2023 runs, one run each. Single runs: variance is unknown, so treat timings as rough. Detection-stage counts may also no longer match the current code: the two-sentence-window absorption and the `moved` reclassification are in the code now, and it is not recorded whether they were in place for these runs. No run of the grouped output is recorded.

| Company | Prior / current sentences | Identical | Change blocks | Numeric-only | Anchored / unverified (of 10) | Drift stage |
|---|---|---|---|---|---|---|
| Tesla | 375 / 356 | 303 | 44 | 12 | 7 / 3 | ~22 s |
| NVIDIA | 316 / 368 | 139 | 122 | 2 | 8 / 2 | ~39 s |
| Apple | 327 / 310 | 253 | 49 | 16 | 7 / 3 | ~24 s |
| Meta | 618 / 664 | 485 | 115 | 1 | 8 / 2 | ~53 s |
| Microsoft | 388 / 386 | 302 | 68 | 8 | 9 / 1 | ~25 s |

The `[DRIFT-TIMING]` log showed that sentence alignment (embedding on CPU) dominates (NVIDIA: detect 32.7 s, relevance 10.2 s, LLM 9.6 s), not the LLM call. Across the five runs, 39 of 50 attempted summaries passed the quote check and 11 did not. That 78% pass rate is for per-block summaries; there is no equivalent figure for group summaries, which are asked to cover several blocks and must satisfy an extra single-block quote rule.

Queries that surfaced real changes include: NVIDIA's removed February 2022 security-incident paragraph, Meta's added EU consent / no-ads plan and July 2023 adequacy decision, Microsoft's removed Privacy Shield text, and Tesla's removed NLRB paragraph.

## Known limitations

Tags: **Docs** observed in earlier runs, **Code** read in source, **Inference** reasoned but not measured.

### Detection and ranking

1. **False removals from reworded text (Docs).** Tesla's FY2022 semiconductor-shortfall sentence was reworded in FY2023 but is reported as removed. Tesla's "latent defects" software sentence and its debt-covenant wording also appear as separate removed and new blocks. The rescue pass did not collapse these. Whether window absorption or `moved` now catches them has not been checked.
2. **Page footers can leak into findings (Docs, Code).** The footer regex handles one format (`N` then `Table of Contents`). Apple's format (`Apple Inc. | 2023 Form 10-K | 16`) is not covered. `_repeated_lines` was written to handle this generically but its result (`drop`) is computed in `units_by_item` and never passed to `_clean`, so it has no effect. Earlier symptoms: a footer-only Item 1C chunk ranked first as a section-level addition, and a footer fragment produced an anchored "heading changed" finding.
3. **`moved` probably over-fires (Inference).** See 2a. It can hide genuine additions and removals, and it is the first thing to check on any run. The vocabulary also includes footers and the summary bullet list from the raw chunks.
4. **Query relevance is a ranking boost, not a filter (Docs, Code).** In the NVIDIA cybersecurity query, roughly four of the ten listed blocks were off-topic (COVID, export licensing, AI ethics, China gaming oversight). With grouping, off-topic groups are now listed too, just lower. Because the boost is min-max normalised per request, the least relevant block always gets 0 and the most relevant always gets the full weight.
5. **Trivial rewordings can rank as changes (Docs).** Microsoft "Applying these laws" to "How these laws ... apply". Meta's EU consent plan was listed twice.
6. **Sentence-level alignment is noisy on heavily rewritten sections (Docs).** Only 44% of NVIDIA's prior-year sentences are identical, versus 81% for Tesla. It is unknown whether this is real rewriting, reflow, or thresholds that are too strict.
7. **Ranking is a heuristic (Docs).** Do not describe it as materiality.
8. **Latency scales with section size (Docs).** Meta (618 / 664 sentences) was the slowest.
9. **Boundary effects (Inference).** A comparison spanning the Item 1C mandate yields a section-level "new" block for 1C.
10. **Hard-coded summary-list regex (Code).** The "Risk Factors Summary" blanking depends on one filer's heading text (Stage 1 notes).
11. **Grouping is greedy and order-dependent (Code).** A block joins the first sufficiently similar open group in document order; group quality depends on `group_cosine`, which is untuned and differs between code (0.55) and yaml (0.70). Groups can mix unrelated topics, and a mixed group's single title and summary cannot be right for all members.

### Summaries and verification

12. **Quote anchoring does not prove a summary (Docs, Code).** A summary can pass while claiming more than its quote shows. Earlier examples: Apple's summary mentioned "replaces related reporting obligations" with a quote covering only "banned"; Microsoft's mentioned "AI-driven augmentation" with quotes about environmental regulation; Meta's "removes COVID-19 references" had a quote that did not show removal. Group summaries span several blocks while the quote anchors one, so the gap is wider by construction. A quote also cannot show a reordering.
13. **Every group is checked as category `changed` (Code).** The changed-wording rule and the either-side verbatim rule are applied regardless of the members' categories, so they are weaker than the old per-category checks (for example, a quote from the prior side can support a statement about a `new` line).
14. **Unverified groups lose their whole summary (Code).** A failed check hides the summary for every block in the group, not one block. The reader gets up to 3 truncated excerpts.
15. **The reader sees less than the check saw (Code).** Quotes are verified against excerpts of 120 to 700 characters per block per side. The report keeps 300 characters, the answer prints 180. The answer prints the full quote, so a quote can come from text the reader never sees.
16. **Prompt and check disagree (Code).** Prompt: title 8 words, summary 50, quote 8 to 25. Check: title 14, summary 60, quote at least 5 (and 25 after trimming).
17. **Only the first chunk per block per side is cited (Code).** A block can span several chunks and a quote can cross a chunk boundary. Citation tags name one chunk per side and may not be the chunk that contains the quote.

### Pipeline, API and code health

18. **Embedding cache is dead code (Code).** In `ingestion/embedder.py`, `_CACHE`, `_key` and a caching `embed_documents` are indented under `class EmbedderError`, after `pass`. `SentenceTransformerEmbedder.embed_documents` has no cache, so every drift request re-embeds every sentence. (Inside `EmbedderError`, `self.model_name` would not exist either, so that code could not run even if called.)
19. **The answer for `changed` blocks shows only the prior excerpt (Code).** See What the user receives.
20. **"All listed" header and "full list in drift_report" are misleading (Code).** See What the user receives.
21. **Silent downgrade to `general` (Docs).** A decomposer failure, or a comparison list under two entries, runs normal QA for a question the user meant as drift.
22. **More than two years (Docs).** `year_resolution` confirms every stated year that is ingested and `drift_agent` compares `years[-2:]`. Earlier years are ignored silently, while retrieval still loads their full sections. Years are also not required to be adjacent.
23. **`partial_result` now means "degraded" (Code).** It no longer fires for numeric-only blocks or items past the summary limit, which is better, but those facts then appear nowhere in the HTTP response (`coverage["notes"]` is not printed).
24. **Failure reasons are not exposed over HTTP (Docs).** `rationale`, `category`, chunk id lists and `evidence_quote` are in `verification_report` but dropped by `VerificationItem`.
25. **Query embedded without a BGE prefix (Code, Inference).** `embed_documents` is used for the query and the blocks. May be weaker than `embed_query`. Untested.
26. **Output guard is all or nothing (Docs).** One match on a leak marker anywhere in the answer replaces every finding with `SAFE_REFUSAL`.
27. **`year_resolution` assumes newest-first ordering (Inference).** Not checked against the store.
28. **Dead code and config.** Four legacy config keys, the old block-based reshape in `answer_verifier.py`, and the old block-based answer builder in `synthesis.py` (commented out) can be deleted.
29. **Injection defense is untested end to end** (see Security).

## Evaluation

Not done:

- **Gold set.** Needs hand labelling from the 10-Ks (not from tool output): about 10 real changes and about 5 sentences that look removed but are reworded or moved. Tesla's semiconductor, latent-defects and covenant pairs are starting negatives. Without this, thresholds, `_MOVED_OVERLAP` and `group_cosine` are guesses.
- **A run of the grouped output.** No run on the five filing pairs since grouping was added. At minimum record: group count and sizes, `moved_blocks`, anchored / unverified / unsummarized counts, answer length, total LLM calls, and a read-through of every `moved` block.
- **Threshold calibration.** Needs each block's nearest cosine to the other year (`Block.nearest`, in `state["drift_candidates"]`).
- **Unit tests.** Only the original Phase 1 tests were ever confirmed passing (28). Current tests (not confirmed run) probably assert the old report shape. Things that changed: `report["groups"]` and `DriftGroup` exist; `DriftFinding.summary_status` is now `in_group`; `Block.category` can be `moved`; `verification_report` has one entry per group; the answer text format is different. Supervisor drift tests may need an embedder with meaningful cosines (a hashing `FakeEmbedder` gives arbitrary ones, which will make grouping and `moved` tests meaningless).
- `scripts/run_eval.py` targets the removed Phase 1 agent and fails on the drift section. Port or delete that section.
- Other consumers of the old report shape (`findings_passed`, `findings_flagged`, `citation_accuracy`, the old top-level `findings` summary statuses) may exist in `api/main.py`, `scripts/` and `src/findocgpt/eval/`. Grep before relying on them.
- Latency on a warm cache, variance across runs, and the effect of footer stripping and window absorption are unmeasured.

## Roadmap

In rough priority order:

1. **Fix the two silent no-ops:** pass `drop` into `_clean` in `units_by_item`; move the embedding cache into `SentenceTransformerEmbedder`. Both are one-edit fixes and the cache alone removes the dominant latency on repeat requests.
2. **Check `moved`.** Dump the moved blocks for the five pairs and read them. Replace the bag-of-words test with a sequence test (for example, share of the block's word 4-grams present in the other year's Item).
3. **Show both sides for `changed` blocks** in the answer, and fix the "all listed" header and the `drift_report` pointer.
4. **Build the gold set**, then tune `match_threshold`, `absorb_threshold`, `rescue_*`, `_MOVED_OVERLAP`, `group_cosine` and `_REL_WEIGHT`. Make code default and yaml agree on `group_cosine`.
5. **Make the quote check and the prompt agree** (title, summary and quote limits), and verify each group's quote with the category rules of the block it came from.
6. **Make the summary robust to mixed groups:** summarize per category within a group, or shrink groups.
7. **Add a relevance cutoff** for topic queries instead of ranking only.
8. **Reject or explicitly handle more than two years** in `year_resolution`, and require or report non-adjacent pairs.
9. **Align by risk-factor heading** (paragraph level) rather than by sentence. Item 1A is organized under headings, so this gives roughly tens of units per filing instead of hundreds, cleaner new and removed decisions, fewer split rewrites, and much cheaper embedding.
10. **Make `partial_result` informative:** a structured list of reasons.
11. **Return `category`, chunk id lists, `evidence_quote`, `rationale` and the full block list** in the HTTP response (or a link to the trace).
12. **Generalize the "Risk Factors Summary" blanking** or drop it in favour of repeated-line detection.
13. **Evaluate Items 3 and 7.**
14. **Delete dead code and legacy config keys.**

## Change history

| Phase | What | Outcome |
|---|---|---|
| 1 | Deterministic lexical sentence alignment, one LLM call plus one judge call per candidate | Superseded. Biased toward the first unmatched sentences in document order; the judge could not test absence; fragment "sentences" from chunk and page boundaries |
| 2 | Embedding alignment, stitched sections, block-level report, single LLM call, code-side quote check | Replaced Phase 1 |
| 2.1 | Page-number stripping, block size cap, stricter quote check, query-relevance ranking, honest status labels, partial_result | Labels and page-number handling fixed. Detection accuracy not improved |
| 2.2 | Rescue pass, numeric-only bucket, tighter prompt, `[DRIFT-TIMING]` logs | Numeric-only bucket and timing logs useful. Rescue pass had little effect |
| 2.3 | Batched summaries, relevance weight 3.0 to 6.0, top-10 display, one citation per side, numeric-only count line, honest answer header | Readable output; no whole-call JSON failure in five runs |
| 2.4 | Topic groups replace the top-10 block list; `moved` category; 2-sentence-window absorption; repeated-line footer detection (written, not wired in); "Risk Factors Summary" blanking; token-budgeted batches with split-on-failure; per-group verification report; `partial_result` limited to degraded runs; embedding cache (written, not wired in) | Current state. **No evaluation run recorded** |

## Files

| Path | Role |
|---|---|
| `agents/drift_alignment.py` | Sentence splitting, footer cleaning, alignment, blocks, `detect_drift` |
| `agents/drift_agent.py` | Orchestration, `moved` marking, relevance ranking, grouping, injection screen, group summaries, `_verify_group` |
| `agents/supervisor.py` | Full-section loader in `make_retrieval_node`, routing (not re-read) |
| `agents/year_resolution.py` | Year confirmation, auto-ingest trigger, default two years (not re-read) |
| `agents/query_decomposer.py` | Drift classification and the 2-entry comparison guard (not re-read) |
| `agents/evidence_guard.py` | Returns immediately for drift (not re-read) |
| `agents/synthesis.py` | `_build_answer_from_drift_report` (groups, 3 expanded blocks each, numeric-only list) |
| `agents/answer_verifier.py` | Reshapes group statuses into `verification_report` |
| `agents/output_guard.py` | Step 1 only for drift (not re-read) |
| `security/chunk_sanitizer.py`, `security/provenance_wrapper.py` | Injection screen |
| `ingestion/embedder.py` | `SentenceTransformerEmbedder` (uncached as written), `FakeEmbedder` |
| `storage/postgres_store.py` | `get_chunks_for_filings_by_item` |
| `configs/agents.yaml` | `drift:` block (plus `llm:`, `agents:`, `ablation:`, not read by drift) |

No database reset or re-ingestion is needed. All drift code reads the existing `chunks` table.

## What this project does and does not claim

Supported by the code (and, for the detection stage, by runs on five filing pairs under the previous output format):

- Detection is done in code, across the whole of each loaded section, with new, removed, changed and moved categories.
- Every listed block excerpt carries chunk ids.
- Group summaries are labelled by whether their quote was found verbatim, inside one block, in the filing excerpts shown to the model.
- Each block is screened for prompt injection before it reaches the model.
- The final answer text is assembled in code. The model cannot add claims or citations to it.

Not claimed:

- Accuracy, recall, precision or false-removal rate.
- That a `quote_anchored` summary or title is true.
- That a `moved` label is correct.
- That the groups are coherent topics.
- Legal or financial materiality of any change.
- Coverage of Items 3 or 7.
- That a drift answer with `partial_result = false` is more reliable than one with it set.
- Any speedup relative to earlier internal versions, or any measured behaviour of the grouped output.