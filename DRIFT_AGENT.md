<!-- # Drift Agent

Year-over-year disclosure comparison for SEC 10-K filings in `findocgpt`.

Handles `query_type == "drift"` only, for example: *"How did Tesla's Item 1A risk-factor language change between fiscal 2022 and fiscal 2023?"* Entity resolution, query decomposition, year resolution, QA retrieval, numeric verification and QA synthesis are separate and unchanged.

Last updated: 2026-10-30.

## Status: candidate-change finder, not a verified diff

The drift agent detects candidate changes between two filings, ranks them with a heuristic, and summarizes the top ones with an LLM. Detection and the summary check are done in code.

It is **not** validated for accuracy. No gold set exists yet, so no recall, precision or false-removal figure is claimed anywhere in this repo. See [Known limitations](#known-limitations) for concrete failure examples and [Evaluation](#evaluation) for what is missing.

## How it works

Pipeline for a drift query:

1. **Load full sections.** `supervisor.make_retrieval_node` loads every child chunk of the requested Items for both fiscal years (no relevance ranking). The query's `section_hint` is honored when it is in the configured sections; otherwise all configured sections load. Absence cannot be shown from a ranked sample, which is why the whole section is loaded.
2. **Skip evidence quarantine.** `evidence_guard` returns immediately for drift queries (this is why its timing log shows `0.00s`). Quarantine dropped chunks, which created fake additions and removals. Injection defense moved to step 9.
3. **Stitch and split.** Per Item, child chunks are sorted by `(parent_idx, child_idx)`, layout noise (page footers, line wraps) is cleaned, the text is joined, and then split into sentences (abbreviation guard, minimum 6 words). Each sentence records every chunk it spans.
4. **Embed.** Sentences are embedded with `embedder.embed_documents` (bge-small, 384-dim), deduplicated, L2-normalised.
5. **Align 1:1.** Exact matches (years normalised) are `unchanged`. Otherwise sentences are paired greedily by cosine ≥ `match_threshold`, gated by content-word Jaccard ≥ `pair_overlap`. A pair is `changed` if its SequenceMatcher ratio is below `unchanged_ratio` or its non-year numbers differ.
6. **Absence test.** An unmatched sentence is reported `removed` or `new` only if nothing in the whole other-year text resembles it (see `absorb_threshold`, `absorb_overlap`). Otherwise it is counted as reworded or moved and not reported.
7. **Rescue pass.** Remaining `removed` and `new` units in the same Item are paired when cosine ≥ `rescue_threshold` and Jaccard ≥ `rescue_overlap`, and become `changed`. *In practice this removed few duplicates. See limitations.*
8. **Blocks and ranking.** Neighbouring same-category units (gap ≤ 1, at most 4 units) merge into blocks. An entire Item present in only one year becomes one `section_level` block. Blocks are ranked by a heuristic, not by legal materiality:
   `1.0` (changed: `0.6 + mean delta`) `+ log1p(words)/2 + 0.15 × risk-keyword hits (cap 10) + 3.0 (section-level) + 6.0 × normalised query-block cosine`.
   Numeric-only blocks (figures differ, wording does not) sort last and are excluded from summarization.
9. **Per-block injection screen.** `contains_injection_signal` and `chunk_sanitizer.detect_injection` run on both sides of every block. Hostile blocks are withheld and never reach the model.
10. **Batched summaries.** The top `max_summaries` eligible blocks are summarized in batches of `summary_batch_size`. The model returns `{id, summary, quote}` per block. A failed batch (after one retry) loses only its own blocks, which fall back to excerpts.
11. **Quote check (`_verify`).** The summary is accepted as `quote_anchored` only if all hold: summary is non-empty and at most 60 words; the quote is at least 5 words, does not cross a sentence boundary, and appears verbatim in the shown excerpt (prior side for `removed`, current side for `new`, either for `changed`); for `changed` the quote must touch a content word that differs between the two sides; every figure in the summary appears in the excerpts.
12. **Report.** Top 10 non-numeric blocks are listed with category, section, one chunk id per side, and a status. Everything else is reported as a count.

LLM calls per drift request: entity extraction (1) + query decomposition (1) + summary batches (2 for 10 blocks at batch size 5), plus any retries.

### Block statuses

| Status | Meaning |
|---|---|
| `quote_anchored` | Model summary passed the quote check. The quote exists in the filing. The summary is **not** proven accurate |
| `unverified` | Model summary failed the quote check. Raw excerpt is shown instead |
| `unsummarized` | No summary attempted (below the summary limit, or numeric-only) |
| `withheld_injection` | Text failed the injection screen and was not shown |

The `/research` response also carries a `verification` array that maps these statuses to `label` / `passed`. `passed` is true only for `quote_anchored`.

### Design choices

| Choice | Reason |
|---|---|
| Whole-section loading | A ranked sample cannot show that language is absent from another year |
| Embedding alignment | Lexical overlap cannot tell a reworded sentence from a deleted one |
| Absence tested against the entire other year | Judging one sentence in isolation cannot establish absence |
| Stitch before sentence splitting | Chunk and page boundaries otherwise create fake sentences |
| Number-diff rule on high-cosine pairs | Embeddings rate "$10M" and "$12M" as near identical |
| Section-level blocks | A newly added Item is one finding, not dozens of bullets |
| Code detects, LLM only phrases | Recall does not depend on a model-selected sample |
| Quote anchoring instead of an entailment judge | Deterministic and free. The earlier judge passed 24/24 on one-sided premises |
| Label `quote_anchored`, not "verified" | The check proves the quote exists, nothing more |
| Batched summaries | One bad JSON response no longer loses every summary |
| Output capped at 10 blocks | 100+ excerpt-only blocks and dozens of citations are not usable by a reader |

## Configuration

`configs/agents.yaml`, `drift:` block. Defaults in `DriftConfig` match unless noted.

| Key | Default | Meaning |
|---|---|---|
| `sections` | `["1A", "1C"]` | Items loaded when `section_hint` is empty or not in this list |
| `match_threshold` | 0.80 | Minimum cosine to pair sentences |
| `absorb_threshold` | 0.88 | Cosine above which an unmatched sentence counts as reworded |
| `pair_overlap` | 0.25 | Minimum content-word Jaccard to pair |
| `absorb_overlap` | 0.50 | Overlap needed in the absorb band |
| `unchanged_ratio` | 0.93 | SequenceMatcher ratio at or above which a pair is unchanged |
| `rescue_threshold` | 0.70 | Cosine for pairing a removed and a new unit |
| `rescue_overlap` | 0.20 | Jaccard for the rescue pairing |
| `max_summaries` | 10 | Blocks sent to the model |
| `summary_batch_size` | 5 | Blocks per model call |
| `excerpt_chars` | 600 | Excerpt length per side in the prompt |
| `prompt_token_budget` | 5000 | Currently unused after batching |

The query-relevance weight is the constant `_REL_WEIGHT = 6.0` in `drift_agent.py`. All thresholds are **untuned**: no threshold has been calibrated against labelled data. Raising `max_summaries` is limited by the provider's tokens-per-minute cap.

Items 3 (Legal Proceedings) and 7 (MD&A) are **not** currently loaded. Adding them to `sections` is possible but untested. MD&A is large and number-heavy, so expect higher latency and many numeric-only blocks.

## Observed behaviour

Five filing pairs, FY2022 → FY2023, one run each. Single runs: variance is unknown, so treat timings as rough.

| Company | Prior / current sentences | Identical | Change blocks | Numeric-only | Anchored / unverified (of 10) | Drift stage |
|---|---|---|---|---|---|---|
| Tesla | 375 / 356 | 303 | 44 | 12 | 7 / 3 | ~22 s |
| NVIDIA | 316 / 368 | 139 | 122 | 2 | 8 / 2 | ~39 s |
| Apple | 327 / 310 | 253 | 49 | 16 | 7 / 3 | ~24 s |
| Meta | 618 / 664 | 485 | 115 | 1 | 8 / 2 | ~53 s |
| Microsoft | 388 / 386 | 302 | 68 | 8 | 9 / 1 | ~25 s |

Drift-stage time is measured from server trace timestamps. The `[DRIFT-TIMING]` log on earlier runs showed that sentence alignment (embedding on CPU) dominates (NVDA: detect 32.7 s, relevance 10.2 s, LLM 9.6 s), not the LLM call.

Across the five runs, 39 of 50 attempted summaries passed the quote check and 11 did not.

Queries that surfaced real changes include: NVIDIA's removed February 2022 security-incident paragraph, Meta's added EU consent / no-ads plan and July 2023 adequacy decision, Microsoft's removed Privacy Shield text, and Tesla's removed NLRB paragraph.

## Known limitations

These are observed, not hypothetical.

1. **Quote anchoring does not prove a summary.** A summary can pass the check while claiming more than its quote shows. Examples from a manual read of the runs: Apple (summary mentions "replaces related reporting obligations" with a quote that covers only "banned"), Microsoft (summary mentions "AI-driven augmentation" and "expanded harms" with quotes that cover only environmental regulation and datasets), Meta ("removes COVID-19 references" with a quote that does not show removal). A quote also cannot show a reordering.
2. **False removals from reworded text.** Tesla's FY2022 semiconductor-shortfall sentence was reworded in FY2023 but is reported as removed. Tesla's "latent defects" software sentence and its debt-covenant wording also appear as separate removed and new blocks. The rescue pass (step 7) did not collapse these: Tesla block count only fell from 46 to 44. The rescue thresholds were never calibrated.
3. **Page footers can leak into findings.** The footer regex handles one format (`N Table of Contents`). Apple's format (`Apple Inc. | 2023 Form 10-K | 16`) is not covered: a footer-only Item 1C chunk was ranked first as a section-level addition, and a footer fragment produced an anchored "heading changed" finding. Each filer formats footers differently.
4. **Query relevance is a ranking boost, not a filter.** In the NVIDIA cybersecurity query, roughly four of the ten listed blocks were off-topic (COVID, export licensing, AI ethics, China gaming oversight).
5. **Trivial rewordings can rank as changes.** Example: Microsoft "Applying these laws" → "How these laws … apply". Meta's EU consent plan was listed twice.
6. **Sentence-level alignment is noisy on heavily rewritten sections.** Only 44% of NVIDIA's prior-year sentences are identical, versus 81% for Tesla. It is unknown whether this is real rewriting, reflow, or thresholds that are too strict.
7. **`unverified` blocks lose their summary.** About 22% of attempted summaries failed the check. The reader still sees the excerpt, but no explanation.
8. **Latency scales with section size.** Meta (618 / 664 sentences) was the slowest. Sentence embeddings are recomputed on every request.
9. **Ranking is a heuristic.** Do not describe it as materiality.
10. **Injection defense on drift is untested end to end.** It moved from quarantine to per-block withholding. The injection evaluation script has not been rerun on drift queries.

## Evaluation

Not done:

- **Gold set.** Needs hand labelling from the 10-Ks (not from tool output): about 10 real changes and about 5 sentences that look removed but are reworded or moved. Tesla's semiconductor, latent-defects and covenant pairs are starting negatives.
- **Threshold calibration.** Needs each block's nearest cosine to the other year. It is computed in `detect_drift`; set `FINDOC_DRIFT_DUMP=<path>` to dump the report and blocks to a file for calibration.
- **Unit tests.** Only the original Phase 1 tests were ever confirmed passing (28). Tests for the current alignment and agent code have not been confirmed run. `Block.as_dict()` and `DriftFinding` gained a `numeric_only` field, and `DriftConfig` gained `rescue_*` and `summary_batch_size`, so exact-equality tests will need updating. Supervisor drift tests may need an embedder with meaningful cosines (a hashing fake embedder gives arbitrary ones).
- **`scripts/run_eval.py`** targets the removed Phase 1 agent and fails on the drift section. Port or delete that section.
- **Other consumers** of the old report shape (`findings_passed`, `findings_flagged`, `citation_accuracy`) may exist in `api/main.py`, `scripts/` and `src/findocgpt/eval/`. Grep before relying on them.

## Roadmap

In rough priority order:

1. Generalize footer stripping (or detect repeated footer lines per filing) and exclude footer-only chunks from section-level blocks.
2. Build the gold set, dump `nearest` values, then tune `match_threshold`, `absorb_threshold`, `rescue_*` and `_REL_WEIGHT`.
3. Cap quote length in `_verify` (the prompt asks for 8 to 25 words, but the check has no upper bound).
4. Add a relevance cutoff for topic queries instead of ranking only.
5. Align by risk-factor heading (paragraph level) rather than by sentence. Item 1A is organized under headings, so this would give roughly tens of units per filing instead of hundreds, cleaner new/removed decisions, fewer split rewrites, and much cheaper embedding.
6. Cache sentence embeddings per filing instead of recomputing per request.
7. Evaluate Items 3 and 7.

## Change history

| Phase | What | Outcome |
|---|---|---|
| 1 | Deterministic lexical sentence alignment, one LLM call plus one judge call per candidate | Superseded. Biased toward the first unmatched sentences in document order; the judge could not test absence; fragment "sentences" from chunk and page boundaries |
| 2 | Embedding alignment, stitched sections, block-level report, single LLM call, code-side quote check | Replaced Phase 1 |
| 2.1 | Page-number stripping, block size cap, stricter quote check, query-relevance ranking, honest status labels, `partial_result` | Labels and page-number handling fixed. Detection accuracy not improved |
| 2.2 | Rescue pass, numeric-only bucket, tighter prompt, `[DRIFT-TIMING]` logs | Numeric-only bucket and timing logs useful. Rescue pass had little effect |
| 2.3 | Batched summaries, relevance weight 3.0 → 6.0, top-10 display, one citation per side, numeric-only count line, honest answer header | Current state. Output is readable; no whole-call JSON failure in five runs |

Files involved: `agents/drift_alignment.py`, `agents/drift_agent.py`, `agents/supervisor.py`, `agents/evidence_guard.py`, `agents/synthesis.py` (`_build_answer_from_drift_report`), `agents/answer_verifier.py`, `storage/postgres_store.py` (`get_chunks_for_filings_by_item`), `configs/agents.yaml`. No database reset or re-ingestion is needed; all drift code reads the existing `chunks` table. The chunker has no overlap between chunks, so joining child chunks in id order rebuilds each section exactly.

## What this project does and does not claim

Supported by runs on five filing pairs:

- Detection is done in code, across the whole of each loaded section, with new, removed and changed categories.
- Every listed finding carries chunk ids and an excerpt.
- Model summaries are labelled by whether their quote was found verbatim in the filing.
- Each block is screened for prompt injection before it reaches the model.

Not claimed:

- Accuracy, recall, precision or false-removal rate.
- That a `quote_anchored` summary is true.
- Legal or financial materiality of any change.
- Coverage of Items 3 or 7.
- Any speedup relative to earlier internal versions. -->









# Drift Agent

Year-over-year disclosure comparison for SEC 10-K filings in `findocgpt`.

Handles `query_type == "drift"` only, for example: *"How did Tesla's Item 1A risk-factor language change between fiscal 2022 and fiscal 2023?"* Entity resolution, query decomposition, year resolution and the QA pipeline (hybrid retrieval, numeric verification, LLM synthesis, entailment) are separate. See [ARCHITECTURE.md](ARCHITECTURE.md) for those.

Last updated: 2026-11-01.

**How this document was produced.** It was written from reading `agents/drift_agent.py`, `agents/year_resolution.py`, `agents/query_decomposer.py`, `agents/supervisor.py`, `agents/evidence_guard.py`, `agents/synthesis.py`, `agents/answer_verifier.py`, `agents/output_guard.py`, `security/chunk_sanitizer.py` and `api/main.py`, plus the previous version of this file. Nothing was executed except the test suites (2026-11-02, see Evaluation) and two extra drift runs listed under Observed behaviour. Statements are tagged where it matters:

- **Code**: read directly in the source above.
- **Docs**: carried over from the previous version of this file or from run output, not re-derived. This covers everything about `agents/drift_alignment.py` (sentence splitting, alignment, thresholds, ranking formula, footer stripping), which was not re-read, and all timings and counts in [Observed behaviour](#observed-behaviour).
- **Inference**: reasoned from the code, not measured.

## Contents

1. [Status](#status-candidate-change-finder-not-a-verified-diff)
2. [End-to-end flow](#end-to-end-flow)
3. [How drift differs from a normal query](#how-drift-differs-from-a-normal-query)
4. [Stage 1: detection](#stage-1-detection)
5. [Stage 2: ranking](#stage-2-ranking)
6. [Stage 3: screening, summaries and the quote check](#stage-3-screening-summaries-and-the-quote-check)
7. [What the user receives](#what-the-user-receives)
8. [Design choices](#design-choices)
9. [Configuration](#configuration)
10. [Degraded modes](#degraded-modes)
11. [Security](#security)
12. [Observed behaviour](#observed-behaviour)
13. [Known limitations](#known-limitations)
14. [Evaluation](#evaluation)
15. [Roadmap](#roadmap)
16. [Change history](#change-history)
17. [Files](#files)
18. [What this project does and does not claim](#what-this-project-does-and-does-not-claim)

## Status: candidate-change finder, not a verified diff

The drift agent detects candidate changes between two filings, ranks them with a heuristic, and summarizes the top ones with an LLM. Detection, ranking, the injection screen, the summary check and the final answer text are all done in code. The LLM only phrases one-sentence summaries.

It is **not** validated for accuracy. No gold set exists, so no recall, precision or false-removal figure is claimed anywhere in this repo. See [Known limitations](#known-limitations) for concrete failure examples and [Evaluation](#evaluation) for what is missing.

## End-to-end flow

```mermaid
flowchart TD
    Q["POST /research<br/>sanitize_query on the question"] --> ER["entity_resolution<br/>company_query or LLM extraction → CIK"]
    ER --> QD["query_decomposer (LLM)<br/>drift only if comparison lists 2+ periods<br/>otherwise downgraded to general<br/>any LLM or JSON failure → general"]
    QD -->|"no CIK"| X1["resolution_failed → END"]
    QD --> YR["year_resolution<br/>each stated year must be ingested<br/>missing year → optional auto-ingest + retry message<br/>no years stated → two most recent ingested"]
    YR -->|"fewer than 2 years"| X2["END: partial_result, answer = null"]
    YR --> RT["retrieval<br/>load EVERY child chunk of Items 1A / 1C<br/>for every resolved year, no ranking"]
    RT --> EG["evidence_guard<br/>returns immediately for drift"]
    EG --> DA["drift_agent<br/>compares the last two resolved years"]
    DA -->|"report"| SY["synthesis<br/>answer text assembled in code<br/>no LLM call"]
    DA -->|"missing side or alignment error"| SYP["synthesis<br/>'Could not compare the selected filings: reason'"]
    SY --> AV["answer_verifier<br/>reshape statuses into verification_report<br/>no re-checking"]
    SYP --> AV
    AV --> OG["output_guard<br/>step 1 only: leak or injection echo → SAFE_REFUSAL"]
    OG --> OUT["response: answer, citations,<br/>verification, partial_result"]
```

Facts behind the diagram:

- **Decomposer (Code).** `query_type == "drift"` with fewer than two entries in `comparison` is downgraded to `general` and the `section_hint` becomes `1A`. A drift-style question the model fails to parse becomes a normal QA answer. The user is not told. Drift sub-queries are generated but the drift retrieval path ignores them. `year_kind` is forced to `fiscal`, so there is no calendar-year widening.
- **Year resolution (Code).** Drift needs two confirmed years. With no years stated it takes `pg.get_ingested_years(cik)[:2]`. That assumes the store returns years newest first, which was not verified here. A stated year that is not ingested triggers a background ingest only when `ENABLE_INGEST=1`, and the request ends with a retry message. The node does **not** reject more than two years and does not check that the two years are adjacent.
- **Retrieval (Code).** `item_keys` is `[section_hint]` when the hint is one of the configured sections, otherwise all of them. It loads every child chunk for **every** resolved year, even if more than two were requested. A year with no chunks sets `partial_result`.
- **Fiscal year convention (Code).** `fiscal_year` is the calendar year of the period end date. For a company whose fiscal year ends in January, "fiscal 2023" here means the period ending January 2023.

## How drift differs from a normal query

| Stage | General / numeric query | Drift query |
|---|---|---|
| Retrieval | Hybrid search, rerank, top-K | Whole sections, no ranking |
| `evidence_guard` | Quarantine and conflict check | Skipped (quarantine would punch holes that read as false additions and removals) |
| `numeric_verification` | Runs for numeric queries | Skipped |
| Synthesis | LLM, or code for fully XBRL-covered numeric queries | Code only, from the drift report |
| Entailment judge | Per prose claim | Not used. Replaced by the quote check |
| Relevance gate | LLM call | Not used |
| `answer_verifier` | Checks claims | Reshapes drift statuses, no re-checking |
| `output_guard` | Steps 1 to 4 | Step 1 only |
| LLM calls | Decomposer, synthesis, relevance, judge | Entity extraction (only if no `company_query`), decomposer, 2 summary batches for 10 blocks, plus retries |
| `partial_result` | When something failed | Almost always set (see limitation 13) |

## Stage 1: detection

Source: **Docs** for the algorithm (`drift_alignment.py`), **Code** for the call site in `drift_agent.py`.

```mermaid
flowchart TD
    C["child chunks per Item and year"] --> ST["stitch by parent_idx, child_idx<br/>strip page footers and line wraps"]
    ST --> SP["split into sentences<br/>abbreviation guard, 6 words minimum<br/>each sentence records every chunk it spans"]
    SP --> EM["embed with bge-small on CPU<br/>dedupe, L2-normalise"]
    EM --> EX{"identical after<br/>year normalisation?"}
    EX -->|"yes"| UN["unchanged"]
    EX -->|"no"| PR["greedy pairing<br/>cosine ≥ match_threshold<br/>and Jaccard ≥ pair_overlap"]
    PR --> CK{"SequenceMatcher ratio < unchanged_ratio<br/>or non-year numbers differ?"}
    CK -->|"yes"| CHG["changed"]
    CK -->|"no"| UN
    PR --> UM["unmatched sentence"]
    UM --> AB{"anything in the whole other year with<br/>cosine ≥ absorb_threshold<br/>and Jaccard ≥ absorb_overlap?"}
    AB -->|"yes"| RW["reworded or moved<br/>counted, not reported"]
    AB -->|"no"| RN["removed (prior side)<br/>or new (current side)"]
    RN --> RS["rescue pass<br/>pair removed with new in the same Item<br/>cosine ≥ rescue_threshold<br/>and Jaccard ≥ rescue_overlap"]
    RS --> CHG
    CHG --> BL["merge neighbouring same-category units<br/>gap ≤ 1, at most 4 units per block<br/>a whole Item in one year = one section-level block"]
    RN --> BL
    BL --> NO{"figures differ<br/>but wording does not?"}
    NO -->|"yes"| NUM["numeric_only<br/>sorted last, never summarized"]
    NO -->|"no"| TXT["text block"]
```

Notes:

- **Why whole sections.** Absence cannot be shown from a ranked sample.
- **Why stitch first.** Chunk and page boundaries otherwise create fake sentences. The chunker has no overlap, so joining child chunks in id order rebuilds each section exactly.
- **Absence is tested against the whole other year**, not against one candidate sentence. A sentence is only `new` or `removed` if nothing in the other year resembles it.
- **The rescue pass had little effect in practice** (Tesla's block count went from 46 to 44). Its thresholds were never calibrated.
- **Cost.** Sentences are embedded on CPU on every request and nothing is cached. This dominates latency.
- **Items 1A and 1C.** Item 1C only became mandatory for fiscal years ending on or after 2023-12-15. **Inference:** a comparison that spans that boundary will report 1C as one section-level "new" block. A filing that predates it has no 1C chunks.

## Stage 2: ranking

Blocks are ranked by a heuristic, not by legal materiality (**Docs**):

```
score = 1.0 (changed: 0.6 + mean delta)
      + log1p(words) / 2
      + 0.15 × risk-keyword hits (cap 10)
      + 3.0 if section-level
      + _REL_WEIGHT × normalised query-to-block cosine
```

`_REL_WEIGHT = 6.0` (raised from 3.0). Numeric-only blocks sort after every text block.

**Code details on the relevance term.** The query and each block's first 600 characters (`prior + current`) are embedded together with `embed_documents`, so the query gets **no** BGE query prefix. Cosines are min-max normalised across the blocks of this request. The least relevant block always gets 0 and the most relevant gets the full weight, whatever the absolute similarity. There is no cutoff, so relevance only reorders. After sorting, blocks are renamed `b0, b1, ...`, so a block id is its rank.

## Stage 3: screening, summaries and the quote check

```mermaid
flowchart TD
    RK["ranked blocks b0, b1, ...<br/>numeric_only last"] --> HS{"injection screen on both sides<br/>contains_injection_signal or detect_injection"}
    HS -->|"hostile"| WH["withheld_injection<br/>excerpts replaced by a placeholder"]
    HS -->|"clean"| NOF{"numeric_only?"}
    NOF -->|"yes"| US["unsummarized<br/>'numeric-only update'"]
    NOF -->|"no"| EL["eligible"]
    EL --> LIM{"within the first<br/>max_summaries (10) eligible?"}
    LIM -->|"no"| US2["unsummarized<br/>'ranked below the summary limit'"]
    LIM -->|"yes"| BA["batches of 5<br/>excerpts cut to 600 chars per side<br/>one LLM call per batch, one retry"]
    BA -->|"batch failed twice"| US3["unsummarized<br/>rationale holds the error"]
    BA --> JS["JSON list of id, summary, quote"]
    JS --> NE{"entry returned<br/>for this block?"}
    NE -->|"no"| UV["unverified<br/>'model returned no entry'"]
    NE -->|"yes"| VF{"_verify"}
    VF -->|"every check passes"| QA["quote_anchored"]
    VF -->|"any check fails"| UV2["unverified<br/>rationale holds the failed check"]
```

### The summary call

The system prompt tells the model: the category was chosen by code, do not re-decide it, use only facts in the excerpts, write no figure that is not in them, describe only the sentence the quote comes from, and return strict JSON `{"id", "summary", "quote"}`. Excerpt text is also covered by the shared instruction-hierarchy note. The model sees only blocks that passed the injection screen.

A failed batch (parse error or exception, after one retry) loses only its own blocks. Every exception inside `_summarize` is caught, so an LLM outage during drift does **not** return a 502. It produces an excerpt-only answer with `partial_result` set. Rate-limit sleeps and retries inside `groq_client.py` can still make the request slow first.

### `_verify` (Code)

A summary is `quote_anchored` only if all of these hold:

| Check | Rule |
|---|---|
| Summary present | Non-empty string |
| Summary length | At most 60 words (the prompt asks for 35) |
| Quote present | A string |
| Quote length | 5 to 35 words after normalisation (the prompt asks for 8 to 25) |
| One sentence | No sentence boundary inside the quote |
| `changed` blocks | The quote must contain a content word that differs between the two sides |
| Verbatim | After normalisation the quote appears in the shown excerpt: prior side for `removed`, current side for `new`, either side for `changed` |
| Figures | Every number in the summary appears in the shown excerpts (as extracted by `drift_alignment.numbers`) |

**What this proves:** the quote exists in the filing text that was shown to the model. **What it does not prove:** that the summary follows from the quote, that the block is a true change, or that a reordering happened.

## What the user receives

The answer is assembled in `synthesis._build_answer_from_drift_report`. Layout:

```
Candidate disclosure changes between fiscal 2022 and fiscal 2023, detected
automatically by comparing sentences of the loaded sections. Not exhaustive.
Ranking is a size / keyword / query-relevance heuristic, not legal materiality.
Summaries are checked only for a verbatim quote in the filing, not for accuracy.
- (removed, 1A) <summary> Source: "<quote>" prior [chunk_id: ...]
- (new, entire section, 1C) <summary> Source: "<quote>" current [chunk_id: ...]
- (changed, 1A) Excerpt: "<excerpt>" [unverified: summary failed quote check] prior [...]; current [...]
- (new, 1A) Excerpt (not summarized): "<excerpt>" current [chunk_id: ...]
(N further lower-ranked blocks were detected but are not shown.)
(M numeric-only updates, figures changed but wording did not, are not shown.)
Coverage: X prior / Y current sentences compared; ... A found quote shows the text
exists in the filing; it does not prove the summary is accurate or that the block
is a true change.
```

- The list shows the top **10 non-numeric** blocks (`_MAX_DRIFT_LISTED = 10`, hard-coded in `synthesis.py`). This is separate from `max_summaries`. Raising `max_summaries` does not show more blocks.
- Each block cites **one** chunk id per side (the first), even though a block can span several chunks.
- `citations` holds those same first-chunk ids for every listed block that was not withheld.

### Block statuses

| Status | Meaning |
|---|---|
| `quote_anchored` | Model summary passed the quote check. The quote exists in the filing. The summary is **not** proven accurate |
| `unverified` | The summary failed the quote check, or the model returned no entry for the block. The raw excerpt is shown instead |
| `unsummarized` | No summary was attempted (below the limit, or numeric-only) or the summary call failed after retry (the error is in the rationale) |
| `withheld_injection` | The text failed the injection screen and was not shown |

### API contract

`/research` returns `answer`, `citations`, `verification`, `partial_result` and `partial_result_reason`. `answer_verifier` reshapes each finding into a `verification_report` entry, but the HTTP schema (`VerificationItem` in `api/main.py`) keeps only four fields.

| Field | In `verification_report` | In the HTTP response |
|---|---|---|
| `claim_id` (block id) | yes | yes |
| `cited_chunk_id` (first current chunk, else first prior) | yes | yes |
| `label` (`quote_anchored`, `unverified`, `detected_not_summarized`, `withheld_injection`) | yes | yes |
| `passed` (true only for `quote_anchored`) | yes | yes |
| `category`, `prior_chunk_ids`, `current_chunk_ids`, `evidence_quote` | yes | **dropped** |
| Failure `rationale` (why a quote check failed or a call errored) | **no**, not copied by the reshape | no |

The rationale and the full report are on `state["report"]` and `state["drift_findings"]`. **Inference:** they appear in the per-query trace under `data/traces/`. The answer text itself carries the quote, category, section and chunk id for every anchored block.

## Design choices

| Choice | Reason |
|---|---|
| Whole-section loading | A ranked sample cannot show that language is absent from another year |
| Embedding alignment | Lexical overlap cannot tell a reworded sentence from a deleted one |
| Absence tested against the entire other year | Judging one sentence in isolation cannot establish absence |
| Stitch before sentence splitting | Chunk and page boundaries otherwise create fake sentences |
| Number-diff rule on high-cosine pairs | Embeddings rate "$10M" and "$12M" as near identical |
| Section-level blocks | A newly added Item is one finding, not dozens of bullets |
| Code detects, LLM only phrases | Recall does not depend on a model-selected sample |
| Final answer built in code | The model cannot add claims, citations or caveats to the answer |
| Quote anchoring instead of an entailment judge | Deterministic and free. The earlier judge passed 24/24 on one-sided premises |
| Label `quote_anchored`, not "verified" | The check proves the quote exists, nothing more |
| Batched summaries | One bad JSON response no longer loses every summary |
| Output capped at 10 blocks | 100+ excerpt-only blocks and dozens of citations are not usable by a reader |
| `evidence_guard` skipped | Dropping chunks would create fake additions and removals. Injection defense moved to per-block withholding |

## Configuration

`configs/agents.yaml`, `drift:` block, read by `load_drift_config`. Defaults in `DriftConfig` match unless noted. The rest of `agents.yaml` (`llm:`, `ablation:`) is not read.

| Key | Default | Meaning |
|---|---|---|
| `sections` | `["1A", "1C"]` | Items loaded when `section_hint` is empty or not in this list |
| `match_threshold` | 0.80 | Minimum cosine to pair sentences |
| `absorb_threshold` | 0.88 | Cosine above which an unmatched sentence counts as reworded |
| `pair_overlap` | 0.25 | Minimum content-word Jaccard to pair |
| `absorb_overlap` | 0.50 | Overlap needed in the absorb band |
| `unchanged_ratio` | 0.93 | SequenceMatcher ratio at or above which a pair is unchanged |
| `rescue_threshold` | 0.70 | Cosine for pairing a removed and a new unit |
| `rescue_overlap` | 0.20 | Jaccard for the rescue pairing |
| `max_summaries` | 10 | Blocks sent to the model |
| `summary_batch_size` | 5 | Blocks per model call |
| `excerpt_chars` | 600 | Excerpt length per side in the prompt |
| `prompt_token_budget` | 5000 | Unused after batching |

**Constants in code, not config:**

| Constant | Value | Where |
|---|---|---|
| `_REL_WEIGHT` | 6.0 | `drift_agent.py` |
| `_MAX_DRIFT_LISTED` | 10 | `synthesis.py` |
| Displayed excerpt length | 300 chars per side | `drift_agent._display_excerpt` |
| Summary words / quote words | 60 / 5 to 35 | `drift_agent._verify` |
| Attempts per summary batch | 2 | `drift_agent._summarize` |

All thresholds are **untuned**: none has been calibrated against labelled data. Raising `max_summaries` is also limited by the provider's tokens-per-minute cap.

Items 3 (Legal Proceedings) and 7 (MD&A) are **not** loaded. Adding them to `sections` is possible but untested. MD&A is large and number-heavy, so expect higher latency and many numeric-only blocks.

**Debugging aids:** set `FINDOC_DRIFT_DUMP=<path>` to dump the report and all blocks (including nearest-cosine data) to a JSON file. A `[DRIFT-TIMING]` line (detect, relevance, LLM seconds) is logged at WARNING level on every request.

## Degraded modes

| Situation | Behaviour |
|---|---|
| Decomposer LLM or JSON failure | Falls back to `general`. Drift never runs, no notice |
| `comparison` has fewer than 2 entries | Downgraded to `general` |
| No CIK | `resolution_failed`, graph ends |
| A stated year is not ingested | Optional background ingest, graph ends with a retry message, `answer` is null |
| Fewer than 2 confirmed years | Graph ends, `answer` is null, `partial_result` with a reason |
| More than 2 years confirmed | Not rejected. All years are loaded, only the last two are compared |
| One side has no chunks, or alignment raises | `drift_agent` sets `report = None`. Synthesis answers "Could not compare the selected filings: <reason>." |
| A summary batch fails twice | Its blocks become `unsummarized` with the error. Others are unaffected |
| Every summary call fails (LLM outage) | Excerpt-only answer, `partial_result`, no 502 |
| Hostile block | `withheld_injection`, excerpts replaced by a placeholder |
| Answer matches a leak marker or the "ignore previous instructions" regex | `output_guard` step 1 replaces the **whole** answer with `SAFE_REFUSAL` and clears the report and citations |

## Security

- **Per-block injection screen (Code).** `contains_injection_signal` (from `provenance_wrapper`) and `chunk_sanitizer.detect_injection` run on both sides of every block. Hostile blocks never reach the model. The sanitizer normalises NFKC, zero-width characters and a hand-picked set of about 35 Cyrillic and Greek lookalikes, then applies about 17 English regexes.
- **Instruction hierarchy.** The summary prompt carries the shared note that excerpts are untrusted.
- **Output guard step 1 only.** Substring match on a fixed marker list plus one regex, over the final answer. It is all or nothing.
- **Model output is not screened** beyond the quote check and step 1.
- **Not covered:** self-entailing injections written as plain facts with no imperative language, non-English payloads, paraphrased leaks.
- **Untested end to end.** Defense moved from quarantine to per-block withholding, and the injection evaluation script has not been rerun on drift queries. The existing injection eval drives the drift agent with a fake entailment checker.

## Observed behaviour

**Docs, not re-run.** Five pairs FY2022 → FY2023 plus two FY2021 → FY2023 runs, one run each. Single runs: variance is unknown, so treat timings as rough.

| Company | Prior / current sentences | Identical | Change blocks | Numeric-only | Anchored / unverified (of 10) | Drift stage |
|---|---|---|---|---|---|---|
| Tesla | 375 / 356 | 303 | 44 | 12 | 7 / 3 | ~22 s |
| NVIDIA | 316 / 368 | 139 | 122 | 2 | 8 / 2 | ~39 s |
| Apple | 327 / 310 | 253 | 49 | 16 | 7 / 3 | ~24 s |
| Meta | 618 / 664 | 485 | 115 | 1 | 8 / 2 | ~53 s |
| Microsoft | 388 / 386 | 302 | 68 | 8 | 9 / 1 | ~25 s |

Drift-stage time was measured from server trace timestamps. The `[DRIFT-TIMING]` log showed that sentence alignment (embedding on CPU) dominates (NVIDIA: detect 32.7 s, relevance 10.2 s, LLM 9.6 s), not the LLM call.

Across the five runs, 39 of 50 attempted summaries passed the quote check and 11 did not.

Queries that surfaced real changes include: NVIDIA's removed February 2022 security-incident paragraph, Meta's added EU consent / no-ads plan and July 2023 adequacy decision, Microsoft's removed Privacy Shield text, and Tesla's removed NLRB paragraph.

## Known limitations

Tags: **Docs** observed in earlier runs, **Code** read in source, **Inference** reasoned but not measured.

**Detection and ranking**

1. **False removals from reworded text (Docs).** Tesla's FY2022 semiconductor-shortfall sentence was reworded in FY2023 but is reported as removed. Tesla's "latent defects" software sentence and its debt-covenant wording also appear as separate removed and new blocks. The rescue pass did not collapse these.
2. **Page footers can leak into findings (Docs).** The footer regex handles one format (`N Table of Contents`). Apple's format (`Apple Inc. | 2023 Form 10-K | 16`) is not covered: a footer-only Item 1C chunk was ranked first as a section-level addition, and a footer fragment produced an anchored "heading changed" finding.
3. **Query relevance is a ranking boost, not a filter (Docs, Code).** In the NVIDIA cybersecurity query, roughly four of the ten listed blocks were off-topic (COVID, export licensing, AI ethics, China gaming oversight). Because the boost is min-max normalised per request, the least relevant block always gets 0 and the most relevant always gets the full weight.
4. **Trivial rewordings can rank as changes (Docs).** Microsoft "Applying these laws" → "How these laws … apply". Meta's EU consent plan was listed twice.
5. **Sentence-level alignment is noisy on heavily rewritten sections (Docs).** Only 44% of NVIDIA's prior-year sentences are identical, versus 81% for Tesla. It is unknown whether this is real rewriting, reflow, or thresholds that are too strict.
6. **Ranking is a heuristic (Docs).** Do not describe it as materiality.
7. **Latency scales with section size (Docs).** Meta (618 / 664 sentences) was the slowest. Sentence embeddings are recomputed on every request.
8. **Boundary effects (Inference).** A comparison spanning the Item 1C mandate yields a section-level "new" block for 1C.

**Summaries and verification**

9. **Quote anchoring does not prove a summary (Docs).** A summary can pass while claiming more than its quote shows. Apple's summary mentions "replaces related reporting obligations" with a quote that covers only "banned". Microsoft's mentions "AI-driven augmentation" and "expanded harms" with quotes that cover only environmental regulation and datasets. Meta's "removes COVID-19 references" has a quote that does not show removal. A quote also cannot show a reordering.
10. **`unverified` blocks lose their summary (Docs).** About 22% of attempted summaries failed the check. The reader still sees the excerpt, but no explanation.
11. **The reader sees less than the check saw (Code).** The quote is verified against excerpts cut to 600 characters per side. The displayed excerpt in the report is cut to 300. The answer prints the full quote, so a quote can come from text the reader never sees in the excerpt.
12. **Prompt and check disagree (Code).** The prompt asks for summaries of at most 35 words and quotes of 8 to 25 words. The check accepts 60 and 5 to 35.
13. **Only the first chunk per side is cited (Code).** A block can span several chunks and an excerpt can cross a chunk boundary, but `citations` and the inline tag name one chunk per side.

**Pipeline and API**

14. **Silent downgrade to `general` (Code).** A decomposer failure, or a `comparison` list under two entries, runs normal QA for a question the user meant as drift.
15. **More than two years (Code).** `year_resolution` confirms every stated year that is ingested and `drift_agent` compares `years[-2:]`. The earlier years are ignored silently, while retrieval still loads their full sections. Years are also not required to be adjacent.
16. **`partial_result` is almost always true (Code).** It is set when any block is numeric-only (1 to 16 per filing in the runs above), when any detected block lies beyond the summary limit, when any summary failed, or when any block was withheld. It does not distinguish a clean run from a degraded one, and "answered and not partial" is meaningless for drift.
17. **Failure reasons are not exposed (Code).** The HTTP `verification` array drops `category`, chunk id lists and `evidence_quote`, and the reshape never copies the rationale (see [API contract](#api-contract)).
18. **Query embedded without a BGE prefix (Code, Inference).** `embed_documents` is used for the query and the blocks. It may be fine for a symmetric comparison and may be weaker than `embed_query`. Untested.
19. **Output guard is all or nothing (Code).** One match on a leak marker anywhere in the answer replaces every finding with `SAFE_REFUSAL`.
20. **`year_resolution` assumes newest-first ordering (Inference).** The default of `get_ingested_years(cik)[:2]` was not checked against the store.
21. **Injection defense is untested end to end** (see [Security](#security)).

## Evaluation

Not done:

- **Gold set.** Needs hand labelling from the 10-Ks (not from tool output): about 10 real changes and about 5 sentences that look removed but are reworded or moved. Tesla's semiconductor, latent-defects and covenant pairs are starting negatives.
- **Threshold calibration.** Needs each block's nearest cosine to the other year. It is computed in `detect_drift`. Set `FINDOC_DRIFT_DUMP=<path>` to dump it.
- **Unit tests.** Only the original Phase 1 tests were ever confirmed passing (28). Tests for the current alignment and agent code have not been confirmed run. `Block.as_dict()` and `DriftFinding` gained a `numeric_only` field, and `DriftConfig` gained `rescue_*` and `summary_batch_size`, so exact-equality tests need updating. Supervisor drift tests may need an embedder with meaningful cosines (a hashing fake gives arbitrary ones).
- **`scripts/run_eval.py`** targets the removed Phase 1 agent and fails on the drift section. Port or delete that section.
- **Other consumers** of the old report shape (`findings_passed`, `findings_flagged`, `citation_accuracy`) may exist in `api/main.py`, `scripts/` and `src/findocgpt/eval/`. Grep before relying on them.
- **Latency on a warm cache, variance across runs, and the effect of footer stripping** are unmeasured.

## Roadmap

In rough priority order:

1. Generalize footer stripping (or detect repeated footer lines per filing) and exclude footer-only chunks from section-level blocks.
2. Build the gold set, dump `nearest` values, then tune `match_threshold`, `absorb_threshold`, `rescue_*` and `_REL_WEIGHT`.
3. Make the quote check and the prompt agree. `_verify` caps quotes at 35 words and summaries at 60, while the prompt asks for 25 and 35. Lower the caps or relax the prompt.
4. Add a relevance cutoff for topic queries instead of ranking only.
5. Reject or explicitly handle more than two years in `year_resolution`, and require or report non-adjacent pairs.
6. Align by risk-factor heading (paragraph level) rather than by sentence. Item 1A is organized under headings, so this would give roughly tens of units per filing instead of hundreds, cleaner new and removed decisions, fewer split rewrites, and much cheaper embedding.
7. Cache sentence embeddings per filing instead of recomputing per request.
8. Make `partial_result` informative: a structured list of reasons, so a clean drift run is distinguishable from a degraded one.
9. Return `category`, chunk id lists, `evidence_quote` and the failure rationale in the HTTP `verification` array.
10. Show the same excerpt length the quote check used, or check against the displayed length.
11. Evaluate Items 3 and 7.

## Change history

| Phase | What | Outcome |
|---|---|---|
| 1 | Deterministic lexical sentence alignment, one LLM call plus one judge call per candidate | Superseded. Biased toward the first unmatched sentences in document order; the judge could not test absence; fragment "sentences" from chunk and page boundaries |
| 2 | Embedding alignment, stitched sections, block-level report, single LLM call, code-side quote check | Replaced Phase 1 |
| 2.1 | Page-number stripping, block size cap, stricter quote check, query-relevance ranking, honest status labels, `partial_result` | Labels and page-number handling fixed. Detection accuracy not improved |
| 2.2 | Rescue pass, numeric-only bucket, tighter prompt, `[DRIFT-TIMING]` logs | Numeric-only bucket and timing logs useful. Rescue pass had little effect |
| 2.3 | Batched summaries, relevance weight 3.0 → 6.0, top-10 display, one citation per side, numeric-only count line, honest answer header | Current state. Output is readable; no whole-call JSON failure in five runs |

## Files

| Path | Role |
|---|---|
| `agents/drift_alignment.py` | Sentence splitting, alignment, blocks, `detect_drift` (not re-read for this version) |
| `agents/drift_agent.py` | Orchestration, relevance ranking, injection screen, summary batches, `_verify` |
| `agents/supervisor.py` | Full-section loader in `make_retrieval_node`, routing |
| `agents/year_resolution.py` | Year confirmation, auto-ingest trigger, default two years |
| `agents/query_decomposer.py` | Drift classification and the 2-entry `comparison` guard |
| `agents/evidence_guard.py` | Returns immediately for drift |
| `agents/synthesis.py` | `_build_answer_from_drift_report`, display cap of 10 |
| `agents/answer_verifier.py` | Reshapes statuses into `verification_report` |
| `agents/output_guard.py` | Step 1 only for drift |
| `security/chunk_sanitizer.py`, `security/provenance_wrapper.py` | Injection screen |
| `storage/postgres_store.py` | `get_chunks_for_filings_by_item` |
| `configs/agents.yaml` | `drift:` block |

No database reset or re-ingestion is needed. All drift code reads the existing `chunks` table.

## What this project does and does not claim

Supported by the code and by runs on five filing pairs:

- Detection is done in code, across the whole of each loaded section, with new, removed and changed categories.
- Every listed finding carries chunk ids and an excerpt.
- Model summaries are labelled by whether their quote was found verbatim in the filing excerpt shown to the model.
- Each block is screened for prompt injection before it reaches the model.
- The final answer text is assembled in code. The model cannot add claims or citations to it.

Not claimed:

- Accuracy, recall, precision or false-removal rate.
- That a `quote_anchored` summary is true.
- Legal or financial materiality of any change.
- Coverage of Items 3 or 7.
- That a drift answer with `partial_result = false` is more reliable than one with it set.
- Any speedup relative to earlier internal versions.