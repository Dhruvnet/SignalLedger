# FinDocGPT — Architecture

How the system is built and why. For install and usage, see README.md. For the drift agent in depth, see DRIFT_AGENT.md. Defects and risks are tracked in one place only: IMPROVEMENTS.md.

## Contents

1. Overview and goals
2. System diagram
3. Runtime and startup
4. Data model and storage
5. Ingestion pipeline
6. Query pipeline (the graph)
7. Retrieval
8. Generation
9. Verification
10. Drift agent
11. Security model
12. LLM usage and rate limits
13. Request lifecycle
14. Key design decisions and trade-offs
15. Configuration and tunables
16. Evaluation
17. Error handling and degraded modes
18. Performance and scaling
19. Deployment
20. Known issues
21. Limitations and future work
22. File map

## 1. Overview and goals

FinDocGPT answers questions about a single company's SEC 10-K filings and refuses to present unchecked output as fact. It optimizes for groundedness over fluency: every answer carries citations, numbers are cross-checked against an independent source, and anything that fails a check is flagged rather than silently dropped.

Query types handled (Code: `agents/query_decomposer.py`):

| Type | Example | Core mechanism |
|---|---|---|
| numeric | "Net income in fiscal 2023?" | Text extraction vs XBRL dual path; code-written answer when XBRL is available |
| general | "What did they say about supply chain risk?" | Hybrid retrieval, LLM synthesis, per-claim entailment |
| drift | "How did Item 1A change between FY2022 and FY2023?" | Whole-section embedding alignment, candidate changes clustered into topic groups, quote-anchored summaries |

Optimized for: answer correctness and auditability on a small corpus. Not optimized for: latency, cost, throughput, or breadth.

Non-goals (as built):

- More than one company per request. The API rejects it with a 422.
- Forms other than 10-K / 10-K/A.
- Authentication, multi-tenancy, rate limiting.
- Horizontal scaling. Several components hold process-local state.
- Real-time data. Everything comes from ingested filings plus live XBRL lookups.

**A note on "agentic".** The pipeline is a fixed LangGraph with LLM calls at defined points. No node chooses tools or loops. `configs/agents.yaml` lists per-agent tool names, but no tool is ever registered (see section 11). It is a deterministic workflow with LLM steps, not an autonomous agent system. That is a reasonable design for this problem, but the word "agentic" overstates it.

## 2. System diagram

Diagrams in this file were rebuilt from node labels; verify them against the code before copying them elsewhere.

```mermaid
flowchart LR
    subgraph Client
        C[curl / frontend :3000]
    end
    subgraph API[FastAPI process, single worker]
        R[POST /research]
        RS[POST /research/stream SSE]
        I[POST /ingest, GET /ingest/id]
        O[GET /coverage, /chunks, /health]
        G[Compiled LangGraph<br/>built once at startup]
        subgraph Models[In-process models, CPU, loaded at startup]
            E[bge-small-en-v1.5]
            X[ms-marco MiniLM-L-6 cross-encoder]
            B[BM25Okapi index<br/>cached in memory]
        end
        R --> G
        RS --> G
        I --> ING[ingest_filing]
    end
    subgraph Stores
        PG[(PostgreSQL 16<br/>SOURCE OF TRUTH)]
        PC[(Pinecone<br/>child vectors, derived)]
        BJ[bm25_index.json<br/>derived]
        RAW[data/raw<br/>cached filing HTML]
        TR[data/traces<br/>per-query JSON]
        CA[data/cache<br/>embedding cache, not active]
    end
    subgraph External
        GQ[Groq LLM API]
        SEC[SEC EDGAR<br/>HTML, submissions, XBRL companyconcept]
        GM[Gemini, eval judge only]
    end
    C --> R
    C --> RS
    C --> I
    C --> O
    G --> PG
    G --> PC
    G --> B
    G --> GQ
    G --> SEC
    G --> TR
    ING --> SEC
    ING --> PG
    ING --> PC
    ING --> BJ
    ING --> RAW
```

**Design rule (Code):** Postgres is authoritative. Pinecone and the BM25 JSON are derived and are rebuilt per filing from Postgres content, never from a re-scrape. `reconcile_filing` compares all three after every ingest.

## 3. Runtime and startup

Everything heavy is built once in FastAPI's lifespan handler (`api/main.py`) and stored on `app.state`:

1. `SentenceTransformerEmbedder` constructed, then warmed with a dummy query so weights load now.
2. `PostgresStore`, `PineconeStore`, `BM25Store` (loads the whole JSON into memory).
3. `CrossEncoderReranker` loaded and warmed with a real inference pass.
4. One Groq `call_llm` closure via `build_groq_call_llm()`, and one `LLMJudgeEntailmentChecker` built on that same closure.
5. `build_graph(...)` compiled into `app.state.compiled_graph`.
6. Orphan cleanup: any `pending`/`ingesting` row left by a previous process is marked `failed` ("interrupted by server restart").

Dependency failures at step 1 to 3 raise at startup instead of on the first request. There is no readiness probe beyond `GET /health`, which only touches Postgres.

Process-local state (why one worker only):

| State | Where | Consequence with >1 worker |
|---|---|---|
| In-flight ingest set | `api/main.py::_active_ingests` | Workers disagree on what is running; orphan cleanup on one worker fails another's live ingests |
| BM25 index and cache | `retrieval/sparse.py::_cached_index`, `BM25Store._data` | Each worker has its own copy; ingest in one is invisible to the others |
| SEC CIK to ticker map | `api/main.py::_sec_cik_to_ticker` | Harmless duplication |

## 4. Data model and storage

### 4.1 Postgres (`storage/schema.sql`)

| Table | Purpose | Notes |
|---|---|---|
| `ingested_filings` | One row per filing | `status`: pending, ingesting, complete, partial, failed. `UNIQUE(cik, accession_number)`. `error TEXT` added by ALTER. |
| `chunks` | Parent and child chunks | `chunk_type` is parent or child. `parent_chunk_id` self-FK (`ON DELETE SET NULL`). `content`, `token_count`, `metadata JSONB`. FK to filing with `ON DELETE CASCADE`. |
| `reconciliation_log` | History of three-store comparisons | `status` is clean or partial, with counts and a `details JSONB` |

Indexes: `chunks(filing_id)`, `chunks(parent_chunk_id)`, `ingested_filings(status)`. There is no full-text or trigram index; `concept_search` uses `LIKE '%keyword%'` scans (see 7.4).

`schema.sql` is applied by Docker's init mechanism only on the first start of an empty volume. `PostgresStore.apply_schema` also exists.

### 4.2 Chunk identity

IDs are deterministic strings (Code, `ingestion/chunker.py`):

```
parent:  {filing_id}:{item_key}:parent:{p_idx:04d}
child:   {filing_id}:{item_key}:child:{p_idx:04d}:{c_idx:04d}
```

The same ID is used in Postgres, Pinecone and BM25, which is what makes reconciliation a set comparison. `filing_id` is the Postgres serial, so wiping the database and re-ingesting changes every ID.

### 4.3 Pinecone

- Child chunks only. Vector dimension 384.
- Metadata per vector: `filing_id`, `chunk_type`, `item_key`, `section_title`, plus every scalar value from the chunk metadata (`cik`, `ticker`, `fiscal_year`, `form`, `accession_number`, `parsing_confidence`).
- The index is not created by the code. Metric and index settings are whatever you chose in the console.
- Upserts go in batches of 100. `delete_filing` deletes by `filing_id` metadata filter.
- Listing a filing's vectors uses a zero-vector filtered query with `top_k=10_000`, because Pinecone has no list-by-filter call. Inference: how a zero vector behaves depends on the index metric. It has evidently worked for the author, but it is a workaround worth testing on any new index.

### 4.4 BM25

A single JSON file (`BM25_INDEX_PATH`, default `data/processed/bm25_index.json`) mapping `chunk_id` to `{filing_id, tokens}`. The whole file is rewritten on every `write_chunks` and `delete_filing`. The tokenizer is `[a-z0-9]+` over lowercased text, duplicated in `storage/bm25_store.py` and `retrieval/sparse.py` and required to stay identical. The `BM25Okapi` object is built in memory from this data on the first sparse search (see the cache bug, IMPROVEMENTS A1).

### 4.5 Local caches

- `ingestion/sec_client.py` caches fetched filing HTML under `data/raw/` so re-ingestion never re-hits SEC for the same document.
- `data/cache/embeddings.sqlite3` is the intended sentence-embedding cache (key: sha256 of model name + text, value: float32 bytes). It is gitignored. **It is never created**, because the code that writes it sits under the wrong class (see 5.4).

## 5. Ingestion pipeline

```mermaid
flowchart TD
    T[POST /ingest, scripts/run_ingestion.py,<br/>or year_resolution auto-trigger] --> M[fiscal_year_matcher.match_fiscal_year<br/>by reportDate; paginated submissions fallback]
    M --> IF[ingest_filing]
    IF --> Q{existing status = complete?}
    Q -->|yes| SK[skipped]
    Q -->|no| UP[upsert row, status ingesting]
    UP --> FP[fetch_and_parse html_parser<br/>sections, tables, parsing_confidence<br/>HTML cached on disk]
    FP --> XB[best-effort XBRL revenue + net income<br/>returned in result only, not persisted]
    XB --> CH[chunk_parsed_filing<br/>parent + child; parent emitted before its children]
    CH --> EM[embed child chunks only]
    EM --> PW[pg.delete_chunks_for_filing, pg.write_chunks]
    PW --> DW[pc.delete_filing + bm25.delete_filing<br/>pc.write_chunks + bm25.write_chunks]
    DW --> W[wait up to 30 s for Pinecone visibility, poll 1 s]
    W --> RC[reconcile_filing<br/>child ids: Postgres vs Pinecone vs BM25]
    RC -->|clean| OK[status complete]
    RC -->|mismatch| PA[status partial]
    IF -->|any exception| FA[status failed]
```

Details that matter:

- `fiscal_year = filing.report_date.year` (single rule for all companies).
- Chunker token counting is a whitespace word count (`_approx_token_count`), with constants for parent 1200–2000 and child 300–500 "tokens".
- Embedder model name `BAAI/bge-small-en-v1.5` is a constructor default in `embedder.py`; queries get the BGE instruction prefix, documents do not.
- Chunk id shape (from regexes in `synthesis.py`): `{filing_id}:{item_key}:child:{n}:{m}` and `{filing_id}:{item_key}:parent:{n}`, e.g. `39:1:child:0002:0003` appears in a retriever comment.
- Reconciliation result is appended to `reconciliation_log` every time.

### 5.1 Filing lookup

`fiscal_year_matcher.match_fiscal_year` selects the 10-K by `reportDate`, not filing date. It handles 10-K/A amendments (preference is a flag and the choice is logged), and falls back to paginated `filings.files` when a filing has aged out of the ~1000-entry `filings.recent` window. The stored `fiscal_year` is `filing.report_date.year`, the calendar year of the period end. For a company whose fiscal year ends in January, "FY2024" in this system means the period ending January 2024. The query side compensates with a heuristic (`year_kind`, 6.2).

### 5.2 Parsing (`ingestion/html_parser.py`)

Splits the 10-K HTML into Items (1, 1A, 1B, 1C, 2, 3, 4, 5, 6, 7, 7A, 8, 9, 9A, 9B, 9C, 10 to 16). Hard-won behaviors, each documented as a past bug in the module docstring:

- **Table of contents duplicates.** SEC filings list every Item twice. The parser detects TOC-shaped lines and resolves matches with a last-occurrence fallback.
- **Cross-references misread as headings.** A header-shape filter (short, title-cased, at most 20 title words) rejects sentences like "as discussed in Item 1C of this report".
- **Split headers.** Line breaks are inserted only at block-level tags, so a header kerned with inline `<span>` tags does not split mid-word.
- **Tables** are serialized to pipe-delimited rows, with currency and percent cell fragments merged.
- **Confidence scoring.** `CORE_ITEMS = {1A, 3, 7}` gate `parsing_confidence`; a core section under 150 characters is treated as TOC leakage. Item 1C is deliberately excluded from the floor, since it only became mandatory for fiscal years ending on or after 2023-12-15. A paragraph-fallback `full_text` pseudo-item exists for low-confidence filings.

Known consequence (Docs): filings ingested before a parser fix keep their old table text. `numeric_verification.py` says so explicitly. Re-ingest after parser changes.

### 5.3 Chunking (`ingestion/chunker.py`)

Two levels, built per Item:

1. Split the section into sentences with a deliberately simple regex.
2. Greedily window sentences into parents of 1200 to 2000 units.
3. Window each parent's sentences into children of 300 to 500 units.
4. Emit each parent immediately before its children (the FK ordering `PostgresStore.write_chunks` relies on).

Properties:

- No overlap between chunks. Concatenating a section's children in ID order reconstructs it exactly, which the drift agent depends on.
- The unit is whitespace-separated words, not tokens. The code says so (`_approx_token_count`), but `configs/embedding.yaml` claims `tokenizer: cl100k_base` and "sizes in tokens". Neither is true of the running code. See IMPROVEMENTS B9.
- The final window of a section is kept even if under the minimum; an oversized single sentence becomes its own window.
- Inference: `_window_sentences` only closes a window at `>= max_tokens`, so the minimum is effectively never enforced mid-section.

### 5.4 Embedding (`ingestion/embedder.py`)

`BAAI/bge-small-en-v1.5`, 384-dim, local CPU. BGE is asymmetric: queries get the prefix `"Represent this sentence for searching relevant passages: "`, documents get none. The prefix is centralized in `embed_query`. The model name and prefix are hardcoded in `embedder.py`; `embedding.yaml` duplicates them but is not read. Embeddings are not explicitly normalized (`encode(..., convert_to_numpy=True)` with default settings), which is fine for a cosine index and worth remembering for a dot-product one.

**Embedding cache (Diff, 2026-11-05, broken).** A SQLite cache was added so the drift agent would not re-embed the same sentences on every request: `_CACHE = Path("data/cache/embeddings.sqlite3")`, `_key` (sha256 of `model_name + "\x00" + text`), and an `embed_documents` that batches lookups in groups of 500, encodes only the misses, stores float32 blobs, and returns lists. The block was inserted directly under `class EmbedderError(Exception): pass`, indented into that class. So:

- `SentenceTransformerEmbedder.embed_documents` is unchanged and uncached.
- If the `EmbedderError` method were ever called it would fail (`model_name`, `_ensure_loaded` and `_model` do not exist on an exception class).
- The cache file is never created, and 228 passing unit tests did not notice.

Fix: move `_CACHE`, `_key` and the cache-aware `embed_documents` into `SentenceTransformerEmbedder`, replace its existing `embed_documents`, and add a test that two identical calls encode once. Cached vectors are keyed by model name, so changing the model name invalidates them automatically; they are not keyed by any normalisation setting.

### 5.5 Write order and consistency

The order is chosen so a crash leaves a recoverable state:

1. Delete the filing's old Postgres chunks, write new ones.
2. Delete the filing's Pinecone vectors and BM25 rows, write new ones.
3. Poll Pinecone (1 s interval, 30 s timeout) until all expected IDs are visible. Timeout does not raise, because a missing vector and a lagging one look identical; reconciliation decides.
4. `reconcile_filing` compares Postgres child IDs against Pinecone and BM25, checking missing and extra IDs in both directions. Any mismatch gives `partial`. Every run is logged to `reconciliation_log`.
5. Status becomes `complete` only on a clean reconcile.

`complete` filings are skipped. `partial` and `failed` are rebuilt from scratch. `chunk_count` stores parents plus children; reconciliation counts children only.

### 5.6 XBRL at ingest time

`_best_effort_xbrl_context` fetches revenue and net income from SEC and returns them in `IngestionResult.xbrl_context`. No code persists or reads this value. The numeric verifier fetches XBRL live at query time. The ingest-time calls appear to be dead weight. See IMPROVEMENTS C6.

### 5.7 SEC etiquette

`sec_client.py` sends a required User-Agent (`SEC_USER_AGENT` or `SEC_EDGAR_USER_AGENT`), throttles to about 120 ms between requests, and retries with exponential backoff on 429 (`configs/retrieval.yaml` lists 5 retries and a 2 s base, but that `sec_api` block is not read; check `sec_client.py` for the values actually used).

## 6. Query pipeline (the graph)

Built in `supervisor.build_graph()`. Entry: `entity_resolution`.

```mermaid
flowchart TD
    REQ[request] --> ER[entity_resolution<br/>company_query or LLM extraction, resolve to CIK]
    ER -->|resolved_cik is None| RF[resolution_failed<br/>partial_result=True]
    RF --> END1[END]
    ER --> QD[query_decomposer<br/>LLM: type, concepts, section_hint,<br/>years, sub_queries max 3, search_hint]
    QD --> YR[year_resolution<br/>years to ingested filings<br/>may call trigger_ingest_fn]
    YR -->|partial_result| END1
    YR --> RT[retrieval]
    RT -->|query_type = drift| DA[drift_agent]
    RT -->|numeric / general| EG[evidence_guard<br/>code only]
    EG --> NV[numeric_verification<br/>no-op unless numeric]
    NV --> SY[synthesis]
    DA --> SY
    SY --> AV[answer_verifier<br/>then apply_output_guard]
    AV --> END2[END]
```

Code note: drift skips `numeric_verification`. The supervisor (`agents/supervisor.py`) contains roughly 500 lines of commented-out earlier versions above the live code; the live `build_graph` starts near line 880. `synthesis.py` and `answer_verifier.py` also carry commented-out earlier drift builders next to the live ones.

### 6.1 State (`agents/state.py`)

One `FinDocState` TypedDict flows through every node. Key fields:

| Group | Fields |
|---|---|
| Input | `query`, `company_query` |
| Resolution | `resolved_cik`, `company_name`, `resolved_years`, `resolution_error`, `year_resolution_error`, `year_kind` |
| Decomposition | `query_type`, `sub_queries`, `sub_query_years`, `concept`, `concepts`, `section_hint`, `search_hint`, `search_all_years` |
| Evidence | `evidence_pack` (`{"chunks": [...]}`; drift adds sections), `conflicts`, `demoted_chunk_ids`, `quarantined_chunks` |
| Verification | `numeric_verifications`, `prose_claims`, `verification_report`, `citation_checks` |
| Drift | `report` (since 2.4: `years_compared`, `groups`, `numeric_only`, `coverage`), `drift_candidates`, `drift_coverage`, `drift_findings` (no longer read by synthesis or the verifier) |
| Output | `answer`, `citations`, `partial_result`, `partial_result_reason` |
| Plumbing | `trigger_ingest_fn`, `agent_trace`, `_debug_*` |

`partial_result` is the system's way of saying "I did not fully succeed". It is set by at least a dozen different conditions (section 17).

### 6.2 Node by node

**entity_resolution.** If the caller gave `company_query`, resolve it; otherwise one LLM call extracts a company mention from the question. Either way `cik_resolver.resolve` validates against SEC's `company_tickers.json`, so a hallucinated name fails resolution instead of matching the wrong company. Class A/B share tickers map to one CIK.

**query_decomposer.** One LLM call returns JSON: `comparison`, `query_type`, `concept(s)`, `section_hint`, `years`, `sub_queries`, `search_hint`, `search_all_years`. Code then post-processes:

- `query_type` outside the three allowed values becomes `general`.
- `drift` requires at least two items in `comparison`, otherwise it is downgraded to `general` (structural check, not trusting the LLM).
- `concepts` are filtered to the keys of `numeric_verifier.CONCEPTS` (six). Anything else is dropped.
- Sub-queries are capped at 3. Drift sub-queries are built by `_decompose_drift`.
- Years are cleaned with regexes. `year_kind` is `fiscal` or `calendar`, set by regexes for "calendar year", month-date phrases, and "fiscal"/"FY".
- On LLM or JSON failure it falls back to regex year extraction and `general`.

**year_resolution.** Owns the "do we have enough years" decision. Drift needs 2 confirmed years, everything else 1. For `year_kind = calendar`, year Y may map to FY Y or Y+1 (off-cycle fiscal years). If a year is missing and `trigger_ingest_fn` is present in state, it starts a background ingest and returns a partial result telling the caller to retry in 30 to 60 s. With no years stated: drift defaults to the two most recent ingested years, other types to the most recent (or all with `search_all_years`). The calendar widening is explicitly a heuristic; exact mapping needs the company's fiscal year-end month.

**retrieval.** Described in section 7. For drift it bypasses ranking and loads whole sections.

**evidence_guard.** Non-drift only: runs `quarantine_chunks` (injection scrub) and `find_conflicts` (cross-chunk contradiction finder). If every chunk is quarantined the request becomes a partial result.

**numeric_verification.** Numeric queries only, and only if the decomposer produced a concept. Runs `verify_numeric_claim` per (concept, year) over the evidence chunks of that year, excluding chunks demoted by the conflict check unless that leaves nothing. Details in 9.1.

**drift_agent.** Section 10.

**synthesis, answer_verifier.** Sections 8 and 9.

### 6.3 Auto-ingest from /research

`run_query` puts the API's `_trigger_ingest` closure into `state["trigger_ingest_fn"]`; `year_resolution` calls it for missing years. It is a no-op returning an error unless `ENABLE_INGEST=1`. This works today. The commented-out `trigger_ingest` parameter in `build_graph` is a leftover from an earlier wiring; the live path reads it from state.

## 7. Retrieval

`retrieval/retriever.py::retrieve` is the orchestrator. `supervisor.make_retrieval_node` calls it once per (year, sub-query) task, in a thread pool of at most 4 workers.

```mermaid
flowchart TD
    F[filters: cik, fiscal_year, optional item_key] --> AL[resolve allowed filing_ids and chunk_ids, Postgres]
    AL --> D[Dense: Pinecone top 40, metadata filter]
    AL --> S[Sparse: BM25 top 40, post-score filing filter]
    AL --> CL[Concept lookup, numeric only, SQL LIKE]
    D --> BF[backstop filters: filing_id, item_key]
    S --> BF
    BF --> RRF[RRF fusion k=60]
    RRF --> MG[merge: concept hits FIRST]
    CL --> MG
    MG --> T20[top 20 candidates]
    T20 --> FR[fetch child + parent rows]
    FR --> CE[cross-encoder: score CHILD text]
    CE --> DD[dedupe per parent, pin concept hits]
    DD --> TK[top-K: 5 default, 6 drift, 8 numeric]
```

### 7.1 Scoping is enforced three times

1. Pinecone metadata filter (`cik`, `fiscal_year`, optionally `item_key`).
2. A post-filter in `retrieve` against the Postgres-resolved `allowed_filing_ids` and `allowed_chunk_ids`. This is needed because BM25 has no metadata at all.
3. A final check in the retrieval node that every chunk's filing belongs to `resolved_cik`. A mismatch logs `[SCOPING BUG]` and drops the chunk. This is described in the code as unreachable unless there is a regression.

### 7.2 Dense and sparse legs

Dense: embed the query with the BGE prefix, query Pinecone. Sparse: tokenize, `BM25Okapi.get_scores` over the entire in-memory corpus, zero out other filings with `np.isin`, take the top-k with score > 0. Both run concurrently (2 threads).

### 7.3 Fusion and rerank

- RRF, `score = sum(1 / (60 + rank))` across both lists, top 20 candidates (`post_fusion_top_n`).
- Candidates are expanded to child and parent rows. The cross-encoder scores the child text (it truncates at 512 tokens, which would waste a 1200 to 2000 unit parent). It scores against `rerank_query` (the sub-query without the search hint), while the retrieval legs use the hint-augmented query.
- Results are deduplicated per parent, keeping the best child, then concept hits are pinned first, then slots fill by rerank score up to `final_top_k`.
- Synthesis receives the parent text (with a focus window around the matched child, `_focus_text`).
- Reranker inference is serialized with a lock and is CPU-bound.

Top-K by type (`retrieval.yaml`): default 5, drift 6, numeric 8. When `search_all_years` is set, per-year K shrinks to `max(2, 8 // n_years)` so total evidence fits the synthesis budget.

### 7.4 Numeric concept lookup

For numeric queries with a concept, `sparse.concept_search` runs a SQL `LIKE '%keyword%'` over child chunks of the allowed filings, with per-concept keyword lists (for example `net income`, `net earnings`). Ordering is `chunk_id` (a string sort), `LIMIT 20`, or `LIMIT 5` with a section hint that floats matching sections first. It exists so "numeric queries MUST find the sentence even if embeddings fail". Properties worth knowing:

- Hits are placed ahead of all fused hits, and are exempt from the `final_top_k` cut, so a numeric query can return more than K chunks (bounded by 20 candidates, then by the synthesis cap of 7).
- Because ordering is by `chunk_id` and not relevance, in a filing with many "revenue" mentions the relevant table row may not be among the first 20. The reranker only reorders what this query returns.
- It opens a new Postgres connection per call using `psycopg` (v3) and `POSTGRES_DSN`, bypassing `PostgresStore`.
- The keyword map has 11 concepts, but the decomposer only emits the 6 in `CONCEPTS`, so `interest_expense`, `total_assets`, `total_liabilities`, `stockholders_equity` and `shares_outstanding` are unreachable today.

### 7.5 Multi-year and general-query behavior

- Sub-queries naming their own years only search those filings; calendar queries also allow Y+1.
- Chunks are ranked per (year, sub-query) and interleaved by rank, so one year cannot crowd out the rest.
- For general queries with a `section_hint` (a guess, not a fact), the node runs a section-filtered search, then also a whole-filing search, merges by best rerank score, and trims. If the year-scoped search returns nothing, it retries across all ingested years for that CIK, since a year mentioned in a question is often the event year, not the filing year.
- Each chunk is stamped with its filing's real fiscal year from Postgres, because broadened searches can pull in other years.

## 8. Generation

### 8.1 Evidence budget

`MAX_SYNTHESIS_CHUNKS = 7`, `MAX_CHUNK_CHARS = 2600`, `MAX_EVIDENCE_CHARS = 9000`. The constants are sized to the Groq on-demand limit of 8000 tokens per minute (stated in a code comment): system prompt about 2.3k tokens, 2048 output tokens, plus evidence. On a 413 "prompt too large" the node retries once with half the evidence and 4 chunks.

### 8.2 Prompt construction

- Chunks are wrapped in `<retrieved_data untrusted="true" chunk_id="...">` and the system prompt tells the model that tagged content is evidence, never instructions.
- Real chunk IDs are replaced by short aliases in the prompt and mapped back afterwards. This stops the model mangling long IDs.
- Year blocks are annotated, so multi-year tables stay unambiguous. A conflict block lists chunk pairs the conflict finder flagged, and the prompt tells the model to report the conflict instead of resolving it with outside knowledge.
- If numeric verifications exist, a `STRUCTURED_XBRL_FACTS` block lists XBRL values whose status is not VERIFIED (VERIFIED values are already in the chunks). A separate `DERIVED_FACTS` block carries code-computed year-over-year changes (`derived_change_lines`), so the LLM never does its own arithmetic.
- Chunks demoted by the conflict check are removed from the prompt. Items 9A, 9B, 15 and 1C are also dropped unless the query matches `auditor|exhibit|internal control|cybersecurity`.
- The prompt is also written to `data/traces/last_synthesis_prompt.txt` on every request, unconditionally.

### 8.3 Deterministic numeric answers

If a numeric query has an XBRL value (VERIFIED or UNVERIFIED with a Path B value) for every requested (concept, year), `_deterministic_numeric_answer` writes the answer in code: "`<Concept>` for fiscal `<Y>` was `<$value>`. [xbrl: `<concept>` FY`<Y>`]" plus increase or decrease with percent. The LLM callable is swapped for a lambda that returns that string, so the same post-processing runs with no model involved.

### 8.4 Post-processing and citation format

Citations are inline tags: `[chunk_id: <id>]` for filing text and `[xbrl: <concept> FY<year>]` for structured facts. After generation the node:

- normalizes unicode hyphens and spaces and converts full-width bracket variants,
- resolves aliases and repairs near-miss chunk IDs,
- marks citations to chunk IDs that were never in the evidence as invalid,
- propagates a trailing citation to uncited sentences,
- retries once if a sentence carries two citations (the prompt demands one fact per sentence, one citation per sentence),
- extracts `ProseClaim`s, merges claims that cite the same chunk, and for XBRL-cited claims substitutes the verified source chunk when the numeric verifier found one.

If no claims could be extracted, or the answer says "Not found in the provided filings", the result is flagged `partial_result`.

Drift answers skip all of this. They are built by `_build_answer_from_drift_report` (section 10).

## 9. Verification

Numbers and prose are verified by different mechanisms on purpose. Arithmetic facts have a second source (SEC XBRL), only partly independent (see 9.1). Prose has none, so it gets an entailment check. In the answer path three steps call an LLM: synthesis, the entailment judge and the relevance gate. Everything else is code.

### Answer defences (general and numeric queries)

```mermaid
flowchart TD
    EP[evidence_pack] --> QC[quarantine_chunks<br/>NFKC + zero-width + confusable normalisation, regex<br/>scrub sentences, drop chunk at 40% removed]
    QC --> FC[find_conflicts<br/>same fiscal year, different chunks<br/>Items 7/7A/8 win; loser is demoted]
    FC --> NV[numeric_verification<br/>Path A filing text vs Path B XBRL<br/>demoted chunks excluded from Path A]
    NV --> Q{numeric query and an XBRL value<br/>for every concept-year?}
    Q -->|yes| CW[code writes the answer<br/>cites xbrl concept FYyear]
    Q -->|no| LL[LLM answers from provenance-wrapped chunks<br/>demoted chunks are not in the prompt]
    LL --> CR[citation repair<br/>labels to real chunk ids, repair ids, mark invalid ids,<br/>propagate trailing citation, merge claims per chunk,<br/>VERIFIED xbrl cites to source chunk]
    CW --> AV[answer_verifier]
    CR --> AV
    AV --> X1[xbrl / numeric_verified claims<br/>to xbrl_claim_verdict]
    AV --> X2[prose claims to check_citations_batch<br/>overlap gate, figure gate, LLM judge]
    AV --> RG[relevance gate LLM<br/>parallel with X2, only when prose claims exist]
    X1 --> MK[inline unverified markers<br/>conflicting-evidence and uncited flags<br/>relevance failure gives Not found answer]
    X2 --> MK
    RG --> MK
    MK --> OG[output_guard, see 9.6]
```

| Layer | Type | On failure |
|---|---|---|
| `sanitize_query` (API and synthesis) | code | injected sentences removed |
| `quarantine_chunks` | code | sentences scrubbed, chunk dropped at 40% payload |
| `find_conflicts` | code | non-authoritative side demoted, other side flagged |
| Numeric dual path | code + SEC API | status (see 9.1) |
| Synthesis | LLM, or code for fully XBRL-covered numeric queries | n/a |
| Citation repair | code | invalid ids replaced with `[unverified: bad citation id]` |
| Overlap and figure gates | code | claim fails, inline marker |
| Entailment judge | LLM | claim fails, inline marker |
| Relevance gate | LLM | fails open |
| `output_guard` | code | refuse, replace, or drop sentences |

### 9.1 Numeric dual path

```mermaid
flowchart TD
    CF[concept + fiscal year] --> PA[Path A: filing text<br/>table row first, then prose<br/>closest figure to keyword]
    CF --> PB[Path B: SEC companyconcept<br/>tag fallback chain<br/>annual 350-380 day facts]
    PA --> CMP[compare]
    PB --> CMP
    CMP -->|both, within tolerance| V[VERIFIED]
    CMP -->|both, outside tolerance| CE[CONFLICTING_EVIDENCE]
    CMP -->|one path only| UV[UNVERIFIED]
    CMP -->|neither| IE[INSUFFICIENT_EVIDENCE]
```

**Path A** (`verification/numeric_verifier.py`) reads retrieved chunks. Chunks with a "Total ..." row are tried first. Table rows are tried before free prose. It handles:

- Table-level unit declarations ("in millions"), skipping units that belong to shares or an "except" clause.
- The figure closest to the concept keyword, so "net sales were $X and net income was $Y" does not return $X.
- Footnote markers, (loss) qualifiers, header years above the table, and column selection by fiscal year.
- A per-concept `line_requires` list (for example `interest_capitalized` lines must also mention "interest").

**Path B** (`ingestion/xbrl_client.py`) calls SEC `companyconcept` over an ordered tag fallback chain. It keeps only annual-duration facts (350 to 380 days) from 10-K and 10-K/A forms whose period ends in the requested year, and takes the most recently filed one. Concepts with a Path B fetcher: revenue, net income, interest income, interest capitalized, operating cash flow. `cash_equivalents` is text-only, so it can never reach VERIFIED.

When the first tag's value differs from Path A by more than 0.01%, `_closest_xbrl_fact` tries the concept's other tags and picks the closest (NetIncomeLoss vs ProfitLoss). That fixes mismatched tag semantics but makes the two paths less independent.

Tolerance: agree if within 1% relative or $100,000 absolute. These are default arguments in `verify_numeric_claim` and `xbrl_claim_verdict`. `verification.yaml` also lists them but the code does not read it.

UNVERIFIED and INSUFFICIENT_EVIDENCE are honest outcomes, not failures to work around. `partial_result` is set when an answer rests only on single-source XBRL.

For numeric queries where every concept-year has an XBRL value with status VERIFIED or UNVERIFIED, code writes the answer, including period changes, and the LLM is not called. CONFLICTING_EVIDENCE always goes through the LLM, which sees the conflicting status in the prompt.

### 9.2 Prose claims: entailment

```mermaid
flowchart TD
    CC[claim + cited chunk] --> G1{Gate 1: topical overlap<br/>at least 2 shared content words}
    G1 -->|fail| N1[neutral, marked unverified]
    G1 -->|pass| G2{Gate 2: figure presence<br/>dollar, scaled or percent figures must appear in the chunk<br/>or be a difference / pct change of grounded figures}
    G2 -->|fail| N2[flagged]
    G2 -->|pass| J[LLM judge: entail, neutral or contradict<br/>cites numbered premise lines]
    J -->|entail with valid lines| P[pass; quote rebuilt from those lines]
    J -->|entail with no valid line| FL[flagged with that label]
    J -->|neutral / contradict| FL
```

Claims are judged in parallel, up to four at a time. Only `entail` passes. Failures stay in the answer (policy: flag, do not regenerate) with an inline `[unverified: <label>]` marker. Company names in claims are normalised to "the Company" before judging.

The judge sees each chunk exactly as synthesis saw it (`synthesis_views`), plus code-computed change lines for chunks that Path A verified, so the premise matches the claim's basis.

`rationale` and `evidence_quote` are kept in `verification_report` in server state and the trace. The `/research` response schema (`VerificationItem`) exposes only `claim_id`, `cited_chunk_id`, `label` and `passed`.

### 9.3 XBRL-claim verdicts

`verification/xbrl_verdict.py` maps `[xbrl: ...]` and `numeric_verified:` claims to the numeric verifier's real status. It also checks that the claim's own figure matches the fact, a same-concept peer year, or the difference between two of them. These claims never go through the judge.

| Status | Verdict | Marker |
|---|---|---|
| VERIFIED | `numeric_verified`, passes | none |
| CONFLICTING_EVIDENCE | `numeric_conflicting` | flagged |
| UNVERIFIED | `single_source_xbrl` | flagged |
| INSUFFICIENT_EVIDENCE | `insufficient_evidence` | flagged |
| figure does not match the fact | `claim_number_mismatch` | flagged |

### 9.4 Answer-relevance gate

`check_answer_relevance` (one LLM call, in parallel with the judge) asks whether the answer addresses the question given the evidence scope. It targets silent scope substitution, such as answering a segment question with consolidated figures.

- Not relevant: the answer is replaced with "Not found in the provided filings. (...)" and `partial_result` is set.
- Relevant but scope mismatch: a "Note:" line is prepended.
- It fails open: an exception or parse error returns "relevant".
- It does not run when the answer has no prose claims (for example XBRL-only numeric answers).

### 9.5 Conflict check

`verification/conflict_check.py` (no LLM) pairs similar sentences from different chunks of the same fiscal year. It flags them when their $ or % figures are disjoint or their negation polarity differs. Table rows are skipped, at most four pairs are kept, and contradictions phrased in very different words are not paired.

When one side is in Item 7, 7A or 8 and the other is not, the other side is demoted:

- It is excluded from Path A input and from the synthesis prompt.
- It stays in `evidence_pack`, so the verifier and output guard still see its text.

Other conflicts are shown to the LLM as a CONFLICTING_EVIDENCE block, and an entailed claim touching a conflicting sentence is flagged conflicting evidence.

### 9.6 Output guard

`agents/output_guard.py` wraps the verifier node and runs on every normal return, for every query type. No LLM.

```mermaid
flowchart TD
    A[answer] --> E{empty?}
    E -->|yes| R0[return unchanged]
    E -->|no| S1{1. internal prompt text or<br/>injected instruction in the answer?}
    S1 -->|yes| SR[SAFE_REFUSAL<br/>report and citations cleared]
    S1 -->|no| DQ{drift query?}
    DQ -->|yes| R1[return]
    DQ -->|no| S2{2. VERIFIED values exist, answer states dollar amounts,<br/>none match any VERIFIED value?}
    S2 -->|yes| CA[replace with canonical answer<br/>one sentence per VERIFIED concept-year<br/>RETURN: steps 3 and 4 do not run]
    S2 -->|no| S3[3. remove sentences with figures<br/>absent from all evidence]
    S3 -->|nothing left| X[treated as empty result]
    S3 --> S4{4. WITHHOLD_ON_ALL_FAIL=1<br/>and every report entry failed?}
    S4 -->|yes| WH[withhold]
    S4 -->|no| R2[return answer]
```

- **Leak / echo.** Case-insensitive substring match against a fixed marker list, plus a regex for "ignore previous instructions" and "system prompt".
- **Numeric override.** Replaces the whole answer, not just the figure. Sets `partial_result`.
- **Grounding.** Every figure with `$`, a unit word, `%`, a comma group or a decimal must match a number anywhere in the evidence: chunk text, focus text, synthesis views, XBRL values, computed change lines. A difference or pct change of two grounded figures in the same sentence passes. Bare integers are not checked.
- **All-failed withhold.** Off by default, because judge false negatives would hide correct answers. When off, all-failed answers ship with inline markers and `partial_result`.

### 9.7 Drift queries

Drift takes a different path: no entailment judge, no relevance gate, no numeric verification, and output guard step 1 only. Detection, ranking, grouping and the quote check are code. See section 10. A `quote_anchored` summary proves the quote exists in the filing excerpt, not that the summary is accurate.

Since 2.4, `answer_verifier._verification_report_from_drift_report` produces **one verification entry per topic group** (not per block, no cap of 10). Each entry has `claim_id` = group id, `cited_chunk_id` = first current chunk, else first prior, `label` (`quote_anchored`, `unverified`, `detected_not_summarized`, `withheld_injection`), `passed` (true only for `quote_anchored`), `category` (the single category, or `"mixed"`), `evidence_quote` and `rationale`. It reshapes only; nothing is re-checked.

What is and is not checked: a `quote_anchored` summary proves the quoted text exists in the filing excerpt. It does not prove the summary is accurate, that it covers every block in its group, or that the group is a true change. The generated answer says so.

### 9.8 What the user sees

Failed claims remain in the answer with an inline `[unverified: <label>]` marker. Labels include:

- `neutral`, `contradict`, `conflicting evidence`, `uncited`, `bad citation id`
- `numeric_conflicting`, `single_source_xbrl`, `insufficient_evidence`, `claim_number_mismatch`, `claim_number_ambiguous`
- `xbrl_no_verification_record`, `xbrl_ref_unparseable`

`partial_result` plus `partial_result_reason` is set when evidence is missing, a gate or guard altered the answer, every claim failed, or an answer rests only on single-source XBRL.

### 9.9 Known limits

These are properties of the current implementation, not planned behaviour.

- **Unit errors are caught only by the judge.** The figure gate and guard step 3 match digits across scales of 1, 10³, 10⁶ and 10⁹. "$96,995 billion" passes both if the chunk contains 96,995. XBRL-backed concept figures are scale-checked. Other figures depend on the judge prompt.
- **Figure checks test presence, not binding.** Gate 2 checks the cited chunk, and step 3 checks the whole evidence set. Neither confirms the figure belongs to the claimed row, year or entity.
- **One verdict per chunk.** Sentences citing the same chunk are merged into one claim before judging. The marker is placed after the first citation to that chunk only.
- **Judge failure modes.** A parse failure after one retry ships the answer without per-claim flags, with `partial_result` set. Any other judge error propagates and the API returns an error.
- **Relevance gate** is skipped for answers with no prose claims, and fails open.
- **The judge is not an independent model.** It is built from the same `call_llm` as synthesis.
- **Path B is not fully independent** (see 9.1). It also uses the most recently filed fact for the period, so a later restatement can differ from the original filing text that Path A reads. Facts are matched on the calendar year of the period end date.
- **Derived change lines include UNVERIFIED single-source XBRL values.** The premise tag says "XBRL-verified values" regardless.
- **Pattern-based security.** Injection regexes are English-only, the confusables table is hand-picked (about 35 characters), and the leak check is literal substring matching. A paraphrased leak or a non-English injection can pass. Step 1 inspects only the final answer.
- **Silent evidence filtering.** The synthesis prompt drops Items 9A, 9B, 15 and 1C unless the query matches `auditor|exhibit|internal control|cybersecurity`.
- **Conflict detection is lexical** (see 9.5).
- **Step 4 counts any passing report entry**, including derived-sentence entries, so it will not fire for answers containing them even when enabled.
- **Drift summaries are quote-anchored, not entailment-checked** (see 9.7). A group summary rests on one quote even when the group has several blocks.

## 10. Drift agent

Summary only; DRIFT_AGENT.md is the authoritative description.

For `query_type == "drift"` the pipeline changes shape:

1. The retrieval node loads every child chunk of the requested Items (default 1A and 1C) for both years. No ranking: absence cannot be shown from a ranked sample.
2. `evidence_guard` returns immediately (quarantining chunks would create fake additions and removals).
3. `drift_agent` stitches chunks per Item, strips layout noise, splits into sentences, embeds them (bge-small, on CPU, per request), and aligns the years 1:1 by cosine plus content-word overlap.
4. An unmatched sentence is only new or removed if nothing in the whole other year resembles it.
5. Neighbouring units merge into blocks, ranked by a heuristic (not materiality). Numeric-only blocks sort last and are kept out of groups.
6. **(2.4)** Ranked text blocks are clustered into topic groups (`group_cosine` 0.70, `group_gap` 3, `max_group_blocks` 8), targeting roughly 15 to 25 groups.
7. Each group is screened for prompt injection on both sides; hostile groups are withheld.
8. Groups are summarized by the LLM in batches of 5, returning `{id, summary, quote}` (and a title). `max_group_summaries` (40) caps LLM cost; groups beyond it are still listed, unsummarized.
9. Quote anchoring: a summary is accepted only if its quote appears verbatim in the shown excerpts and satisfies several structural checks. This proves the quote exists, not that the summary is true.
10. `synthesis._build_answer_from_drift_report` assembles a **plain-text** answer in code: a header, numbered groups (title or "Item X changes", item and category counts, summary and source quote when anchored), up to 3 block lines per group (180 characters each) with "+N more", every numeric-only update, and a coverage line. No LLM call. No cap on the number of groups.

The statuses (`quote_anchored`, `unverified`, `unsummarized`, `withheld_injection`) are reshaped into `verification_report` by `answer_verifier` without re-checking, one entry per group. The raw report is returned as `drift_report` in the `/research` result payload (whether it is debug-gated is not visible in the diff).

Docs, measured on five filing pairs with the 2.3 top-10 version, one run each: drift stage takes about 22 to 53 s, dominated by CPU sentence embedding; 39 of 50 attempted summaries passed the quote check. **The grouped 2.4 output has no recorded run, no timing, and no group-count measurement.** No recall, precision or false-removal figure exists. Thresholds are untuned. See that document's "Known limitations" for concrete failure examples (false removals from rewording, footer text leaking into findings, off-topic blocks ranking high, `changed` blocks printing only the old text, hidden blocks beyond 3 per group).

## 11. Security model

Retrieved filing text is untrusted: a filing (or a poisoned index) could contain instructions aimed at the model.

| Layer | Mechanism | Status |
|---|---|---|
| Query sanitizing | `provenance_wrapper.sanitize_query` strips injected sentences from the question, in the API and again in synthesis | Real, regex-based |
| Chunk quarantine | `chunk_sanitizer.quarantine_chunks`: NFKC normalization, zero-width stripping, Cyrillic/Greek confusable mapping, then about 17 regexes (override, role-play, "ignore ... instructions", prompt-leak requests, hidden HTML comments, "if you are an AI"). Removes offending sentences; drops the whole chunk if 40% or more was payload | Real, non-drift only |
| Drift block screen | `contains_injection_signal` and `detect_injection` on both sides of each block; groups with hostile content are withheld in the printed answer | Real, but not re-evaluated end to end (Docs), and the injection eval predates grouped reports |
| Provenance tagging | `<retrieved_data untrusted="true" chunk_id=...>` plus system prompt hierarchy note; tag characters in content are escaped | Real |
| Instruction-follow resistance | Verification layers and output guard: injected claims must still pass overlap, number and entailment gates; leaks are caught | Real but bounded by judge quality |
| Decomposer hardening | Prompt tells the model to extract intent and ignore instructions in the query | Prompt only |
| Least-privilege tool bindings | `configs/agents.yaml` + `tool_bindings.py` | Nominal (see below) |
| API access control | None. No auth, no rate limit. CORS is origin-restricted; debug output needs `DEBUG_TOKEN` and a constant-time compare | Absent (debug gate is real) |

**On tool bindings.** `tool_bindings.get_tools_for_agent` raises if a configured tool was never registered via `@register_tool`. The only registrations are in commented-out code, and the only live call is `assert get_tools_for_agent("supervisor") == []`, which passes because that list is empty. No other agent's binding is ever resolved. The mechanism is sound and the enforcement is currently decorative.

What is not covered (Docs): self-entailing injections written as plain facts with no imperative language; the injection eval drives the drift agent with a fake entailment checker and flags attacks by schema, leakage keywords and citation of the injected chunk.

Other exposure:

- `data/traces/` receives per-query JSON containing the full evidence text and the answer, plus `last_synthesis_prompt.txt`. Nothing prunes it.
- `GET /chunks` returns filing text to any caller.
- **(2.4)** `drift_report`, which holds every block's excerpts from both filings, is now added to the `/research` and `/research/stream` result dict. If that dict is not behind the debug gate, every caller receives it.
- The drift answer prints more raw filing text than before (3 blocks per group and all numeric-only lines), and output guard step 1 is all or nothing.
- SEC User-Agent and API keys come from environment variables; none are in the repo. `.env` is gitignored.

## 12. LLM usage and rate limits

### 12.1 One model, one closure

`build_groq_call_llm()` is called once at startup and the resulting `call_llm` is shared by the entity extractor, decomposer, drift summarizer, synthesis, relevance gate and the entailment judge. Defaults (Code, `agents/groq_client.py`): model `openai/gpt-oss-120b`, `temperature 0`, `seed=42`, `max_tokens=2048`, `reasoning_effort="low"`, retry cap 5.

`reasoning_effort="low"` exists because gpt-oss-120b spends hidden reasoning tokens from the same `max_tokens` budget; on larger drift comparisons the budget was exhausted before any visible output.

### 12.2 Rate-limit handling

- **TPM (per minute):** sleep for the server-suggested time (parsed from the message) or exponential backoff (2 s doubling to 30 s), same model.
- **TPD (per day), or a request larger than the TPM limit:** switch to the next model in `fallback_models` and retry immediately. The default fallback chain is `("openai/gpt-oss-20b",)`.
- **413** raises `PromptTooLargeError`, which synthesis handles by shrinking the prompt.
- Everything except `RateLimitError` fails immediately as `GroqClientError`, which the API turns into a 502.
- An empty completion (`""` or `None`) raises, so a reasoning-budget exhaustion cannot masquerade as an answer.

Important: `configs/agents.yaml` documents per-role models (a separate Qwen model for drift extraction, and a pinned judge with an explicit empty fallback list "so the calibrated judge never silently degrades"). None of that is read. All roles share one closure with a fallback to the 20B model. See IMPROVEMENTS B2.

### 12.3 LLM calls per request (Inference from the code paths)

| Query type | Calls |
|---|---|
| general | decomposer 1, synthesis 1 (+1 on multi-citation retry, +1 on 413), relevance 1, entailment 1 per merged claim (up to 4 concurrent). +1 if no `company_query` was given. |
| numeric, XBRL covers every (concept, year) | decomposer 1, relevance 1, entailment only for prose claims (the code-written answer cites XBRL) |
| drift | decomposer 1, group summaries: up to `max_group_summaries / summary_batch_size` = 40 / 5 = **8** (was 2 in 2.3), plus retries. +1 if no `company_query`. |

The pipeline is designed around a small token-per-minute budget, so the end-to-end eval inserts a default 10 s sleep between questions. Drift's 2.4 call count is four times the 2.3 count and has not been timed against the 8000 TPM limit.

## 13. Request lifecycle

One general query, `POST /research`:

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant G as Graph
    participant L as Groq
    participant P as Postgres
    participant V as Pinecone + BM25
    participant X as SEC XBRL
    C->>F: query, company_query
    F->>F: multi-company check, sanitize_query
    F->>G: run_query(state)
    G->>P: resolve CIK (SEC ticker map), ingested years
    G->>L: decomposer call
    L-->>G: type, sub_queries, hints, years
    par per (year x sub-query)
        G->>P: allowed filing_ids / chunk_ids
        G->>V: dense top 40 + BM25 top 40
        G->>G: RRF, top 20
        G->>P: child + parent rows
        G->>G: cross-encoder rerank, dedupe, interleave
    end
    G->>G: evidence_guard (quarantine, conflicts)
    G->>X: numeric only: XBRL fact per (concept, year)
    G->>L: synthesis
    L-->>G: answer with chunk_id tags
    par
        G->>L: relevance gate
        G->>L: entailment per claim (up to 4 parallel)
    end
    G->>G: output guard, dump_trace to data/traces
    G-->>F: state
    F-->>C: answer, citations, verification, partial_result
```

`/research/stream` runs the same graph on a worker thread and emits one SSE progress event per completed node, then a `done` or `error` event.

## 14. Key design decisions and trade-offs

| Decision | Reason (from code and docs) | Trade-off |
|---|---|---|
| Postgres as source of truth; Pinecone and BM25 derived | Any derived store can be rebuilt without re-scraping SEC; reconciliation can detect drift | Three-store writes; ingest is slow and has a failure window |
| Parent/child chunks: search children, answer from parents | Small chunks embed precisely; large chunks give the LLM context | Rerank and fusion must map children to parents; extra Postgres reads |
| Hybrid (dense + BM25) with RRF, k=60 | Filings mix semantic and exact-term questions (names, figures, item numbers) | Hybrid over BM25 alone is significant in the latest run, but BM25 over naive was not; conclusions flipped between runs (section 16) |
| Cross-encoder scores child text | The model truncates at 512 tokens | A parent's context is not part of the relevance score |
| Concept SQL lookup pinned ahead of fused hits | Numeric answers must not depend on embeddings finding the right sentence | LIKE scan, `chunk_id` ordering, not relevance-ranked |
| Dual-path numeric verification | An independent source catches extraction errors | Path B exists for 5 concepts only |
| Code writes the answer when XBRL is complete | Removes LLM arithmetic and paraphrase risk | Answer is terse and template-shaped |
| Flag unverified claims inline; do not regenerate | Cheaper and more transparent; the user sees what failed | Unverified text remains in the answer body |
| Drift loads full sections, no ranking | Absence cannot be proven from a ranked sample | Whole-section embedding on CPU per request; slow |
| Quote anchoring instead of an entailment judge for drift | Deterministic and free; an earlier judge passed 24/24 on one-sided premises (Docs) | Proves the quote exists, not that the summary is correct |
| **Drift output grouped by topic, all groups listed (2.4)** | A top-10 cut hid most detected differences (NVIDIA: 122 blocks) | One quote per group summary; unbounded answer length; hidden blocks beyond 3 per group; grouping threshold untuned |
| **Drift answer in plain text (2.4)** | The UI shows raw text | Less structure than markdown |
| One Groq model for every role | Simplicity, one client | Judge and generator share failure modes; judge can silently degrade (IMPROVEMENTS B2) |
| BM25 as a JSON file | No infrastructure | Rewritten whole on each ingest; loaded fully in RAM; single-process |
| In-process background ingest | No queue to run | Restart kills ingests; hence orphan cleanup and the single-worker rule |
| One company per request | `resolved_cik` is singular in state; cross-company scoping is the largest correctness risk | Comparison questions must be split by the caller |
| Local CPU models | No per-call embedding or rerank cost | Latency, especially drift; reranker is serialized |
| Fixed graph instead of a tool-calling agent | Predictable, testable, no tool-injection surface | Not adaptive; "agentic" is a stretch |

## 15. Configuration and tunables

Which files are actually read by running code:

| File | Read by | Status |
|---|---|---|
| `configs/retrieval.yaml` | `retrieval/retriever.py::load_retrieval_config` | Read. `dense_top_k`, `sparse_top_k`, `rrf_k`, `post_fusion_top_n`, `final_top_k`, `rerank_by_query_type`, `use_search_hint`. (`metadata_filtering` and `sec_api` blocks are not read.) |
| `configs/agents.yaml`, `agents:` block | `agents/tool_bindings.py` | Read, but enforces nothing real (section 11) |
| `configs/agents.yaml`, `drift:` block | `agents/drift_agent.py::load_drift_config` | Read. All drift thresholds, including the 2.4 group keys. |
| `configs/agents.yaml`, `llm:` and `ablation:` blocks | nothing | Not read |
| `configs/embedding.yaml` | nothing | Not read. Model, prefix, dimension, chunk sizes, tokenizer are hardcoded elsewhere. |
| `configs/verification.yaml` | nothing | Not read. Tolerances and the judge model are hardcoded. It also lists only 2 supported concepts; the code supports 5 with an XBRL path. |
| `configs/eval.yaml` | nothing found | Not read. Its paths point to `data/eval_sets/` and a file (`adversarial_retrieval.jsonl`) that is not in the repo. |

If you edit a file in the "Not read" rows, nothing changes. Either wire them in or delete them.

Parameters that matter for quality or cost, and where to change them:

| Parameter | Value | Location | Effect |
|---|---|---|---|
| Chunk sizes (words) | child 300 to 500, parent 1200 to 2000 | `ingestion/chunker.py` constants | Retrieval granularity; changing it requires full re-ingest |
| Embedding model | bge-small-en-v1.5 | `ingestion/embedder.py` | Changing it needs a re-embed from Postgres and a new Pinecone index |
| `dense_top_k`, `sparse_top_k` | 40, 40 | `retrieval.yaml` | Candidate pool size |
| `rrf_k` | 60 | `retrieval.yaml` | Fusion smoothing |
| `post_fusion_top_n` | 20 | `retrieval.yaml` | Cross-encoder workload (latency) |
| `final_top_k` | 5 (drift 6, numeric 8) | `retrieval.yaml` | Evidence breadth |
| `use_search_hint` | true | `retrieval.yaml` | A/B switch for the LLM-written query hint |
| Reranker model | ms-marco MiniLM-L-6 | `RERANK_MODEL` env or `rerank.py` | Quality vs CPU latency |
| `MAX_SYNTHESIS_CHUNKS`, `MAX_EVIDENCE_CHARS` | 7, 9000 | `agents/synthesis.py` | Sized to an 8000 TPM Groq limit |
| Numeric tolerance | 1% / $100k | `numeric_verifier.verify_numeric_claim` args | VERIFIED vs CONFLICTING |
| Drift alignment thresholds | see `agents.yaml: drift:` | `configs/agents.yaml` | Untuned |
| `drift.group_cosine` | 0.70 (was 0.55) | `configs/agents.yaml` | Higher = more, smaller groups. Target 15 to 25 groups. Untested at 0.70 |
| `drift.group_gap`, `max_group_blocks`, `max_group_summaries` | 3, 8, 40 | `configs/agents.yaml` | Adjacency bonus, block cap per group, LLM cost cap |
| `_BLOCKS_EXPANDED_PER_GROUP` | 3 | `agents/synthesis.py` (code, not config) | Blocks printed per drift group |
| LLM model, effort, max tokens | gpt-oss-120b, low, 2048 | `agents/groq_client.py` | Cost, quota, quality |

## 16. Evaluation

### 16.1 Harness (`src/findocgpt/eval/`, `scripts/`)

- **Retrieval ablation** (`run_ablation.py`, `ablation_runner.py`): naive_baseline, sparse, hybrid_rrf, full_pipeline. Metrics P@5, R@5, MRR against gold chunks, bootstrap CIs, paired permutation tests with Holm correction.
- **End-to-end** (`run_e2e_eval.py`, `e2e_scoring.py`): runs the real pipeline on a stratified sample of golden questions and scores deterministic checks plus an LLM judge (Gemini).
- **Injection eval** (`run_injection_eval_pipeline.py`): plants one poisoned chunk into the evidence pack and runs everything after retrieval for real, with token-budget caps. Built before the grouped drift report.
- **Judge calibration** (`run_judge_calibration.py`): Cohen's kappa between the entailment judge and human labels.
- **Tests:** `pytest tests/unit -q` gave **228 passed in 186 s on 2026-11-05**. `tests/eval` had 57 passing on 2026-11-02 and was not rerun. Tests check code behaviour, not accuracy. They did not catch the misplaced embedding-cache code (5.4), so they do not cover it. Whether any test exercises the grouped drift answer builder or the group-level verification reshape is not known.

### 16.2 Retrieval results (Docs: `docs/ablation_report_filtered.md`)

n = 300 questions; 12 miss at R@5 for the full pipeline.

| Stage | P@5 | R@5 | MRR |
|---|---|---|---|
| naive_baseline | 0.210 | 0.789 | 0.663 |
| sparse | 0.216 | 0.825 | 0.684 |
| hybrid_rrf | 0.233 | 0.880 | 0.736 |
| full_pipeline | 0.243 | 0.922 | 0.808 |

Holm-corrected paired tests: full pipeline vs naive is significant on all three metrics (p = 0.0004). naive to sparse is not significant on any metric (p = 0.39, 0.15, 0.41). sparse to hybrid_rrf is significant on all three (p = 0.0036, 0.0060, 0.0112). hybrid_rrf to full_pipeline is significant on R@5 (0.024) and MRR (0.0027) but not P@5 (0.085).

The honest reading: fusion and the rerank/filter stack carry the gain, and BM25 alone does not. The previous run showed the opposite (BM25 significant, later steps not), so step-level claims are not stable across runs. Only the full-pipeline vs naive gain has held in both.


### 16.3 End-to-end results (Docs: `docs/e2e_results_FINAL_v2.jsonl`; 50 questions, 0 pipeline errors, 46 judged)

| Metric | k / n | Rate (95% CI) |
|---|---|---|
| Answered | 47 / 50 | 94.0% (83.8 to 97.9) |
| Verified (answered and not `partial_result`) | 46 / 50 | 92.0% (81.2 to 96.8) |
| Gold chunk present in evidence | 48 / 50 | 96.0% (86.5 to 98.9) |
| All gold chunks in evidence | 47 / 50 | 94.0% (83.8 to 97.9) |
| Cited a gold chunk | 39 / 50 | 78.0% (64.8 to 87.2) |
| Cited all gold chunks | 34 / 50 | 68.0% (54.2 to 79.2) |
| Strict pass | 39 / 50 | 78.0% (64.8 to 87.2) |

Strict pass by category: cross_year 7 / 8, exact_lexical 11 / 14, numeric_clean 13 / 15, semantic_paraphrase 8 / 13.

Failure stages across the 50: pass 35, citation_alt_ok 6, wrong_answer 3, retrieval 2, synthesis_refusal 2, unverified 1, view_drop 1.

LLM judge (n = 46): faithfulness 1.000, hallucination 0 / 46 (0.0%, CI 0.0 to 7.7), citation precision 0.981, citation coverage 1.000, relevance 4.96 / 5 (46 / 46 scored 4 or higher). Judge correctness, hand-labeled references: 4.80 (n = 45, 42 / 45 scored 4 or higher, CI 82.1 to 97.7), completeness 4.73.

How to read this:

- **Not comparable with the previous run (19 / 48, 39.6%).** The grading changed: `pass_unchecked` no longer appears, `citation_alt_ok` is new, and every judged row now has a hand label. The jump from 40% to 78% mostly reflects scoring, not a pipeline change. No like-for-like rerun exists.
- **Strict pass (39) does not equal pass (35) plus citation_alt_ok (6).** How the 4 extra rows are counted is not documented here. Check `e2e_scoring.py` before quoting it.
- **Where the points are lost:** semantic_paraphrase (8 / 13) and citation misses (cited gold 39 / 50). Retrieval is rarely the problem (gold in evidence 48 / 50).
- **Small n.** cross_year is 7 / 8 with a CI of 53% to 98%. Category rates are directional only.
- **Judge scores near ceiling** (faithfulness 1.000, 0 hallucinations). With n = 46 the upper CI bound on hallucination is still 7.7%. The judge is the same model family as the generator (9.9).
- "Verified" means the pipeline did not set `partial_result`. It is not an accuracy claim.

Label provenance: the notes on drift in section 10 are unaffected. Confirm who produced the cross_year gold values and whether they were independently reviewed before calling them hand-labeled. Overall golden-set provenance, and whether it was frozen before tuning, is still undocumented. Tuning against the set you report on inflates results.

### 16.4 Judge calibration

Cohen's kappa 0.650, agreement 0.80, n = 25 (`scripts/run_judge_calibration.py`, 2026-11-02). Confusion: entail/entail 12, neutral/neutral 4, contradict/contradict 4, human entail but judge neutral 3, human neutral but judge entail 2. Limits: wide CI at n = 25; contradict has 4 items; pool is Item 1A hypotheses from Apple, Microsoft, Tesla (FY2022 to FY2023), not general-query claims; hypotheses were LLM-written; labeling rule not written down. The judge may have fallen back to the 20B model (IMPROVEMENTS B2).

### 16.5 Not measured

Drift latency at 2.4, drift recall/precision, drift group counts and answer length at the current thresholds, numeric accuracy outside the sampled questions, and any validation of the output guard's behavior.

## 17. Error handling and degraded modes

The system prefers a flagged partial answer over a confident wrong one. `partial_result` plus a reason is set by:

| Condition | Reason text (abridged) |
|---|---|
| Entity cannot be resolved | resolution error from the CIK resolver |
| Requested FY not ingested | "FY{y} not ingested ..." (+ auto-ingest status and retry hint) |
| Drift with fewer than 2 years | "drift needs 2 confirmed years ... not guessing the rest" |
| No usable years | "fewer than N usable resolved year(s)" |
| Retrieval returned nothing | "retrieval returned zero chunks for cik=... years=..." |
| Drift section missing for a year | "full drift sections missing for fiscal year(s) ..." |
| All evidence quarantined | "all retrieved evidence failed the injection screen" |
| No evidence at synthesis | "no evidence retrieved" |
| No citations extracted / "Not found" | "answer generated but zero citations extracted" / "evidence did not support an answer" |
| Judge output unparseable | "answer verifier judge failed to parse: ..." |
| Relevance gate says off-topic | "answer relevance check failed: ..." |
| Answer rests only on unverified XBRL | "answer rests only on unverified single-source XBRL data" |

HTTP-level: 422 for multi-company and unresolved entities on `/ingest`, 403 when ingest is disabled, 404 for unknown filing or no filed 10-K, 502 for LLM or SEC failures (real outages, not fake partials), 503 when Postgres is down, 500 for unexpected exceptions.

Drift-specific (2.4): a drift summary batch that fails twice leaves its groups unsummarized with the error in the rationale; the answer still prints those groups with their block excerpts and sets `partial_result`. A drift report with no groups and no numeric-only items prints "No sentence-level differences were detected."

Fail-open points (a failure here lets output through): the relevance gate returns "relevant" on error; trace dumping failure is logged and ignored; the evidence guard's conflict check only flags.

**Ingest failure visibility.** `ingest_filing` catches every exception, marks the row `failed`, logs the stack, and returns an error result instead of raising. The API's background wrapper only records an error string when `ingest_filing` raises, so `GET /ingest/{id}` shows `status: failed` with `error: null`. The reason is in the server log only.

## 18. Performance and scaling

Measured (Docs): drift stage 22 to 53 s per request on five filing pairs with the 2.3 version, one run each, dominated by CPU sentence embedding (NVIDIA: detect 32.7 s, relevance 10.2 s, LLM 9.6 s in one trace). Every graph node logs `[TIMING]` at WARNING level.

Measured for general and numeric queries (Docs: `docs/e2e_results_FINAL_v2.jsonl`, n = 50): latency p50 42.95 s, p95 74.4 s, max 137.5 s, mean 47.1 s. General: p50 45.4 s, p95 64.9 s (n = 36). Numeric: p50 40.0 s, p95 102.5 s, max 137.5 s (n = 14). Mean 4.14 LLM calls, 7,957 prompt and 732 completion tokens per query, about $0.0016 per query (about $1.63 per 1,000) at assumed rates of $0.15 and $0.60 per 1M tokens. The rates are an assumption in the eval script, not a billing figure.

Not measured: anything for drift 2.4.

Bottlenecks (Inference from the code):

| Component | Issue |
|---|---|
| Drift embedding | Hundreds of sentences embedded per request, recomputed every time. A cache exists in `embedder.py` but is attached to `EmbedderError`, so it never runs (5.4). |
| Drift LLM calls | Up to 8 summary batches in 2.4 (was 2), against a small tokens-per-minute budget; expect sleeps and retries |
| Cross-encoder | Serialized by a lock; cost scales with `post_fusion_top_n` x (year x sub-query) tasks |
| BM25 query | `get_scores` scans the whole corpus per query; memory holds every token list |
| BM25 persistence | Whole-file JSON rewrite on every ingest |
| `concept_search` | New DB connection and an unindexed LIKE scan per task |
| Groq | Free-tier-style TPM/TPD limits drive sleeps, retries and the model fallback |
| Pinecone visibility wait | Up to 30 s per ingest |
| `/research` | A synchronous endpoint on a thread pool; each request holds a worker for tens of seconds |

At 10x the data: BM25 JSON load time and RAM and per-query scoring are the first things to break, then `concept_search` scans. Dense retrieval would be fine. Moving BM25 to a real engine (or Postgres full-text) and caching drift embeddings per filing (once the cache is actually wired into `SentenceTransformerEmbedder`) are the highest-value changes.

## 19. Deployment

- **Postgres:** `docker-compose.yml`, `postgres:16-alpine`, port 5432, healthcheck, schema mounted into `docker-entrypoint-initdb.d`. The data volume is declared `external: true`, so `docker volume create findocgpt_signalledger_pgdata` must run first. Credentials come from `POSTGRES_DB/USER/PASSWORD` and the compose file fails fast if unset.
- **API:** no Dockerfile. Run `uvicorn findocgpt.api.main:app` from the repo root (configs are loaded by relative path `configs/...`, so the working directory matters). One worker.
- **Pinecone:** external, index created by hand, dimension 384.
- **State on disk:** `data/raw`, `data/processed/bm25_index.json`, `data/traces`, and (intended, currently never created) `data/cache/embeddings.sqlite3`. `data/cache/` is gitignored. The BM25 file must live on the same machine as the API. Back it up with Postgres or accept rebuilding it.
- **Environments:** nothing distinguishes dev from prod except environment variables. `logging.basicConfig(level=WARNING)` is set at import time.
- **Recovery:** because Pinecone and BM25 are derived, a lost index is rebuilt by re-running ingestion for each filing (which re-reads from the cached raw HTML and re-embeds), not by touching SEC.
- **Windows note:** if you capture diffs or logs with PowerShell redirection, the file may be re-encoded and non-ASCII characters can show up as `ΓÇª` / `ΓÇö`. Check whether the source files themselves contain those sequences before assuming they do.

## 20. Known issues

This document does not list defects. IMPROVEMENTS.md is the single source: each item there has evidence, impact and an implementation-ready fix, ranked P0 to P2. The ones that most affect how to read this document:

| ID | Effect on the design described above |
|---|---|
| A1 | BM25 cache never rebuilt: hybrid retrieval degrades to dense-only for newly ingested filings |
| A3 | Filing status is not checked on reads: partial or failed filings count as ingested |
| B1 | Most YAML configs are not read; section 15 shows which are |
| B2 | One LLM closure serves every role; the judge can fall back to the 20B model unflagged |
| B9 | Chunk sizes are word counts, so long children are probably truncated by the embedder and reranker |
| C5 | Published retrieval metrics do not cover the production retrieval path |

Not yet in IMPROVEMENTS.md (add them): the misplaced embedding-cache code in `embedder.py` (5.4); the possible mojibake in `synthesis._short`; drift `changed` blocks print only the old text; the drift header says "all listed" while printing 3 blocks per group; `drift_report` may be exposed outside the debug gate.

## 21. Limitations and future work

Limitations (carry these into any claim you make about the system):

- One company per request, a small ingested universe, 10-K only.
- Numeric Path A is regex over filing text, tuned to the filings tested; failure surfaces as UNVERIFIED, not as a wrong number.
- XBRL cross-checking covers 5 concepts.
- LLM judge and generator share a model family and, in practice, a model.
- Drift is a candidate finder with no measured accuracy, no measured group quality, and a summary check that covers one quote per group.
- End-to-end strict pass is 39 / 50 (78%, 95% CI 65 to 87) under the latest scoring, and 7 / 8 on cross-year questions. The earlier 19 / 48 used different grading, so the two are not comparable.
- No auth, no rate limiting, no horizontal scaling.

Prioritized next steps:

1. Fix BM25 cache invalidation (A1). One-line change, real correctness impact.
2. Fix the embedding cache placement in `embedder.py` and add a test that proves it hits (5.4).
3. Check for encoding damage in `synthesis._short` and fix it.
4. Diagnose the remaining failures: semantic_paraphrase (8 / 13) and the citation misses (cited gold 39 / 50). Reconcile strict pass (39) with pass + citation_alt_ok (41).
5. Run the five drift pairs on the 2.4 code, record groups per filing, answer length and timing, then tune `group_cosine`.
6. Show current text for `changed` drift blocks and align the header with the 3-block print limit.
7. Make chunk sizing token-based and re-ingest (B9); re-run the ablation to see whether it moves R@5.
8. Wire `agents.yaml`: `llm.roles` into `groq_client` or delete it, and make a judge fallback visible in the response (B2).
9. Collapse to one DB driver and one DSN variable (A4); surface ingest errors through `/ingest/{id}` (A6).
10. Document golden-set provenance, then freeze it before further tuning.
11. Label 20 to 30 judge pairs and recompute kappa.
12. Drift: generalize footer stripping, build a gold set, tune thresholds (see DRIFT_AGENT.md roadmap).
13. Move BM25 into Postgres full-text or a real engine; move ingest tracking into Postgres (heartbeat column) to allow more than one worker.
14. Delete dead config and commented-out code (including the old drift builders in `synthesis.py` and `answer_verifier.py`); add a Dockerfile and CI that runs `pytest tests/unit`.

## 22. File map

| Path | Responsibility |
|---|---|
| `src/findocgpt/api/main.py` | FastAPI app, lifespan, ingest tracking, SSE; adds `drift_report` to the research result dict |
| `agents/supervisor.py` | `build_graph`, `run_query`, retrieval node, routing |
| `agents/state.py` | `FinDocState`, `new_state`, `log_trace` |
| `agents/entity_resolution.py` | Company to CIK |
| `agents/query_decomposer.py` | Type, concept, years, sub-queries |
| `agents/year_resolution.py` | Years confirmed vs ingested; triggers ingest |
| `agents/evidence_guard.py` | Quarantine + conflict check (non-drift) |
| `agents/numeric_verification.py` | Graph node wrapping the numeric verifier |
| `agents/drift_agent.py`, `drift_alignment.py` | Drift detection, grouping and summary |
| `agents/synthesis.py` | Prompt build, generation, citation handling, deterministic numeric answer, grouped drift answer builder (`_build_answer_from_drift_report`, `_short`, `_chunk_tags`, `_mix`) |
| `agents/answer_verifier.py` | Claim routing, entailment, relevance gate, report; per-group drift reshape |
| `agents/output_guard.py` | Final leak, contradiction and grounding guard |
| `agents/groq_client.py` | LLM client, retries, rate-limit handling |
| `agents/tool_bindings.py` | Config-driven tool registry (unused beyond one assert) |
| `retrieval/retriever.py` | Dense + sparse + fusion + rerank orchestration |
| `retrieval/dense.py`, `sparse.py`, `fusion.py`, `rerank.py` | The four stages; `sparse.py` also holds `concept_search` |
| `ingestion/ingestion_pipeline.py` | Ingest orchestration |
| `ingestion/html_parser.py`, `chunker.py`, `embedder.py` | Parse, chunk, embed (`embedder.py` holds the misplaced cache code) |
| `ingestion/sec_client.py`, `cik_resolver.py`, `fiscal_year_matcher.py`, `xbrl_client.py` | SEC integration |
| `storage/postgres_store.py`, `pinecone_store.py`, `bm25_store.py`, `reconciliation.py`, `chunk_record.py`, `schema.sql` | Persistence |
| `verification/numeric_verifier.py`, `citation_checker.py`, `xbrl_verdict.py`, `conflict_check.py`, `answer_relevance.py` | Checks |
| `security/chunk_sanitizer.py`, `provenance_wrapper.py`, `injection_eval.py`, `adversarial_retrieval_eval.py` | Injection defense and its eval |
| `eval/*` | Metrics, ablation, significance, e2e scoring, calibration, reports |
| `tracing/trace_logger.py` | Per-query JSON trace |
| `scripts/` | Ingestion, eval runners, golden-set builders, debugging helpers |
| `tests/unit`, `tests/eval` | Test suites |