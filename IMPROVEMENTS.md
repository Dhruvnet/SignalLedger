# FinDocGPT — Improvements, defects and doc/code mismatches

Kept separate from `ARCHITECTURE.md` on purpose: that file describes what the code *is*; this one says what is *wrong or risky* about it. Every item cites evidence in the uploaded archive. Line numbers refer to the files **as uploaded** (which include commented-out older copies — edit the uncommented one).

Severity: **P0** = produces wrong behaviour today, **P1** = misleading or fragile, **P2** = hygiene.

| ID | Sev | Item | Effort |
|---|---|---|---|
| A1 | P0 | BM25 index cache is never rebuilt → newly ingested filings invisible to sparse search until restart | S |
| A2 | P0 | `rerank_query` parameter is dead; reranker scores the hint-augmented query | XS |
| A3 | P0 | Filing `status` is ignored on reads: failed / partial / pending filings count as "ingested" | S |
| A4 | P0 | `concept_search` needs `psycopg` v3 (not a declared dependency) and bypasses `PostgresStore` | S |
| A5 | P0 | State keys not declared in `FinDocState` are silently dropped by LangGraph (`derived_sentences`) | XS |
| A6 | P1 | Ingest failure reason is never stored or returned | XS |
| B1 | P1 | Three of five YAML configs (and half of a fourth) are not read by any code | M |
| B2 | P1 | Per-role LLM split not implemented; the judge silently falls back to a smaller model; `JUDGE_MODEL` does nothing | S |
| B3 | P1 | "Enforced least privilege" is enforced for one agent only | S |
| B4 | P1 | No auth / rate limit; anonymous requests can trigger SEC fetch + embedding + Pinecone writes; 500s echo exceptions | M |
| B5 | P1 | Persistence and concurrency: non-atomic BM25 file, one shared DB connection, shared prompt file | M |
| B6 | P1 | Packaging / deploy gaps: no pyproject, lock file, Dockerfile, `.env.example`; migrations by trailing `ALTER` | M |
| B7 | P1 | `fiscal_year = report_date.year` is a single rule across companies | M |
| B8 | P2 | Observability: WARNING-level logging, health check covers Postgres only, no request id | S |
| C1 | P1 | README disagrees with the code in 9 places | S |
| C2 | P1 | API response drops the judge's `rationale` and `evidence_quote` | XS |
| C3 | P1 | `partial_result` means both "failed" and "answer was corrected" | M |
| C4 | P2 | ~4,600 lines of commented-out code; scratch scripts in `scripts/` | S |
| C5 | P1 | Evaluation does not measure the production retrieval path or any answer-level quality | L |

Effort: XS < 15 min, S < half day, M ≈ 1–2 days, L > 2 days.

---

## A. Defects verified in code

### A1. BM25 cache never invalidated (P0)

**Evidence.** `retrieval/sparse.py` keeps a module-global `_cached_index`; `build_bm25_index(bm25, force_rebuild=False)` returns it forever once built. `force_rebuild` is never passed `True` anywhere in `src/`, `scripts/` or `tests/`. `ingestion_pipeline.py` updates `BM25Store._data` and the JSON file, but never touches the cached index.

**Impact.** In a running server, any filing ingested after the first search (via `/ingest` or the auto-ingest path) is retrievable only through dense search. Hybrid retrieval silently degrades to dense-only for exactly the filings the user just asked for. Ingesting from the CLI while the server runs has the same effect plus a stale in-memory `BM25Store._data`.

**Fix.** `src/findocgpt/api/main.py`
1. In the import block (next to `from findocgpt.retrieval.rerank import CrossEncoderReranker`) add:
   ```python
   from findocgpt.retrieval.sparse import build_bm25_index
   ```
2. In `_run_ingest_background`, directly after the closing `)` of the `ingest_filing(...)` call and still inside the `try:`, add:
   ```python
           build_bm25_index(app.state.bm25, force_rebuild=True)
   ```
   Result:
   ```python
   def _run_ingest_background(filing, ticker: str, filing_id: int) -> None:
       try:
           ingest_filing(
               filing=filing,
               pg=app.state.pg,
               pc=app.state.pc,
               bm25=app.state.bm25,
               embedder=app.state.embedder,
               ticker=ticker,
           )
           build_bm25_index(app.state.bm25, force_rebuild=True)
       except Exception as exc:  # noqa: BLE001
           ...
   ```
3. Add a regression test in `tests/unit/test_retriever.py`: build index, add a chunk to a fake `BM25Store`, call the rebuild, assert the new chunk is returned.

Rebuilding the whole `BM25Okapi` per ingest is O(corpus); acceptable at the current size, and the cache is replaced by a single assignment so concurrent readers are safe. For CLI-ingest-while-serving, the server still needs a restart (or an mtime check in `build_bm25_index`).

### A2. `rerank_query` is accepted and ignored (P0)

**Evidence.** `retrieval/retriever.py` declares `rerank_query: Optional[str] = None` in `retrieve()`; the name appears nowhere else in the function. `supervisor.make_retrieval_node` passes `rerank_query=sub_q` on all three `retrieve()` calls, intending the reranker to score the clean sub-query while retrieval uses `"{sub_q}. {hint}"`.

**Impact.** The cross-encoder scores `query` (with the LLM-generated search hint appended), not the user's wording. Hints are written for BM25/dense recall in "filing vocabulary", which can pull the reranker towards hint-matching passages.

**Fix.** `src/findocgpt/retrieval/retriever.py`, in `retrieve()`, the line

```python
    ranked = reranker.rerank(query, rerank_candidates, top_k=len(rerank_candidates))
```
becomes
```python
    ranked = reranker.rerank(
        rerank_query or query, rerank_candidates, top_k=len(rerank_candidates)
    )
```
**Caveat.** This changes production ranking. Re-run the retrieval evaluation *with* hints enabled (see C5) before and after; do not assume it is an improvement.

### A3. Filing status does not gate reads (P0)

**Evidence.** `storage/postgres_store.py`:
- `get_filing_ids(cik, fiscal_year)` (~line 755): `SELECT id FROM ingested_filings WHERE cik = %s AND fiscal_year = %s`
- `get_ingested_years(cik)` (~line 788): `SELECT DISTINCT fiscal_year FROM ingested_filings WHERE cik = %s …`

Neither filters on `status`. A row is created as `ingesting` at the start of ingestion and can end as `partial` or `failed`.

**Impact.**
- `year_resolution` treats a `failed`/`partial`/`pending` year as available, so the auto-ingest callback is **never called** for it, and the user gets an empty or incomplete answer instead of a retry path.
- A half-written filing (Postgres written, Pinecone not) is searched.
- For drift, a half-ingested year yields spurious "new"/"removed" blocks.

**Fix.** `src/findocgpt/storage/postgres_store.py`
- In `get_filing_ids`, change the SQL to  
  `"SELECT id FROM ingested_filings WHERE cik = %s AND fiscal_year = %s AND status = 'complete'"`
- In `get_ingested_years`, change the SQL to  
  `"SELECT DISTINCT fiscal_year FROM ingested_filings WHERE cik = %s AND status = 'complete' ORDER BY fiscal_year DESC"`

**Decision required from you:** whether `partial` should be served. If yes use `status IN ('complete','partial')` and surface a warning. Check callers first — `eval/ablation_runner.py::_scopes` and several `scripts/` call `get_filing_ids` and may rely on current behaviour. Once fixed, `_enqueue_ingest` already re-queues `failed`/`partial` rows, so the retry path starts working.

### A4. `concept_search` depends on an undeclared driver and bypasses the store (P0 if `psycopg` v3 is absent)

**Evidence.** `retrieval/sparse.py::concept_search` does `import psycopg` / `from psycopg import sql` and opens a fresh connection with `os.environ["POSTGRES_DSN"]` on every call. `src/findocgpt.egg-info/requires.txt` lists only `psycopg2-binary<3,>=2.9`. `PostgresStore` accepts `POSTGRES_DSN` **or** `DATABASE_URL`; `concept_search` accepts only the former.

**Impact.** On an environment built from the declared requirements, every `numeric` query with a recognised concept raises `ModuleNotFoundError` inside a retrieval worker thread → HTTP 500. I cannot tell from the code whether your own environment happens to have `psycopg` v3 installed. It also opens up to 4 extra connections per request outside the store.

**Fix.**
1. `src/findocgpt/storage/postgres_store.py` — add this method to `PostgresStore`, directly after `get_chunk_ids_by_item_key`:
   ```python
       def search_child_chunks_by_keywords(
           self,
           filing_ids: set[int],
           keywords: list[str],
           preferred_sections: Optional[list[str]] = None,
       ) -> list[tuple[str, int]]:
           if not filing_ids or not keywords:
               return []
           patterns = [f"%{kw.lower()}%" for kw in keywords]
           limit = 5 if preferred_sections else 20
           with self._cursor() as cur:
               cur.execute(
                   """
                   SELECT chunk_id, filing_id
                   FROM chunks
                   WHERE chunk_type = 'child'
                     AND filing_id = ANY(%s)
                     AND LOWER(content) LIKE ANY(%s)
                   ORDER BY CASE WHEN item_key = ANY(%s) THEN 0 ELSE 1 END, chunk_id
                   LIMIT %s
                   """,
                   (list(filing_ids), patterns, preferred_sections or [], limit),
               )
               rows = cur.fetchall()
           return [(r["chunk_id"], r["filing_id"]) for r in rows]
   ```
2. `src/findocgpt/retrieval/sparse.py` — in `concept_search`, delete everything from `import os` down to (and including) the final `return [...]`, and replace with:
   ```python
       rows = pg.search_child_chunks_by_keywords(filing_ids, keywords, preferred_sections)
       return [
           RetrievalHit(chunk_id=cid, filing_id=fid, score=10.0, source="concept")
           for cid, fid in rows
       ]
   ```
   Keep the `kw_map` and the `if not keywords or not filing_ids: return []` guard above it.
3. Update fakes in `tests/unit/test_retriever.py` that stand in for `pg` so they implement the new method.

### A5. Undeclared state keys vanish between nodes (P0)

**Evidence.** `agents/state.py::FinDocState` does not declare `derived_sentences`, `clean_query`, `_debug_alias_map`, `_debug_overridden_answer`, yet nodes write them with `# type: ignore[typeddict-item]`. I reproduced LangGraph's behaviour in the sandbox (`langgraph 1.2.19`): a key set by node 1 that is not in the `TypedDict` schema is `None` in node 2 and absent from the final result. The declared requirement is only `langgraph>=0.0.40`, so the installed version matters; re-run the same 10-line check against the version you actually deploy.

**Impact.** `synthesis` computes `state["derived_sentences"]`; `output_guard.apply_output_guard` (running inside the *next* node, `answer_verifier`) reads `state.get("derived_sentences")` to whitelist arithmetic-derived sentences (e.g. "increased by $X (+Y %)"). In the live graph that whitelist is always empty, so `drop_ungrounded` may remove legitimately derived sentences. Unit tests call the functions directly and cannot see this.

**Fix.** `src/findocgpt/agents/state.py`, in the **uncommented** `FinDocState` class (the second one in the file), add after `quarantined_chunks: list[dict[str, Any]]`:
```python
    derived_sentences: list[str]
    clean_query: str
    _debug_alias_map: dict
    _debug_overridden_answer: str | None
```
Then add a graph-level test (compile the real graph with fake LLM/stores) asserting that `output_guard` sees `derived_sentences`. Also: `citation_checks` is declared but never written anywhere — remove it or use it.

### A6. Ingest failure reason is lost (P1)

**Evidence.** `ingestion/ingestion_pipeline.py`, `except Exception as exc:` block (~line 371) calls `pg.update_filing_status(filing_id, status="failed")` with no `error`, then **returns** `IngestionResult(status="failed", error=str(exc))` instead of raising. `api/main.py::_run_ingest_background` ignores the return value and only records an error in *its own* `except`, which therefore never fires for pipeline failures. `update_filing_status` accepts `error=` and writes `error = %s` unconditionally.

**Impact.** `GET /ingest/{id}` returns `status: "failed"` with `error: null` for every pipeline failure (SEC fetch, parse, embedding, Pinecone). Debugging requires server logs.

**Fix.** `src/findocgpt/ingestion/ingestion_pipeline.py`, in that `except` block:
```python
    except Exception as exc:
        pg.update_filing_status(
            filing_id,
            status="failed",
            error=str(exc),
        )
```

---

## B. Design divergence and operational risk

### B1. Configuration that nothing reads (P1)

| File / block | Reality |
|---|---|
| `embedding.yaml` | Not loaded. Embedder name, dimension (384 default in `PineconeConfig`), chunk sizes (`chunker.py` constants) and reranker name (env `RERANK_MODEL` or constant) are in code. The YAML says chunks are measured with `cl100k_base`; the chunker counts whitespace words. |
| `verification.yaml` | Not loaded. Tolerances (1.0 %, $100,000) are function defaults; `supported_concepts: [revenue, net_income]` disagrees with the six concepts in `CONCEPTS`; `judge_model` is not used. |
| `eval.yaml` | Not loaded. Its dataset paths (`data/eval_sets/…`) do not match the repo layout (`eval_sets/…`). |
| `agents.yaml → llm:`, `ablation:` | Not loaded (see B2). |
| `retrieval.yaml → rerank_by_query_type.drift`, `metadata_filtering`, `sec_api` | Dead: drift no longer ranks (ADR-007); the other two blocks have no reader. |

**Why it matters.** Several comments say "do not change this value without re-running calibration" about values that cannot affect behaviour, and a reader changing `embedding.yaml` will believe they re-configured the system.

**Fix.** Pick one per file — wire it or delete it. Cheapest path: a single `findocgpt/config.py` that loads each YAML once, with the code constants as defaults, and have `embedder.py`, `chunker.py`, `numeric_verifier.py`, `PineconeConfig` read from it. Add a test that fails if a YAML key has no reader.

### B2. LLM roles are not separated; judge silently degrades (P1)

**Evidence.**
- `api/main.py` lifespan calls `build_groq_call_llm()` **once** with defaults, and the same closure serves decomposer, synthesis, drift, relevance gate and `LLMJudgeEntailmentChecker`.
- `agents.yaml` has `llm.roles.entailment_judge` (`fallback_models: []`, "fail fast … rather than silently degrading the calibrated judge") and `llm.roles.drift_extraction`. No code reads them.
- `groq_client.DEFAULT_FALLBACK_MODELS = ("openai/gpt-oss-20b",)` is applied by default, so on a TPD limit **the judge silently moves to the 20B model** — the exact incident the YAML comment describes.
- `LLMJudgeEntailmentChecker.__init__` takes `model=os.getenv("JUDGE_MODEL")` and stores `self.model`; it is never used, and defaults to `None` when the variable is unset. README's quick-start tells users to set `JUDGE_MODEL`; it has no effect.
- The recorded judge calibration (κ = 0.563, n = 7) therefore describes a model that may not be the one answering.

**Fix.** `src/findocgpt/api/main.py`, in `lifespan` where `call_llm = build_groq_call_llm()` is created:
```python
        call_llm = build_groq_call_llm()
        judge_llm = build_groq_call_llm(model="openai/gpt-oss-120b", fallback_models=())
        entailment_checker = LLMJudgeEntailmentChecker(call_llm=judge_llm)
```
and pass `judge_llm` also to the relevance gate if you want it inside the calibrated boundary (that call is made in `answer_verifier_node` via the `call_llm` argument; change `build_graph(call_llm=…)` accordingly or add a second parameter). Then delete `JUDGE_MODEL` and `self.model` from `citation_checker.py`, or make them real.

### B3. Least privilege is declared, not enforced (P1)

**Evidence.** `tool_bindings.get_tools_for_agent` is called for `"supervisor"` (`[]` — passes trivially) and `"drift_agent"` (one tool, `get_evidence_pack`, the only `@register_tool` in the code base). Entries for `entity_resolution`, `year_resolution`, `numeric_verifier`, `citation_checker`, `bull_agent`, `bear_agent`, `moderator` reference tools that do not exist; the bull/bear/moderator agents do not exist at all (the `ablation.bull_bear_moderator_enabled` flag is unread). `DriftAgent.run` calls `get_evidence_pack(state)` directly; the stored `self._tools` list is not what restricts it. Every node can read and write the whole `FinDocState`.

**Impact.** The claim "an agent's tool list is built only from its entry here" is true for no agent in practice. Today the real controls are structural (nodes are plain functions with injected dependencies), which is fine — but call it that.

**Fix.** Either (a) delete unused YAML entries and the claim, keeping the startup check for the two agents that use it; or (b) make nodes receive a narrowed state/tool object built from the binding table, and test that a node cannot access an undeclared tool.

### B4. No authentication or rate limiting; unbounded cost surface (P1)

**Evidence.** `api/main.py`: only `/research` debug output is token-gated. `/research`, `/research/stream`, `/ingest`, `/coverage`, `/chunks` are open. With `ENABLE_INGEST=1`, `year_resolution` → `_make_trigger_ingest` lets an anonymous `/research` call for *any* CIK and year download a 10-K from SEC, embed it on CPU, write to Pinecone and rewrite the BM25 file. `research()` returns `detail=f"internal error: {exc}"` on any exception.

**Impact.** Easy to exhaust Groq quota, Pinecone writes, CPU and SEC rate limits; internal error text (including DB/driver messages) is exposed.

**Fix.** (1) API-key dependency on all non-health routes; (2) per-key rate limit; (3) separate the ingest trigger from `/research` (allow only an allow-list of CIKs, or require an admin key); (4) return a generic 500 body plus a request id, log the exception server-side.

### B5. Persistence and concurrency hazards (P1)

- **BM25 file**: `BM25Store._save` does `json.dump` straight into the live path on every `write_chunks` / `delete_filing`. A kill mid-write corrupts the file and `_load` will raise at next start. Fix in `storage/bm25_store.py::_save`: write to `index_path.with_suffix(".tmp")` then `os.replace(tmp, index_path)`.
- **One DB connection** (`PostgresStore._conn`) is shared by FastAPI's threadpool, 4-worker retrieval pools, verifier threads and the ingest background thread. `_ensure_conn`'s reconnect is unguarded. Use `psycopg2.pool.ThreadedConnectionPool` and check out a connection per `_cursor()`.
- **Shared scratch file**: `synthesis_node` overwrites `data/traces/last_synthesis_prompt.txt` on every non-drift request. Concurrent requests race, and the file contains retrieved filing text. Gate behind an env flag or write per-request names.
- **Per-query trace** (`run_query → dump_trace`) is always on, relative to CWD, with no retention. Add a retention policy or make it opt-in.
- **Missing indexes**: lookups filter `ingested_filings` on `(cik, fiscal_year)` and `chunks` on `item_key`; neither is indexed. Harmless now, relevant when the corpus grows. `concept_search` does `LOWER(content) LIKE '%…%'` over all child chunks of the selected filings.

### B6. Packaging and deployment gaps (P1)

- The archive has no `pyproject.toml`, `setup.py`, lock file, Dockerfile or CI config; README says `pip install -e ".[dev]"` and `cp .env.example .env`, and neither `pyproject.toml` nor `.env.example` is present. Dependencies are lower-bound only (`>=`), so builds are not reproducible. `psycopg` v3 is missing (A4); `tiktoken` is not needed because the chunker does not use it.
- `docker-compose.yml` runs only Postgres, with `external: true` on the volume, so a fresh clone fails until `docker volume create findocgpt_signalledger_pgdata` is run.
- `schema.sql` is applied only on first start of an empty volume; the `error` column was added by a trailing `ALTER TABLE … ADD COLUMN IF NOT EXISTS` in the same file. There is no migration mechanism for future changes.
- The compose project is named `signalledger` while everything else is `findocgpt`.

### B7. One fiscal-year rule for every company (P1)

**Evidence.** `ingestion_pipeline.ingest_filing`: `fiscal_year = filing.report_date.year`. `year_resolution` itself documents "calendar widening is a heuristic. Exact mapping needs the company's FY-end month" as a KNOWN LIMITATION.

**Impact.** Companies that label a fiscal year by a different convention than the calendar year of the period end (commonly 52/53-week filers whose year ends in January/February) can be off by one, so "fiscal 2023" may resolve to the wrong filing. I did not test specific tickers; verify against the companies you care about.

**Fix (suggestion, not in the code today).** Derive the label from the filing's own fiscal-year metadata (XBRL `dei:DocumentFiscalYearFocus` is the usual source) and store it next to `report_date`; test against the specific tickers you serve.

### B8. Observability (P2)

Logging is configured at WARNING; per-node timings and retrieval debug lines are emitted at WARNING to be visible. `/health` checks Postgres only (not Pinecone, Groq reachability, BM25 load or model warm-up). No request id flows through logs or traces. Add a request-id middleware, move timing to INFO with structured fields, and extend `/health` (with a cheap Pinecone `describe_index_stats`).

---

## C. Documentation, API surface, hygiene

### C1. README contradicts the code (P1)

| README says | Code does |
|---|---|
| Query-pipeline and architecture diagrams have no `evidence_guard` or `output_guard` | Both exist and run on every query |
| Drift flows `retrieval → numeric_verification → drift_agent` | `retrieval → evidence_guard → drift_agent`; drift never runs numeric verification |
| Drift retrieval: Items 1A/1C, `final_top_k = 6`, reranked | Full 1A/1C sections loaded from Postgres, no ranking; the `6` is dead config |
| Drift claims get a two-premise (`[NEW]/[REMOVED]/[CHANGED]`) entailment check | Live path uses `_verify` quote anchoring; `check_comparison_claim` is defined in `citation_checker.py` and has no caller in `src/` or `scripts/` (tests may call it) |
| Drift output "must cite chunk IDs that actually exist" via schema validation | Quote-anchor verification of each summary; blocks not summarised stay `unsummarized` |
| "Live-ingest wiring is partly disabled in the supervisor" | Wired through `state["trigger_ingest_fn"]` and live when `ENABLE_INGEST=1`; only an unused parameter of `build_graph` is commented out |
| `agents.yaml` "enforces" per-agent tools | Enforced for one agent (B3) |
| Set `JUDGE_MODEL` in `.env` | Ignored (B2) |
| Golden set at `data/eval_sets/…` | Files are in `eval_sets/` at repo root |

Also stale in code: the `numeric_verification.py` module docstring says synthesis "does not currently read" `numeric_verifications`; `synthesis`, `answer_verifier` and `output_guard` all do.

**Fix.** Regenerate README diagrams from `ARCHITECTURE.md` and add a CI check that the node list in the README equals `graph.nodes`.

### C2. API strips the judge's output (P1)

`ResearchResponse.verification` uses `VerificationItem` with four fields. `verification_report` entries also carry `rationale`, `evidence_quote` and `parent_chunk_id`; Pydantic drops them. The README advertises verbatim evidence quotes, but clients cannot receive them. Fix in `api/main.py`: add `rationale: Optional[str] = None`, `evidence_quote: Optional[str] = None`, `parent_chunk_id: Optional[str] = None` to `VerificationItem`.

### C3. `partial_result` is overloaded (P1)

It is set when: resolution failed; years missing; retrieval empty; answer relevance failed; all claims failed; **and** when `output_guard` *replaced* the answer with the XBRL canonical value or *trimmed* ungrounded sentences. A client cannot tell "no answer" from "answer corrected". Replace with `status ∈ {ok, corrected, partial, failed}` plus a `warnings[]` list; keep `partial_result` as a deprecated alias for one release.

### C4. Repository hygiene (P2)

- At least ~4,600 lines of commented-out earlier versions sit above live code in 9 files (`supervisor.py` ~500, `synthesis.py` ~1,090, `drift_agent.py` ~850, `citation_checker.py` ~780, `postgres_store.py` ~390, `answer_verifier.py` ~450, `output_guard.py` ~280, `drift_alignment.py` ~170, `state.py` ~120), plus smaller blocks elsewhere. Git history is the right place for them; they make every grep ambiguous (several results in this review needed manual de-duplication).
- `__pycache__/`, `*.egg-info/` and `.pyc` files are in the archive. `.gitignore` ignores `DRIFT_AGENT.md`, `archive` and `archives`, yet they are shipped.
- `scripts/` mixes tooling with one-off scratch (`debug_gqa_018.py`, `test_ads_revenue.py`, `where_is_chunk_cisco.py`, …); some carry hard-coded ids. `docs/archive/` contains files named `…delete_later_v2.md` / `…delete_later_v10.md`.
- Two `sanitize_query` calls on the same query (API and synthesis) — keep one.

### C5. Evaluation does not measure what is served (P1)

- `eval/ablation_runner.py::run_full_ablation` states: "No concept/hint/section args = stage ablation, not prod-with-LLM." Served queries use `section_hint`, `search_hint`, `concept`, per-type `top_k` (numeric = 8), interleaving and fallbacks. **None of that is covered by the published R@5 / MRR.**
- README states answer faithfulness, citation accuracy, numeric accuracy, latency and cost are "not yet measured"; `eval.yaml` lists them as tracked metrics.
- Judge calibration is κ = 0.563 on n = 7 (config comment and README), against a stated target of 20–30 pairs; entailment accuracy is therefore unvalidated, and (B2) the judged model may not be the calibrated one.

**Fix.** Add an ablation stage that calls the supervisor's real retrieval node with decomposer output (cached LLM outputs for determinism); run `scripts/run_e2e_eval.py` on the golden set with the judge fixed to the calibrated model; label ≥ 25 judge pairs before quoting κ.

---

## What is worth keeping

Not praise — these are decisions that hold up under the code and should survive refactoring:

1. **Postgres-anchored three-store design with reconciliation** (ADR-001) — the right shape for a corpus that must be rebuildable.
2. **Drift as deterministic alignment + verified phrasing** (ADR-006/007) — the only part of the system where "removed" claims are defensible.
3. **Scoping enforced three times** (Pinecone filter, post-filter, CIK backstop) with a loud log if the last one ever fires.
4. **Honest statuses** (`UNVERIFIED`, `INSUFFICIENT_EVIDENCE`, `unsummarized`, `withheld_injection`) instead of forcing a pass/fail.
5. **Dependency injection of LLM / stores / embedder into nodes**, which is why 295 tests run offline.

## Suggested order of work

1. A5, A6, A2, A1 (all XS/S; each is a few lines).
2. A3 and A4 (decide the `partial` policy first; add `psycopg`-free concept lookup).
3. B2 (restores the validity of the calibrated judge), then B4 (before any public exposure).
4. C1/C2/C4 (documentation honesty and noise), then B1/B3 (delete or wire config).
5. C5 (measure the real pipeline) — this is what turns the README's numbers into evidence about the product.
