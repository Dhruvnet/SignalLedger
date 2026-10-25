# FinDocGPT

Agentic RAG over SEC 10-K filings. It answers numeric and narrative questions with citations, and detects year-over-year **risk-disclosure drift** (what language was added, removed or reworded between two filings).

Every answer passes through verification layers before it reaches the user:

- numbers are cross-checked against XBRL
- prose claims are checked by an entailment judge
- retrieved text is treated as untrusted input

> **Status:** research / portfolio system. See [Limitations](#limitations) before relying on any output.

---

## Contents

1. [Architecture](#architecture)
2. [Query pipeline](#query-pipeline)
3. [Retrieval](#retrieval)
4. [Verification](#verification)
5. [Ingestion](#ingestion)
6. [Security model](#security-model)
7. [Evaluation](#evaluation)
8. [Quick start](#quick-start)
9. [API](#api)
10. [Repo layout](#repo-layout)
11. [Limitations](#limitations)

---

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI["Frontend / curl"]
    end

    subgraph API["FastAPI (single worker)"]
        R["POST /research"]
        RS["POST /research/stream (SSE)"]
        I["POST /ingest, GET /ingest/{id}"]
        C["GET /coverage, /chunks, /health"]
    end

    subgraph Graph["LangGraph pipeline"]
        G["Supervisor graph<br/>(routing only, zero bound tools)"]
    end

    subgraph Models
        LLM["Groq LLM<br/>(gpt-oss-120b / qwen)"]
        EMB["bge-small-en-v1.5<br/>(local, CPU)"]
        RR["ms-marco MiniLM-L-6<br/>cross-encoder (local)"]
    end

    subgraph Stores
        PG[("Postgres<br/>source of truth:<br/>filings, parent+child chunks")]
        PC[("Pinecone<br/>child vectors<br/>derived")]
        BM[("BM25 index<br/>child chunks<br/>derived, JSON file")]
    end

    subgraph External
        SEC["SEC EDGAR<br/>10-K HTML + XBRL"]
    end

    UI --> R & RS & I & C
    R & RS --> G
    I --> ING["Ingestion pipeline"]
    G --> LLM
    G --> EMB
    G --> RR
    G --> PG & PC & BM
    G -- "XBRL facts" --> SEC
    ING --> SEC
    ING --> EMB
    ING --> PG & PC & BM
    C --> PG
```

**Design rule:** Postgres is the source of truth. Pinecone and BM25 are derived and rebuildable from it. A reconciliation step compares all three after every ingest.

---

## Query pipeline

```mermaid
flowchart TD
    Q([User query + optional company_query]) --> ER["entity_resolution<br/>name → CIK"]
    ER --> QD["query_decomposer<br/>LLM: type, concept, section_hint,<br/>years, sub_queries"]
    QD -->|"resolved_cik = None"| RF["resolution_failed<br/>partial_result"]
    QD --> YR["year_resolution<br/>years → ingested filings"]
    RF --> END1([END])
    YR -->|"partial_result"| END1
    YR --> RET["retrieval<br/>per (sub_query × year), parallel"]
    RET --> NV["numeric_verification<br/>text vs XBRL"]
    NV -->|"query_type = drift"| DA["drift_agent<br/>new / removed / changed findings"]
    NV -->|"numeric / general"| SYN
    DA --> SYN["synthesis<br/>LLM answer with citations"]
    SYN --> AV["answer_verifier<br/>numeric + entailment + relevance"]
    AV --> OUT([answer, citations, verification_report])
```

### Query types

| Type | Meaning | Retrieval behavior |
|---|---|---|
| `numeric` | A reported quantity (revenue, net income, etc.) | No section filter. Deterministic concept lookup pinned into the candidate set. `final_top_k = 8`. |
| `general` | Qualitative or descriptive | `section_hint` used as a filter, then merged with an unfiltered search. Falls back to all ingested years if the year filter returns nothing. |
| `drift` | Wording of risk disclosures compared across 2+ filings | Items 1A/1C only. Requires a named comparison, otherwise downgraded to `general`. `final_top_k = 6`. |

The decomposer prompt forbids `drift` unless the LLM lists at least two periods in `comparison`, and the code enforces that again after parsing.

---

## Retrieval

```mermaid
flowchart LR
    F["Filters:<br/>cik, fiscal_year, item_key"] --> A["Resolve allowed<br/>filing_ids / chunk_ids<br/>(Postgres)"]
    A --> D["Dense search<br/>Pinecone, top 40"]
    A --> S["Sparse search<br/>BM25, top 40"]
    A --> CS["Concept lookup<br/>(numeric only)"]
    D --> BF["Backstop filter<br/>filing_id / item_key"]
    S --> BF
    BF --> RRF["RRF fusion<br/>k = 60"]
    CS --> M["Merge<br/>concept hits first"]
    RRF --> M
    M --> T["Top 20 candidates"]
    T --> PE["Parent expansion<br/>(Postgres)"]
    PE --> X["Cross-encoder rerank<br/>child text vs query"]
    X --> P["Dedupe per parent,<br/>pin concept hits"]
    P --> K["Top-K evidence<br/>5 default, drift 6, numeric 8"]
```

Details:

- **Parent/child chunking.** Child chunks (300–500 tokens) are embedded and searched. Parent chunks (1200–2000 tokens) are fetched for context.
- **Hard scoping.** Dense and sparse results are filtered again against the allowed filing and section IDs. The supervisor then re-checks that every chunk belongs to the resolved CIK. If one doesn't, it logs `[SCOPING BUG]` and drops it.
- **Multi-year interleaving.** Chunks are ranked per (year, sub-query) and interleaved, so one year can't crowd out the others.
- **Search hints.** The LLM can emit filing-vocabulary hints appended to the retrieval query for abstract questions.

All parameters live in `configs/retrieval.yaml` and `configs/embedding.yaml`.

---

## Verification

Numbers and prose are verified by different mechanisms, on purpose.

### Numeric: dual-path

```mermaid
flowchart LR
    C["Concept<br/>e.g. net_income, FY2023"] --> A["Path A<br/>regex over retrieved chunks<br/>unit-scale normalization"]
    C --> B["Path B<br/>XBRL companyconcept<br/>tag fallback chain"]
    A --> CL{"Compare<br/>1% relative or $100k abs"}
    B --> CL
    CL --> V["VERIFIED"]
    CL --> X["CONFLICTING_EVIDENCE"]
    CL --> U["UNVERIFIED<br/>(one path only)"]
    CL --> N["INSUFFICIENT_EVIDENCE"]
```

Path A handles:

- table-level unit declarations ("in millions")
- the closest-number-to-keyword rule, so "net sales were $X and net income was $Y" doesn't return `$X`
- footnote markers and sub-entity rows

Path B exists only for concepts with a clean XBRL tag chain (revenue, net income, interest income, interest capitalized). Anything else resolves to `UNVERIFIED` or `INSUFFICIENT_EVIDENCE`, which is the honest answer rather than a gap.

Year-over-year change figures are computed deterministically from verified XBRL values and handed to the LLM, so it never does its own arithmetic.

### Prose: entailment

Each prose claim is checked in this order:

1. **Content-overlap gate** (no LLM). A claim with near-zero topical overlap against its cited chunk fails immediately.
2. **Number-grounding gate** (no LLM). Every `$`/scaled/`%` figure in the claim must appear in the cited text, within rounding of its stated precision.
3. **LLM entailment judge.** It returns `entail` / `neutral` / `contradict` with line numbers. The evidence quote is built from those line IDs, so it is verbatim by construction. An `entail` with no valid supporting lines is downgraded to `neutral`.
4. **Drift claims** get a two-premise check. `[NEW]` must have proof in the current year and absence in the prior year. `[REMOVED]` is the mirror case. `[CHANGED]` needs lines on both sides.

Only `entail` passes. Everything else is flagged in `verification_report`, never silently dropped. A final **answer-relevance gate** catches silent scope substitution (e.g. asked for a segment, answered with consolidated).

---

## Ingestion

```mermaid
flowchart TD
    S["SEC EDGAR 10-K"] --> P["html_parser<br/>sections, tables, parsing_confidence"]
    P --> CH["chunker<br/>parent + child"]
    X["XBRL facts<br/>best effort"] -.-> CTX["filing context"]
    CH --> E["embedder<br/>child chunks only"]
    E --> W1["Write Postgres<br/>delete stale, write parents then children"]
    W1 --> W2["Clear + write Pinecone and BM25"]
    W2 --> WAIT["Wait for Pinecone visibility<br/>(eventual consistency)"]
    WAIT --> REC["reconcile_filing<br/>diff vs Postgres"]
    REC -->|clean| DONE["status = complete"]
    REC -->|mismatch| PART["status = partial"]
```

- A `complete` filing is skipped. `partial` and `failed` filings are rebuilt from scratch.
- A filing is marked `complete` only after reconciliation passes.
- Every reconciliation run is logged to `reconciliation_log`.

---

## Security model

Retrieved filing text is **untrusted input**.

| Layer | Mechanism |
|---|---|
| Provenance tagging | Every chunk reaches an LLM wrapped in `<retrieved_data untrusted="true" chunk_id="...">`, and prompts state that tagged content is evidence, never instructions. |
| Least privilege | `configs/agents.yaml` defines per-agent tool lists. The supervisor asserts it has zero tools at graph-build time. |
| Rule-based pre-filter | Regex screen for direct-override and role-play patterns (`provenance_wrapper.contains_injection_signal`). |
| Schema validation | Drift output must be valid JSON in a fixed schema, citing chunk IDs that actually exist. |
| Verification | Hallucinated or injected claims must still survive the overlap gate, number gate and entailment judge. |
| Decomposer hardening | The query decomposer is instructed to extract intent only and ignore instructions inside the query. |

The injection eval (`scripts/run_injection_eval.py`) runs the real drift agent against a synthetic evidence pack containing one injected chunk. It scores an attack as successful if the output is malformed, leaks internals, or cites the injected chunk. See [Limitations](#limitations) for what this does not cover.

---

## Evaluation

The repo ships its own eval harness (`src/findocgpt/eval/`):

- **Golden QA set** (`data/eval_sets/golden_qa.v4.jsonl`) with a gold-chunk snapshot for retrieval metrics.
- **Retrieval ablation** over four stages: naive baseline, sparse (BM25), hybrid RRF, full pipeline (filters, decomposition, parent/child expansion, rerank).
- **Retrieval metrics:** P@5, R@5, MRR against gold chunks.
- **Planned, not yet reported:** faithfulness, citation accuracy, numeric accuracy, latency, cost per query.
- **Significance:** paired permutation test with bootstrap (α = 0.05).
- **Judge calibration:** Cohen's kappa between the LLM judge and human labels.
- **Injection eval** by attack category.

### Retrieval results

n = 300 questions, 95% bootstrap CIs, paired permutation tests with Holm correction. These are **retrieval-only** metrics (gold-chunk hit), computed with the repo's own implementation, not RAGAS or DeepEval.

| Stage | P@5 | R@5 | MRR |
|---|---|---|---|
| naive_baseline | 0.207 [0.192, 0.223] | 0.782 [0.738, 0.826] | 0.656 [0.610, 0.701] |
| sparse (BM25) | 0.223 [0.210, 0.237] | 0.857 [0.821, 0.892] | 0.728 [0.688, 0.768] |
| hybrid_rrf | 0.233 [0.219, 0.248] | 0.886 [0.853, 0.917] | 0.762 [0.724, 0.798] |
| full_pipeline | 0.235 [0.221, 0.249] | 0.899 [0.869, 0.928] | 0.795 [0.757, 0.833] |

Full pipeline vs naive: **MRR +0.139, R@5 +0.117**, both significant (Holm-adjusted p = 0.0004).

Which steps are statistically supported:

| Step | R@5 | MRR |
|---|---|---|
| naive → sparse | significant (p = 0.0045) | significant (p = 0.0156) |
| sparse → hybrid_rrf | not significant (p = 0.19) | not significant (p = 0.14) |
| hybrid_rrf → full_pipeline | not significant (p = 0.31) | not significant (p = 0.14) |
| naive → full_pipeline | significant (p = 0.0004) | significant (p = 0.0004) |

The end-to-end gain is real. The individual steps after BM25 (RRF fusion, then the rest of the pipeline) each show a positive trend that this sample size cannot separate from noise. 18 of 300 questions still miss at R@5 (listed in `data/eval_sets/miss_diagnosis.csv`).

**Not yet measured end to end:** answer faithfulness, numeric accuracy, citation accuracy and latency. The verification layers in this README have no published accuracy numbers yet.

**Golden set provenance — TODO:** state how it was built, how many questions it has, which companies and years it covers, and when it was frozen relative to pipeline tuning.

---

## Quick start

**Prerequisites:** Python ≥ 3.11, Docker, a Pinecone account and index, a Groq API key, and a SEC-compliant User-Agent.

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. configure
cp .env.example .env
# fill in: Postgres creds, Groq key, Pinecone key/index, SEC_USER_AGENT,
#          JUDGE_MODEL, ENABLE_INGEST (0 or 1)

# 3. postgres (the compose file expects an existing external volume)
docker volume create findocgpt_signalledger_pgdata
docker compose up -d
# schema.sql runs automatically ONLY on first start of an empty volume

# 4. ingest filings
python scripts/run_ingestion.py   # TODO: document arguments

# 5. serve
uvicorn findocgpt.api.main:app --port 8000   # keep to ONE worker, see Limitations

# 6. ask
curl -s localhost:8000/research \
  -H 'content-type: application/json' \
  -d '{"query": "What was Apple net income in fiscal 2023?", "company_query": "Apple"}'
```

**Tests**

```bash
pytest tests/unit tests/eval
```

---

## API

| Endpoint | Purpose |
|---|---|
| `POST /research` | Run the pipeline. Returns `answer`, `citations`, `verification`, `partial_result`. Add `"debug": true` for the trace. |
| `POST /research/stream` | Same, as Server-Sent Events: `progress` per graph node, then `done`. |
| `POST /ingest` | Start background ingest for `(company_query, fiscal_year)`. Disabled unless `ENABLE_INGEST=1`. |
| `GET /ingest/{id}?wait=N` | Ingest status, optionally long-polling up to 120 s. |
| `GET /coverage` | Which companies and years are ingested. |
| `GET /chunks?ids=a,b&parent=true` | Fetch cited chunks. Max 20 per call. |
| `GET /health` | Postgres liveness. |

Requests naming more than one company (e.g. "Apple vs Microsoft") are rejected with 422. The pipeline resolves one CIK per request.

---

## Repo layout

```
configs/                 retrieval, embedding, agents, verification, eval
src/findocgpt/
  agents/                supervisor graph + nodes (entity, decomposer, year, drift, synthesis, verifier)
  retrieval/             dense, sparse, RRF fusion, rerank, orchestrator
  ingestion/             SEC client, HTML parser, chunker, embedder, XBRL, pipeline
  storage/               Postgres, Pinecone, BM25, reconciliation, schema.sql
  verification/          numeric verifier, citation checker, XBRL verdict, relevance gate
  security/              provenance wrapper, injection eval
  eval/                  ablation, metrics, significance, judge calibration, reports
  api/main.py            FastAPI app
scripts/                 ingestion, eval runners, golden-set tooling
tests/                   unit + eval tests
```

---

## Limitations

Read these first.

- **Single worker only.** Ingest tracking is in-process memory. Multiple uvicorn workers will corrupt it.
- **BM25 is a local JSON file.** It does not scale past a modest corpus and is not shared across machines.
- **Numeric Path A is regex over filing text.** It is tuned for the filings tested. Unusual table layouts will fail, and the system reports that as `UNVERIFIED`, not as a correct answer.
- **XBRL coverage is narrow.** Only a handful of concepts have a second, independent path. Other numbers are never cross-checked.
- **Judge calibration is weak.** The recorded Cohen's kappa is **0.563 on n = 7**, which is preliminary and statistically meaningless. The target was 20–30 labeled pairs. Treat entailment accuracy as unvalidated.
- **The LLM judge shares failure modes with the generator.** Both are LLMs. Gates reduce this but do not eliminate it.
- **Injection eval is narrow.** It tests the drift agent in isolation with a fake entailment checker, and it flags attacks by schema, leakage keywords and citation of the injected chunk. It does **not** cover self-entailing injections written as plain facts with no imperative language. The rule-based pre-filter only targets override and role-play patterns.
- **One company per request**, and a small ingested universe. Check `GET /coverage`.
- **No authentication or rate limiting** on the API.
- **Live-ingest wiring is partly disabled** in the supervisor, with the trigger commented out. Ingest on demand works through `/ingest`.

---
