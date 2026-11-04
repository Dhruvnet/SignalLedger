# FinDocGPT

Agentic RAG over SEC 10-K filings. Ask a question about one company and get a cited answer. Numeric answers are cross-checked against SEC XBRL data, prose claims are checked by an entailment judge, and a separate path compares risk-factor language between two fiscal years ("drift").

> **Status: research / portfolio system, not production.** Read [Known issues](#known-issues) before trusting any output. How it works internally is in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## What it does

| You ask | Query type | What happens |
|---|---|---|
| "What was Apple's net income in fiscal 2023?" | `numeric` | Retrieves filing text, extracts the number, cross-checks it against SEC XBRL. When XBRL has the value, the answer is written by code, not the LLM. |
| "What did Tesla say about supply chain risk in 2023?" | `general` | Hybrid retrieval (dense + BM25), rerank, LLM answer with chunk citations, each claim checked by an entailment judge. |
| "How did NVIDIA's Item 1A language change between fiscal 2022 and 2023?" | `drift` | Loads both full sections, aligns sentences by embedding, reports new / removed / changed blocks with quoted evidence. |

Constraints you will hit: **one company per request**, only filings you have ingested, 10-K sections only.

## Features (things that work today)

- Parent/child chunking of 10-K Items; child chunks are searched, parent chunks give context
- Hybrid retrieval: Pinecone dense + BM25 sparse, RRF fusion, cross-encoder rerank
- Deterministic numeric concept lookup pinned into the candidate set for numeric questions
- Dual-path numeric verification (filing text vs XBRL) for 5 concepts: revenue, net income, interest income, interest capitalized, operating cash flow
- Per-claim citation checking with an LLM entailment judge plus two no-LLM gates
- Prompt-injection handling on retrieved text and on the query
- Year-over-year drift detection for Items 1A and 1C
- FastAPI service with SSE progress streaming and background ingestion
- Evaluation harness: retrieval ablation with significance tests, end-to-end eval, injection eval, judge calibration

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (fixed graph, no tool-calling agents) |
| LLM | Groq, `openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b` on daily quota |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, local CPU) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU) |
| Vector store | Pinecone (child chunks only) |
| Lexical | BM25 (`rank-bm25`), persisted as one JSON file |
| Source of truth | PostgreSQL 16 |
| Structured data | SEC XBRL `companyconcept` API |
| API | FastAPI + Uvicorn |
| Eval judge | Google Gemini (end-to-end eval script only) |

## Prerequisites

- Python **3.11+**
- Docker (for Postgres)
- A **Pinecone** account and an index you create yourself (see step 3)
- A **Groq** API key
- A SEC-compliant `User-Agent` string (`"Your Name your.email@example.com"`). SEC returns 403 without one.
- Network access to `huggingface.co` on first run (model weights download)
- Optional: a Gemini API key, only for `scripts/run_e2e_eval.py`

CPU is enough. The drift path embeds hundreds of sentences per request on CPU, so expect it to be the slowest query type.

## Installation

```bash
git clone <your-repo-url> findocgpt && cd findocgpt
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`pyproject.toml` was reconstructed from the old `egg-info` plus the imports found in the code. A dry-run resolves cleanly, but a full install has not been verified, so dependency pins are unconfirmed. `pinecone>=9` is required (older versions lack the `pinecone.errors.exceptions` module the code imports). If something is missing, run `pip freeze` in a working environment and pin from that.

## Configuration

```bash
cp .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | yes | Read by `docker-compose.yml` to create the database |
| `POSTGRES_DSN` | **yes** | App connection string, e.g. `postgresql://user:pass@localhost:5432/dbname`. Set this one. Some code reads it directly and ignores `DATABASE_URL`. |
| `DATABASE_URL` | no | Fallback alias that only `PostgresStore` accepts |
| `GROQ_API_KEY` | yes | All LLM calls |
| `PINECONE_API_KEY` | yes | Vector store |
| `PINECONE_INDEX_NAME` | no | Defaults to `findocgpt` |
| `SEC_USER_AGENT` | yes | SEC EDGAR requests |
| `ENABLE_INGEST` | no | `1` allows `POST /ingest` and auto-ingest from `/research`. Default `0` (off). |
| `DEBUG_TOKEN` | no | If set, `X-Debug-Token` + `"debug": true` returns a trace. Unset means debug is always off. |
| `CORS_ORIGINS` | no | Comma-separated. Default `http://localhost:3000,http://127.0.0.1:3000` |
| `BM25_INDEX_PATH` | no | Default `data/processed/bm25_index.json` |
| `RERANK_MODEL` | no | Override the reranker model name |
| `FINDOC_TRACE_DIR` | no | Per-query trace JSON directory, default `data/traces` |
| `FINDOC_DRIFT_DUMP` | no | Path to dump drift blocks for threshold calibration |
| `GEMINI_API_KEY`, `EVAL_JUDGE_MODEL` | eval only | End-to-end eval judge. Check the model id exists for your key. |

Tunable pipeline parameters live in `configs/`. **Only `retrieval.yaml` and parts of `agents.yaml` are actually read by the code.** See [ARCHITECTURE.md §15](ARCHITECTURE.md#15-configuration-and-tunables) before editing the others.

## Running it

### 1. Start Postgres

The compose file expects a pre-existing external volume:

```bash
docker volume create findocgpt_signalledger_pgdata
docker compose up -d
```

`schema.sql` runs automatically **only on the first start of an empty volume**.

### 2. Create the Pinecone index

The code never creates it. Create an index named `findocgpt` (or whatever `PINECONE_INDEX_NAME` says) with **dimension 384**. The code does not set a metric; cosine is the natural choice for BGE embeddings, but confirm this against your own retrieval results.

### 3. Ingest filings

Retrieval returns nothing until filings are indexed.

```bash
python scripts/run_ingestion.py --ticker AAPL --years 2022 2023
```

Flags: `--prefer-amendment` (prefer 10-K/A), `--fake-embedder` (offline plumbing test only, retrieval will be meaningless). A filing is `complete` only after Postgres, Pinecone and BM25 reconcile. Filings land in `ingested_filings`; raw HTML is cached under `data/raw/`.

### 4. Serve

```bash
uvicorn findocgpt.api.main:app --port 8000
```

**Run exactly one worker.** Ingest tracking and the BM25 index live in process memory. Startup loads both models and warms them up, so the first boot is slow.

### 5. Ask

```bash
curl -s localhost:8000/research \
  -H 'content-type: application/json' \
  -d '{"query": "What was net income in fiscal 2023?", "company_query": "Apple"}'
```

Drift:

```bash
curl -s localhost:8000/research \
  -H 'content-type: application/json' \
  -d '{"query": "How did risk factor language change between fiscal 2022 and fiscal 2023?", "company_query": "Tesla"}'
```

Response shape:

```json
{
  "answer": "string or null",
  "citations": ["<chunk_id>", "..."],
  "verification": [
    {"claim_id": "...", "cited_chunk_id": "...", "label": "entail", "passed": true}
  ],
  "partial_result": false,
  "partial_result_reason": null
}
```

Always check `partial_result` and `verification`. A response with `partial_result: true` is incomplete by design, and its reason tells you why (for example "FY2022 not ingested", or "retrieval returned zero chunks").

Streaming progress (one SSE event per graph node, then `done`):

```bash
curl -N localhost:8000/research/stream -H 'content-type: application/json' \
  -d '{"query": "...", "company_query": "Microsoft"}'
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /research` | Run the pipeline. Body: `query` (≤1000 chars), `company_query` (optional, ≤100), `debug`. |
| `POST /research/stream` | Same, as Server-Sent Events: `{"type":"progress","node":...}` then `{"type":"done","result":...}` or `{"type":"error",...}`. |
| `POST /ingest` | Start background ingest for `company_query` + `fiscal_year`. Returns 202. 403 unless `ENABLE_INGEST=1`. |
| `GET /ingest/{filing_id}?wait=N` | Ingest status; long-polls up to 120 s. |
| `GET /coverage` | Ingested companies and years. `include_incomplete=true` also counts non-complete rows. |
| `GET /chunks?ids=a,b&parent=true` | Fetch cited chunks, max 20 per call. |
| `GET /health` | Postgres liveness. |

Requests naming several companies ("Apple vs Microsoft") get a 422. LLM outages return 502, not a fake partial result. When a needed year is not ingested and `ENABLE_INGEST=1`, `/research` starts the ingest in the background and returns a partial result telling you to retry in roughly 30 to 60 seconds.

## Project structure

```
configs/                 retrieval, embedding, agents, verification, eval (see "Configuration" caveat)
src/findocgpt/
  agents/                graph, entity/year resolution, decomposer, drift, synthesis, verifiers, guards
  retrieval/             dense, sparse (BM25 + concept search), RRF fusion, rerank, orchestrator
  ingestion/             SEC client, HTML parser, chunker, embedder, XBRL client, pipeline
  storage/               Postgres, Pinecone, BM25 JSON, reconciliation, schema.sql
  verification/          numeric verifier, citation checker, XBRL verdict, conflict check, relevance gate
  security/              chunk sanitizer, provenance wrapper, injection eval
  eval/                  metrics, ablation, significance, e2e scoring, judge calibration, reports
  tracing/               per-query JSON trace
  api/main.py            FastAPI app
scripts/                 ingestion, eval runners, golden-set tooling, debugging helpers
tests/                   unit/ and eval/
docs/                    ARCHITECTURE, IMPROVEMENTS, DRIFT_AGENT, plus eval reports and run outputs
                         (docs/archive/ is history)
eval_sets/               golden QA, injection corpus, snapshots
```

## Testing and evaluation

```bash
pytest tests/unit tests/eval
```

**Test status: not verified.** The suite has not been run as part of documenting this repo. [DRIFT_AGENT.md](DRIFT_AGENT.md) says only the original Phase 1 drift tests were ever confirmed passing, so expect some failures around drift and supervisor tests.

Eval scripts (repo root):

```bash
python scripts/run_ablation.py                    # retrieval ablation, writes a report to docs/
python scripts/run_e2e_eval.py --n 12             # end-to-end + Gemini judge, ~10 s sleep between questions
python scripts/run_injection_eval_pipeline.py --dry-run
python scripts/run_judge_calibration.py
```

**Path gotcha:** about 40 references in `scripts/` and `src/` expect eval data at `data/eval_sets/`, but this snapshot keeps it at `eval_sets/`. Move or symlink it: `mkdir -p data && ln -s ../eval_sets data/eval_sets`.

### Results so far

Retrieval ablation, n = 300 questions, gold-chunk hit metrics, 95% bootstrap CIs (from `docs/ablation_report_filtered.md`):

| Stage | R@5 | MRR |
|---|---|---|
| naive baseline | 0.782 | 0.656 |
| sparse (BM25) | 0.857 | 0.728 |
| hybrid RRF | 0.886 | 0.762 |
| full pipeline | 0.899 | 0.795 |

The end-to-end gain over naive is statistically significant. The individual steps after BM25 are not separable from noise at this sample size.

End-to-end run, n = 49 (`docs/e2e_summary.json`, 48 completed):

| Metric | Result |
|---|---|
| Answered | 46 / 48 |
| Gold chunk in evidence | 47 / 48 |
| Cited a gold chunk | 36 / 48 (75%) |
| Strict pass (a floor) | **19 / 48 (40%)**, 95% CI 27% to 54% |
| Verified and cited gold, but no gold value to grade | 12 / 48 |
| cross_year strict pass | 2 / 9 |
| LLM-judged faithfulness (n = 41) | 0.994 |


## Known issues

Short list. IDs refer to [IMPROVEMENTS.md](IMPROVEMENTS.md), which holds every defect with evidence and a fix.

- **Single worker only.** In-process state; multiple workers corrupt ingest tracking. (B5)
- **New filings are invisible to BM25 until restart.** The BM25 index is cached in memory and never rebuilt after live ingest. Dense search sees them; the sparse leg does not. (A1)
- **Chunk sizes are counted in words, not tokens.** Child chunks up to 500 words can exceed the 512-token limit of the embedder and reranker, so their tails are likely truncated. (B9)
- **Most YAML configs are not read by the code.** Editing `embedding.yaml`, `verification.yaml` or `eval.yaml` changes nothing. (B1)
- **The entailment judge can silently fall back to a smaller model** (`gpt-oss-20b`) when the daily token quota runs out, despite what `agents.yaml` says. (B2)
- **Judge calibration is preliminary** Cohen's kappa 0.65, 80% agreement, n = 25 labeled pairs (Item 1A, Apple/Microsoft/Tesla, FY2022 to FY2023). Wide confidence interval; the pool is not drawn from general-query claims, which is where the judge is used. (C5)
- **Drift output is a candidate finder, not a verified diff.** No recall or precision has been measured. A quote-anchored summary proves the quote exists, not that the summary is right. See [DRIFT_AGENT.md](DRIFT_AGENT.md).
- **No authentication or rate limiting** on the API. (B4)
- **Every request writes evidence text to disk** under `data/traces/`. (B5)
- Company-name leftovers: the compose project is `signalledger` and `GET /` returns "SignalLedger API". (B6)

## Further reading

- [ARCHITECTURE.md](ARCHITECTURE.md): design, data flow, decisions and trade-offs, evaluation
- [IMPROVEMENTS.md](IMPROVEMENTS.md): defects, risks and fixes, in priority order
- [DRIFT_AGENT.md](DRIFT_AGENT.md): drift detection in depth

## License

No license. Private repository; all rights reserved unless one is added.