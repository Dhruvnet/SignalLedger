"""
src/findocgpt/api/main.py

HTTP surface over the already-built-and-wired LangGraph pipeline
(agents/supervisor.py::run_query).

POST /research
  body:     {"query": str, "company_query": str | null, "debug": bool}
  response: {
    "answer": str | null,
    "citations": [chunk_id, ...],
    "verification": [{"claim_id", "cited_chunk_id", "label", "passed"}, ...],
    "partial_result": bool,
    "partial_result_reason": str | null
  }

POST /ingest            -> 202, starts background ingest for (company, fiscal year)
GET  /ingest/{id}       -> ingest status
GET  /health

Dependency lifecycle: embedder, pg, pc, bm25, reranker, call_llm are
constructed ONCE at process startup via FastAPI's lifespan handler and reused
across every request.

Auto-ingest (triggered from /research when a filing is missing) works from the
CIK alone. It does NOT depend on the caller passing company_query. CIK -> ticker
resolution order:
  1. any filing already stored in Postgres for that CIK (fast, no network)
  2. SEC's company_tickers.json (cached in-process after first fetch)

Background-ingest tracking:
  BackgroundTasks run in-process, so a server restart kills every in-flight
  ingest and leaves its DB row stuck at "pending"/"ingesting" forever. Two guards:
  - on startup, every leftover pending/ingesting row is marked "failed"
  - a row only counts as "in progress" if THIS process is actually working on it
  LIMITATION: the in-process tracking assumes ONE uvicorn worker. With multiple
  workers, move this state into Postgres (heartbeat / updated_at column).

Multi-company queries (PROGRESS.md §4.3, policy (b)): reject with a clear error.
Detection only fires when the company_query does NOT resolve as a whole AND
splits on a separator into >= 2 parts that each resolve to a known company.
"Johnson & Johnson", "Procter and Gamble", "Tesla, Inc." all resolve whole, so
they pass. "Apple vs Microsoft" / "AAPL, MSFT" are rejected.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import threading
import urllib.request
import time
from fastapi import Query
from contextlib import asynccontextmanager
from typing import Any, Optional
from fastapi.middleware.cors import CORSMiddleware
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from findocgpt.retrieval.rerank import RerankCandidate
from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.agents.supervisor import run_query
from findocgpt.ingestion.cik_resolver import ResolutionError
from findocgpt.ingestion.cik_resolver import resolve as resolve_cik
from findocgpt.ingestion.embedder import EmbedderError, SentenceTransformerEmbedder
from findocgpt.ingestion.fiscal_year_matcher import (
    NoMatchingFilingError,
    match_fiscal_year,
)
from findocgpt.ingestion.ingestion_pipeline import ingest_filing
from findocgpt.ingestion.sec_client import SECClientError
from findocgpt.retrieval.rerank import CrossEncoderReranker
from findocgpt.storage.bm25_store import BM25Store, BM25StoreError
from findocgpt.storage.pinecone_store import PineconeStore, PineconeStoreError
from findocgpt.storage.postgres_store import PostgresStore, PostgresStoreError
from findocgpt.verification.citation_checker import LLMJudgeEntailmentChecker
from findocgpt.security.provenance_wrapper import sanitize_query
from findocgpt.agents.supervisor import build_graph
import queue
from fastapi.responses import StreamingResponse
from findocgpt.tracing.observability import (
    current_trace_id,
    flush as flush_traces,
    observe,
    propagate,
    record_result,
    set_input,
)


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Ingest is OFF unless ENABLE_INGEST=1 in env.
INGEST_ENABLED = os.environ.get("ENABLE_INGEST", "0") == "1"

# _debug is returned ONLY if the caller sends header X-Debug-Token matching
# this env var. Unset env var = debug always off.
DEBUG_TOKEN = os.environ.get("DEBUG_TOKEN", "")


def _debug_allowed(token: Optional[str]) -> bool:
    return bool(DEBUG_TOKEN and token and hmac.compare_digest(token, DEBUG_TOKEN))
# --------------------------------------------------------------------------
# Request / response schemas (each defined exactly once)
# --------------------------------------------------------------------------


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    company_query: Optional[str] = Field(default=None, max_length=100)
    debug: bool = False


class VerificationItem(BaseModel):
    claim_id: str
    cited_chunk_id: Optional[str] = None
    label: Optional[str] = None
    passed: Optional[bool] = None
    rationale: Optional[str] = None
    category: Optional[str] = None
    evidence_quote: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    prior_chunk_ids: list[str] = Field(default_factory=list)
    current_chunk_ids: list[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    answer: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    verification: list[VerificationItem] = Field(default_factory=list)
    partial_result: bool = False
    partial_result_reason: Optional[str] = None


class IngestRequest(BaseModel):
    company_query: str = Field(..., min_length=1)
    # SEC EDGAR full-text history starts ~1994; block garbage input before it
    # reaches a live HTTP call.
    fiscal_year: int = Field(..., gt=1993, lt=2100)


class IngestAcceptedResponse(BaseModel):
    filing_id: int
    cik: str
    ticker: str
    fiscal_year: int
    status: str  # "pending" | "ingesting" | "complete"
    message: str


class IngestStatusResponse(BaseModel):
    filing_id: int
    cik: str
    ticker: Optional[str] = None
    fiscal_year: int
    status: str  # "pending" | "ingesting" | "complete" | "partial" | "failed"
    chunk_count: Optional[int] = None
    error: Optional[str] = None


# --------------------------------------------------------------------------
# Multi-company rejection -- §4.3 policy (b)
# --------------------------------------------------------------------------
_MULTI_COMPANY_SPLIT = re.compile(
    r"\s*(?:,|\band\b|\s+&\s+|\bvs\.?(?=\s|$)|\bversus\b)\s*",
    re.IGNORECASE,
)

_MULTI_COMPANY_ERROR = (
    "This looks like a request about more than one company ({company_query!r}). "
    "The API currently resolves one company per request (state.resolved_cik is "
    "singular; see PROGRESS.md §4.3). Please split this into separate requests, "
    "one per company, e.g. two calls with company_query='Apple' and "
    "company_query='Microsoft'."
)


def _resolves(name: str) -> bool:
    try:
        resolve_cik(name)
        return True
    except ResolutionError:
        return False


def _looks_like_multi_company(company_query: str) -> bool:
    # A name that resolves whole is one company, whatever punctuation it has
    # ("Johnson & Johnson", "Tesla, Inc.", "Procter and Gamble").
    if _resolves(company_query):
        return False

    parts = [p for p in _MULTI_COMPANY_SPLIT.split(company_query) if p.strip()]
    if len(parts) < 2:
        return False

    # Only reject when at least two parts are each a real company.
    # Anything else fails safely downstream with the resolver's own error.
    return sum(1 for p in parts if _resolves(p)) >= 2


# --------------------------------------------------------------------------
# Background-ingest tracking (single-worker, see module docstring)
# --------------------------------------------------------------------------
_IN_FLIGHT_STATUSES = ("pending", "ingesting")
_active_ingests: set[int] = set()
_active_lock = threading.Lock()


def _mark_active(filing_id: int) -> None:
    with _active_lock:
        _active_ingests.add(filing_id)


def _mark_inactive(filing_id: int) -> None:
    with _active_lock:
        _active_ingests.discard(filing_id)


def _is_active(filing_id: int) -> bool:
    with _active_lock:
        return filing_id in _active_ingests


def _fail_orphaned_ingests(pg: PostgresStore) -> None:
    """Rows left pending/ingesting by a previous process can never finish."""
    try:
        for row in pg.list_filings():
            if row["status"] in _IN_FLIGHT_STATUSES:
                pg.update_filing_status(
                    row["id"],
                    status="failed",
                    error="interrupted by server restart",
                )
                logger.warning(
                    "startup: marked orphaned ingest filing_id=%s as failed", row["id"]
                )
    except Exception:  # noqa: BLE001 -- never block startup on cleanup
        logger.exception("startup: orphaned-ingest cleanup failed")


# --------------------------------------------------------------------------
# CIK -> ticker (no dependence on company_query)
# --------------------------------------------------------------------------
_SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_sec_cik_to_ticker: Optional[dict[int, str]] = None
_sec_map_lock = threading.Lock()


def _load_sec_cik_to_ticker() -> dict[int, str]:
    """Fetch + cache SEC's CIK->ticker map. First ticker per CIK wins
    (file is ordered by market cap, so the primary share class comes first)."""
    global _sec_cik_to_ticker
    with _sec_map_lock:
        if _sec_cik_to_ticker is not None:
            return _sec_cik_to_ticker

        # SEC rejects requests without a descriptive User-Agent.
        user_agent = os.environ.get("SEC_USER_AGENT") or os.environ.get(
            "SEC_EDGAR_USER_AGENT"
        )
        if not user_agent:
            raise RuntimeError(
                "SEC_USER_AGENT env var not set "
                "(format: 'Your Name your.email@example.com')"
            )

        req = urllib.request.Request(
            _SEC_TICKERS_URL, headers={"User-Agent": user_agent}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            raw = json.load(resp)

        mapping: dict[int, str] = {}
        for entry in raw.values():
            cik_int = int(entry["cik_str"])
            ticker = entry.get("ticker")
            if ticker:
                mapping.setdefault(cik_int, ticker)

        _sec_cik_to_ticker = mapping
        return mapping


def _ticker_for_cik(cik: str) -> Optional[str]:
    norm = cik.lstrip("0")

    # 1. Postgres: any filing already ingested for this CIK carries the ticker.
    try:
        for row in app.state.pg.list_filings():
            if str(row["cik"]).lstrip("0") == norm and row.get("ticker"):
                return row["ticker"]
    except Exception:  # noqa: BLE001
        logger.exception("ticker lookup via Postgres failed for cik=%s", cik)

    # 2. SEC company_tickers.json.
    try:
        return _load_sec_cik_to_ticker().get(int(cik))
    except Exception:  # noqa: BLE001
        logger.exception("ticker lookup via SEC map failed for cik=%s", cik)
        return None


# --------------------------------------------------------------------------
# Lifespan: construct every heavy dependency ONCE, store on app.state
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup: constructing embedder, stores, reranker, LLM client")

    try:
        embedder = SentenceTransformerEmbedder()
        # Warmup embedder — forces model weights to load now, not on first request
        embedder.embed_query("warmup")
        logger.info("startup: embedder warmup complete")
        pg = PostgresStore()
        pc = PineconeStore()
        bm25 = BM25Store()
        reranker = CrossEncoderReranker()
        reranker._ensure_loaded()
        # Force a real inference pass so weights are fully loaded and any JIT
        # compilation happens now, not on the first real request.

        _dummy = reranker.rerank(
            "warmup",
            [RerankCandidate("warmup", 0, "warmup text", None, "warmup text")],
            top_k=1,
        )
        logger.info("startup: reranker warmup complete")
        call_llm = build_groq_call_llm()
        entailment_checker = LLMJudgeEntailmentChecker(call_llm=call_llm)
    except (
        EmbedderError,
        PostgresStoreError,
        PineconeStoreError,
        BM25StoreError,
        GroqClientError,
    ) as exc:
        # Fail loudly at startup, not on the first request.
        logger.error("startup dependency construction failed: %s", exc)
        raise

    app.state.embedder = embedder
    app.state.pg = pg
    app.state.pc = pc
    app.state.bm25 = bm25
    app.state.reranker = reranker
    app.state.call_llm = call_llm
    app.state.entailment_checker = entailment_checker
    app.state.compiled_graph = build_graph(
        call_llm=call_llm,
        embedder=embedder,
        pg=pg,
        pc=pc,
        bm25=bm25,
        reranker=reranker,
        entailment_checker=entailment_checker,
    ).compile()

    _fail_orphaned_ingests(pg)

    logger.info("startup complete")
    yield

    logger.info("shutdown: closing Postgres connection")
    pg.close()
    flush_traces()


app = FastAPI(title="FinDocGPT API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.environ.get(
            "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if o.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Ingest helpers (shared by /ingest and /research auto-ingest)
# --------------------------------------------------------------------------
def _get_filing_row(filing_id: int) -> Optional[dict]:
    # Prefer an O(1) PostgresStore.get_filing(id) if it exists; fall back to a scan.
    getter = getattr(app.state.pg, "get_filing", None)
    if callable(getter):
        return getter(filing_id)
    return next(
        (r for r in app.state.pg.list_filings() if r["id"] == filing_id),
        None,
    )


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
    except Exception as exc:  # noqa: BLE001
        logger.exception("background ingest failed for filing_id=%s", filing_id)
        app.state.pg.update_filing_status(
            filing_id,
            status="failed",
            error=str(exc),
        )
    finally:
        _mark_inactive(filing_id)


def _enqueue_ingest(
    background_tasks: BackgroundTasks,
    *,
    cik: str,
    ticker: str,
    fiscal_year: int,
    filing,
) -> tuple[str, int, str]:
    """Queue an ingest unless one is already complete or genuinely running.

    Returns (status, filing_id, message).
    A row that is failed, or pending/ingesting but not owned by this process
    (orphan), is re-queued instead of blocking forever.
    NOTE: assumes PostgresStore.upsert_ingested_filing resets an existing row's
    status to "pending" on conflict. If it doesn't, fix it there.
    """
    existing = app.state.pg.get_filing_status(cik, filing.accession_number)
    if existing:
        fid = existing["id"]
        if existing["status"] == "complete":
            return "complete", fid, "already ingested, nothing to do"
        if existing["status"] in _IN_FLIGHT_STATUSES and _is_active(fid):
            return (
                existing["status"],
                fid,
                f"already in progress — poll GET /ingest/{fid}",
            )
        # failed / orphaned -> fall through and retry

    filing_id = app.state.pg.upsert_ingested_filing(
        cik=cik,
        accession_number=filing.accession_number,
        fiscal_year=fiscal_year,
        form=filing.form,
        ticker=ticker,
        status="pending",
    )
    _mark_active(filing_id)
    background_tasks.add_task(_run_ingest_background, filing, ticker, filing_id)
    return (
        "pending",
        filing_id,
        f"ingestion started — poll GET /ingest/{filing_id} for status",
    )


def _make_trigger_ingest(background_tasks: BackgroundTasks):
    """Auto-ingest callback handed to the supervisor. Works from CIK alone."""

    def _trigger_ingest(cik: str, fiscal_year: int) -> dict:
        if not INGEST_ENABLED:
            return {
                "status": "error",
                "detail": "live ingestion is disabled on this deployment",
            }
        try:
            filing = match_fiscal_year(cik, fiscal_year)
        except NoMatchingFilingError as exc:
            return {
                "status": "error",
                "detail": f"no filed 10-K for FY{fiscal_year}: {exc}",
            }
        except SECClientError as exc:
            return {"status": "error", "detail": f"SEC EDGAR fetch failed: {exc}"}

        ticker = _ticker_for_cik(cik)
        if not ticker:
            logger.error("auto-ingest ticker resolution failed: cik=%s", cik)
            return {
                "status": "error",
                "detail": (
                    f"Could not resolve ticker for CIK {cik} "
                    "(not in Postgres, not in SEC company_tickers.json)"
                ),
            }

        status, filing_id, _ = _enqueue_ingest(
            background_tasks,
            cik=cik,
            ticker=ticker,
            fiscal_year=fiscal_year,
            filing=filing,
        )
        return {"status": status, "filing_id": filing_id}

    return _trigger_ingest


class _ProgressGraph:
    """Looks like compiled graph to run_query. invoke() streams, reports nodes."""

    def __init__(self, graph, on_node):
        self._graph = graph
        self._on_node = on_node

    def invoke(self, state, *args, **kwargs):
        final = None
        for mode, data in self._graph.stream(
            state, *args, stream_mode=["updates", "values"], **kwargs
        ):
            if mode == "updates":
                for node in data:
                    self._on_node(node)
            else:  # "values" = full state snapshot
                final = data
        return final

    def __getattr__(self, name):  # everything else pass through
        return getattr(self._graph, name)


@observe(name="research", capture_input=False, capture_output=False)
def _traced_run(query, company_query, trigger, source, on_progress=None):
    set_input({"query": query, "company_query": company_query, "source": source})
    graph = app.state.compiled_graph
    if on_progress is not None:
        graph = _ProgressGraph(graph, on_progress)
    with propagate(
        trace_name="research",
        tags=[source],
        metadata={"company_query": company_query or ""},
    ):
        state = run_query(
            query=query,
            compiled_graph=graph,
            company_query=company_query,
            trigger_ingest=trigger,
        )
    record_result(state, source=source)
    state["_trace_id"] = current_trace_id()
    return state

# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.post("/research")
def research(
    body: ResearchRequest,
    background_tasks: BackgroundTasks,
    x_debug_token: Optional[str] = Header(default=None),
) -> Any:
    if body.company_query and _looks_like_multi_company(body.company_query):
        raise HTTPException(
            status_code=422,
            detail=_MULTI_COMPANY_ERROR.format(company_query=body.company_query),
        )

    clean_query, removed = sanitize_query(body.query)
    if removed:
        logger.warning("query injection stripped: %r", removed)

    try:
        state = _traced_run(
            clean_query,
            body.company_query,
            _make_trigger_ingest(background_tasks),
            "sync",
        )
    except GroqClientError as exc:
        # Real LLM outage -> 502, not a fake partial_result.
        logger.error("run_query failed: LLM call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 -- last-resort guard
        logger.exception("run_query raised an unexpected exception")
        raise HTTPException(status_code=500, detail=f"internal error: {exc}") from exc

    response = ResearchResponse(
        answer=state.get("answer"),
        citations=state.get("citations") or [],
        verification=state.get("verification_report") or [],
        partial_result=bool(state.get("partial_result")),
        partial_result_reason=state.get("partial_result_reason"),
    )

    if body.debug and _debug_allowed(x_debug_token):
        return {
            **response.model_dump(),
            "_debug": {
                "raw_llm_output": state.get("_debug_raw_llm_output"),
                "synthesis_prompt": state.get("_debug_synthesis_prompt"),
                "agent_trace": state.get("agent_trace"),
                "numeric_verifications": state.get("numeric_verifications"),
                "ingest_triggers": state.get("ingest_triggers"),
                "drift_findings": state.get("drift_findings"),
                "drift_coverage": state.get("drift_coverage"),
                "drift_report": state.get("report"),
                "trace_id": state.get("_trace_id"),
            },
        }

    return response


@app.post("/research/stream")
def research_stream(
    body: ResearchRequest,
    background_tasks: BackgroundTasks,
    x_debug_token: Optional[str] = Header(default=None),
):
    debug_ok = body.debug and _debug_allowed(x_debug_token)
    clean_query, removed = sanitize_query(body.query)
    if removed:
        logger.warning("query injection stripped: %r", removed)
    if body.company_query and _looks_like_multi_company(body.company_query):
        raise HTTPException(
            status_code=422,
            detail=_MULTI_COMPANY_ERROR.format(company_query=body.company_query),
        )

    q: queue.Queue = queue.Queue()
    trigger = _make_trigger_ingest(background_tasks)

    def worker() -> None:
        try:
            state = _traced_run(
                clean_query,
                body.company_query,
                trigger,
                "stream",
                on_progress=lambda n: q.put(("progress", n)),
            )
            result = ResearchResponse(
                answer=state.get("answer"),
                citations=state.get("citations") or [],
                verification=state.get("verification_report") or [],
                partial_result=bool(state.get("partial_result")),
                partial_result_reason=state.get("partial_result_reason"),
            )
            payload = result.model_dump()
            if debug_ok:
                payload["_debug"] = {
                    "raw_llm_output": state.get("_debug_raw_llm_output"),
                    "synthesis_prompt": state.get("_debug_synthesis_prompt"),
                    "agent_trace": state.get("agent_trace"),
                    "numeric_verifications": state.get("numeric_verifications"),
                    "ingest_triggers": state.get("ingest_triggers"),
                    "drift_findings": state.get("drift_findings"),
                    "drift_coverage": state.get("drift_coverage"),
                    "drift_report": state.get("report"),
                    "trace_id": state.get("_trace_id"),           
                }
            q.put(("done", payload))
        except GroqClientError as exc:
            logger.error("stream: LLM call failed: %s", exc)
            q.put(("error", f"LLM call failed: {exc}"))
        except Exception as exc:  # noqa: BLE001
            logger.exception("stream: run_query failed")
            q.put(("error", f"internal error: {exc}"))
        finally:
            q.put((None, None))

    def events():
        threading.Thread(target=worker, daemon=True).start()
        while True:
            kind, payload = q.get()
            if kind is None:
                break
            if kind == "progress":
                msg = {"type": "progress", "node": payload}
            elif kind == "done":
                msg = {"type": "done", "result": payload}
            else:
                msg = {"type": "error", "detail": payload}
            yield f"data: {json.dumps(msg, default=str)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ingest", status_code=202, response_model=IngestAcceptedResponse)
def ingest(
    body: IngestRequest, background_tasks: BackgroundTasks
) -> IngestAcceptedResponse:
    if not INGEST_ENABLED:
        raise HTTPException(
            status_code=403, detail="Live ingestion is disabled on this deployment."
        )
    try:
        entity = resolve_cik(body.company_query)
    except ResolutionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not entity.ticker:
        raise HTTPException(
            status_code=422,
            detail=f"CIK resolver returned no ticker for {body.company_query!r}",
        )

    try:
        filing = match_fiscal_year(entity.cik, body.fiscal_year)
    except NoMatchingFilingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SECClientError as exc:
        raise HTTPException(
            status_code=502, detail=f"SEC EDGAR fetch failed: {exc}"
        ) from exc

    status, filing_id, message = _enqueue_ingest(
        background_tasks,
        cik=entity.cik,
        ticker=entity.ticker,
        fiscal_year=body.fiscal_year,
        filing=filing,
    )

    return IngestAcceptedResponse(
        filing_id=filing_id,
        cik=entity.cik,
        ticker=entity.ticker,
        fiscal_year=body.fiscal_year,
        status=status,
        message=message,
    )


@app.get("/ingest/{filing_id}", response_model=IngestStatusResponse)
def ingest_status(
    filing_id: int,
    wait: int = Query(
        0, ge=0, le=120, description="seconds to wait for a final status"
    ),
) -> IngestStatusResponse:
    deadline = time.monotonic() + wait
    while True:
        row = _get_filing_row(filing_id)
        if row is None:
            raise HTTPException(
                status_code=404, detail=f"no filing with id={filing_id}"
            )
        if row["status"] not in _IN_FLIGHT_STATUSES or time.monotonic() >= deadline:
            break
        time.sleep(1)

    return IngestStatusResponse(
        filing_id=row["id"],
        cik=row["cik"],
        ticker=row.get("ticker"),
        fiscal_year=row["fiscal_year"],
        status=row["status"],
        chunk_count=row.get("chunk_count"),
        error=row.get("error"),
    )


@app.get("/")
def root() -> dict:
    return {
        "status": "ok",
        "service": "SignalLedger API",
    }


@app.get("/health")
def health() -> dict:
    try:
        app.state.pg.list_filings()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"postgres down: {exc}")
    return {"status": "ok"}


class CompanyCoverage(BaseModel):
    ticker: Optional[str] = None
    years: list[int]


class CoverageResponse(BaseModel):
    total_companies: int
    total_filings: int
    total_years: int
    companies: list[CompanyCoverage]


@app.get("/coverage", response_model=CoverageResponse)
def coverage(
    include_incomplete: bool = Query(
        False, description="also count pending/ingesting/partial/failed rows"
    ),
) -> CoverageResponse:
    try:
        rows = app.state.pg.list_filings()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"postgres down: {exc}") from exc

    if not include_incomplete:
        rows = [r for r in rows if r["status"] == "complete"]

    by_cik: dict[str, list[dict]] = {}
    for r in rows:
        by_cik.setdefault(str(r["cik"]), []).append(r)

    companies = [
        CompanyCoverage(
            ticker=next((f["ticker"] for f in filings if f.get("ticker")), None),
            years=sorted({int(f["fiscal_year"]) for f in filings}),
        )
        for filings in by_cik.values()
    ]
    companies.sort(key=lambda c: (c.ticker is None, c.ticker or ""))

    return CoverageResponse(
        total_companies=len(companies),
        total_filings=len(rows),
        total_years=len({int(r["fiscal_year"]) for r in rows}),
        companies=companies,
    )


class ChunkOut(BaseModel):
    chunk_id: str
    chunk_type: str
    content: str
    item_key: Optional[str] = None
    section_title: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    parent_content: Optional[str] = None
    ticker: Optional[str] = None
    fiscal_year: Optional[int] = None
    form: Optional[str] = None


@app.get("/chunks", response_model=list[ChunkOut])
def get_chunks(
    ids: str = Query(..., description="comma-separated chunk_ids"),
    parent: bool = Query(False, description="also return parent chunk text"),
) -> list[ChunkOut]:
    chunk_ids = [i.strip() for i in ids.split(",") if i.strip()][:20]
    if not chunk_ids:
        raise HTTPException(status_code=422, detail="no chunk ids given")

    try:
        found = app.state.pg.get_chunks_by_ids(chunk_ids)
        parents = {}
        if parent:
            pids = [c.parent_chunk_id for c in found.values() if c.parent_chunk_id]
            parents = app.state.pg.get_chunks_by_ids(pids)
        filings = {r["id"]: r for r in app.state.pg.list_filings()}
    except Exception:  # noqa: BLE001
        logger.exception("chunk lookup failed")
        raise HTTPException(status_code=503, detail="database unavailable")

    out: list[ChunkOut] = []
    for cid in chunk_ids:
        c = found.get(cid)
        if c is None:
            continue
        f = filings.get(c.filing_id, {})
        p = parents.get(c.parent_chunk_id) if c.parent_chunk_id else None
        out.append(
            ChunkOut(
                chunk_id=c.chunk_id,
                chunk_type=c.chunk_type,
                content=c.content,
                item_key=c.item_key,
                section_title=c.section_title,
                parent_chunk_id=c.parent_chunk_id,
                parent_content=p.content if p else None,
                ticker=f.get("ticker"),
                fiscal_year=f.get("fiscal_year"),
                form=f.get("form"),
            )
        )
    return out


