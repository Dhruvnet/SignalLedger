"""
src/findocgpt/api/main.py

HTTP surface over the already-built-and-wired LangGraph pipeline
(agents/supervisor.py::run_query). PROGRESS.md §4.1 -- the single
remaining blocker; everything upstream (retrieval, agents, security,
synthesis, answer_verifier) is confirmed built and wired (Batch 12).

POST /research
  body:     {"query": str, "company_query": str | null}
  response: {
    "answer": str | null,
    "citations": [chunk_id, ...],
    "verification": [{"claim_id", "cited_chunk_id", "label", "passed"}, ...],
    "partial_result": bool,
    "partial_result_reason": str | null
  }

Dependency lifecycle (PROGRESS.md §4.1 explicit requirement): embedder, pg,
pc, bm25, reranker, call_llm are constructed ONCE at process startup via
FastAPI's lifespan handler and reused across every request. Building them
per-request would reload the SentenceTransformer embedder and cross-encoder
reranker on every single call -- fine for eval scripts, not for an API.

Multi-company queries (PROGRESS.md §4.3): policy (b) was the recommended,
not-yet-implemented choice -- reject with a clear error, ask the user to
split the query, rather than (a) decomposing at the query level. This file
implements (b). Detection is a narrow heuristic on company_query only
(never on the free-text query, which would false-positive on ordinary
"and"/"," in prose): it looks for separators that are extremely unlikely to
appear inside a single company's own name when written as a short
identifier -- " vs ", " versus ", " & " (spaced, so "AT&T" doesn't trip it),
" and " between what look like two distinct tickers/names, or a comma. This
is deliberately conservative; a query that isn't caught still fails safely
downstream via cik_resolver.resolve()'s existing "did not resolve to any
known ticker or company" error, just with a less specific message.
CONFIRM if product wants this heuristic tightened/loosened after real
traffic.
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from findocgpt.agents.groq_client import GroqClientError, build_groq_call_llm
from findocgpt.agents.supervisor import run_query
from findocgpt.ingestion.embedder import EmbedderError, SentenceTransformerEmbedder
from findocgpt.retrieval.rerank import CrossEncoderReranker
from findocgpt.storage.bm25_store import BM25Store, BM25StoreError
from findocgpt.storage.pinecone_store import PineconeStore, PineconeStoreError
from findocgpt.storage.postgres_store import PostgresStore, PostgresStoreError
from findocgpt.verification.citation_checker import LLMJudgeEntailmentChecker

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# --------------------------------------------------------------------------
# Multi-company rejection heuristic -- §4.3 policy (b)
# --------------------------------------------------------------------------
_MULTI_COMPANY_PATTERNS = [
    re.compile(r"\bvs\.?\b", re.IGNORECASE),
    re.compile(r"\bversus\b", re.IGNORECASE),
    re.compile(r"\s&\s"),  # spaced ampersand only -- "AT&T" has no spaces around &
    re.compile(r","),
    re.compile(r"\band\b", re.IGNORECASE),
]

_MULTI_COMPANY_ERROR = (
    "This looks like a request about more than one company ({company_query!r}). "
    "The API currently resolves one company per request (state.resolved_cik is "
    "singular; see PROGRESS.md §4.3). Please split this into separate requests, "
    "one per company, e.g. two calls with company_query='Apple' and "
    "company_query='Microsoft'."
)


def _looks_like_multi_company(company_query: str) -> bool:
    return any(p.search(company_query) for p in _MULTI_COMPANY_PATTERNS)


# --------------------------------------------------------------------------
# Request / response schemas -- exact shape from PROGRESS.md §4.1
# --------------------------------------------------------------------------
class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    company_query: Optional[str] = None
    debug: bool = False


class VerificationItem(BaseModel):
    claim_id: str
    cited_chunk_id: Optional[str] = None
    label: Optional[str] = None
    passed: Optional[bool] = None


class ResearchResponse(BaseModel):
    answer: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    verification: list[VerificationItem] = Field(default_factory=list)
    partial_result: bool = False
    partial_result_reason: Optional[str] = None


# --------------------------------------------------------------------------
# Lifespan: construct every heavy dependency ONCE, store on app.state
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup: constructing embedder, stores, reranker, LLM client")

    try:
        embedder = SentenceTransformerEmbedder()
        pg = PostgresStore()
        pc = PineconeStore()
        bm25 = BM25Store()
        reranker = CrossEncoderReranker()
        call_llm = build_groq_call_llm()
        entailment_checker = LLMJudgeEntailmentChecker(call_llm=call_llm)
    except (
        EmbedderError,
        PostgresStoreError,
        PineconeStoreError,
        BM25StoreError,
        GroqClientError,
    ) as exc:
        # Fail loudly at startup, not on the first request -- a missing
        # POSTGRES_DSN / PINECONE_API_KEY / GROQ_API_KEY should crash the
        # process immediately, same spirit as groq_client.py's "auth
        # failures fail fast, never hidden as routine backpressure".
        logger.error("startup dependency construction failed: %s", exc)
        raise

    app.state.embedder = embedder
    app.state.pg = pg
    app.state.pc = pc
    app.state.bm25 = bm25
    app.state.reranker = reranker
    app.state.call_llm = call_llm
    app.state.entailment_checker = entailment_checker

    logger.info("startup complete")
    yield

    logger.info("shutdown: closing Postgres connection")
    pg.close()


app = FastAPI(title="FinDocGPT API", lifespan=lifespan)


# --------------------------------------------------------------------------
# Route
# --------------------------------------------------------------------------
@app.post("/research")
def research(body: ResearchRequest) -> Any:
    if body.company_query and _looks_like_multi_company(body.company_query):
        raise HTTPException(
            status_code=422,
            detail=_MULTI_COMPANY_ERROR.format(company_query=body.company_query),
        )

    try:
        state = run_query(
            query=body.query,
            call_llm=app.state.call_llm,
            embedder=app.state.embedder,
            pg=app.state.pg,
            pc=app.state.pc,
            bm25=app.state.bm25,
            reranker=app.state.reranker,
            company_query=body.company_query,
            entailment_checker=app.state.entailment_checker,
        )
    except GroqClientError as exc:
        # real LLM outage (auth, connection, exhausted retry cap across
        # every fallback model) -- surfaces as 502, not swallowed into a
        # fake partial_result, since the graph itself never ran to completion.
        logger.error("run_query failed: LLM call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 -- last-resort guard so a bug
        # deep in the graph surfaces as a 500 with a message, not a bare
        # connection reset to the caller.
        logger.exception("run_query raised an unexpected exception")
        raise HTTPException(status_code=500, detail=f"internal error: {exc}") from exc

    response = ResearchResponse(
        answer=state.get("answer"),
        citations=state.get("citations") or [],
        verification=state.get("verification_report") or [],
        partial_result=bool(state.get("partial_result")),
        partial_result_reason=state.get("partial_result_reason"),
    )

    if body.debug:
        return {
            **response.model_dump(),
            "_debug": {
                "raw_llm_output": state.get("_debug_raw_llm_output"),
                "synthesis_prompt": state.get("_debug_synthesis_prompt"),
                "agent_trace": state.get("agent_trace"),
            },
        }

    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
