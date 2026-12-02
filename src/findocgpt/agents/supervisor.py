# """Supervisor -- routes only, no data tools bound. DESIGN.md section 8.2.
# Pipeline order: entity_resolution -> query_decomposer -> year_resolution
# -> retrieval -> drift_agent (conditional) -> END.
# """

# from __future__ import annotations

# import logging
# import time
# from typing import Callable

# from langgraph.graph import END, StateGraph

# from findocgpt.agents.drift_agent import DriftAgent
# from findocgpt.agents.entity_resolution import make_entity_resolution_node
# from findocgpt.agents.query_decomposer import make_query_decomposer_node
# from findocgpt.agents.state import FinDocState, new_state
# from findocgpt.agents.synthesis import synthesis_node
# from findocgpt.agents.answer_verifier import answer_verifier_node
# from findocgpt.agents.tool_bindings import get_tools_for_agent
# from findocgpt.agents.year_resolution import make_year_resolution_node
# from findocgpt.retrieval.retriever import (
#     RetrievalConfig,
#     load_retrieval_config,
#     retrieve,
# )
# from findocgpt.agents.state import FinDocState, new_state, log_trace
# from findocgpt.agents.numeric_verification import numeric_verification_node
# from findocgpt.agents.evidence_guard import evidence_guard_node
# from findocgpt.verification.citation_checker import EntailmentChecker
# from concurrent.futures import ThreadPoolExecutor
# import dataclasses
# from findocgpt.tracing.trace_logger import dump_trace
# from findocgpt.verification.answer_relevance import check_answer_relevance

# logger = logging.getLogger(__name__)


# def _timed(name: str, fn):
#     def wrapped(state):
#         t0 = time.monotonic()
#         result = fn(state)
#         elapsed = time.monotonic() - t0
#         logger.warning(f"[TIMING] {name}: {elapsed:.2f}s")
#         return result

#     return wrapped


# def _route_after_resolution(state: FinDocState) -> str:
#     if state.get("resolved_cik") is None:
#         return "resolution_failed"
#     return "year_resolution"


# def _route_after_year_resolution(state: FinDocState) -> str:
#     if state.get("partial_result"):
#         return "end"
#     return "retrieval"


# def _resolution_failed_node(state: FinDocState) -> FinDocState:
#     state["partial_result"] = True
#     state["partial_result_reason"] = (
#         state.get("resolution_error") or "entity resolution failed"
#     )
#     return state


# def _focus_text(parent, child):
#     if not child or not parent:
#         return None
#     i = parent.find(child[:80])
#     if i < 0:
#         return child
#     return parent[max(0, i - 150) : i + len(child)]


# def _hit_to_chunk_dict(hit, fiscal_year: int) -> dict:
#     return {
#         "chunk_id": hit.chunk_id,
#         "filing_id": hit.filing_id,
#         "text": hit.parent_text,
#         "focus_text": _focus_text(hit.parent_text, getattr(hit, "child_text", None)),
#         "parent_chunk_id": hit.parent_chunk_id,
#         "score": hit.rerank_score,
#         "fiscal_year": fiscal_year,
#     }


# def make_retrieval_node(
#     embedder, pg, pc, bm25, reranker, config: RetrievalConfig | None = None
# ):
#     config = config or load_retrieval_config()

#     def retrieval_node(state: FinDocState) -> FinDocState:
#         cik = state.get("resolved_cik")
#         years = state.get("resolved_years") or []

#         if not years:
#             state["partial_result"] = True
#             state["partial_result_reason"] = (
#                 "retrieval node: no resolved_years to filter on"
#             )
#             return state

#         sub_queries = state.get("sub_queries") or [state["query"]]
#         sq_years = state.get("sub_query_years") or []

#         def _years_for(sq_idx: int) -> list[int]:
#             # a sub-query that names its own year(s) searches only those
#             # filings; calendar-kind queries keep the +1 widening
#             stated = sq_years[sq_idx] if sq_idx < len(sq_years) else []
#             if not stated:
#                 return years
#             allowed = set(stated)
#             if state.get("year_kind") == "calendar":
#                 allowed |= {y + 1 for y in stated}
#             return [y for y in years if y in allowed] or years

#         if state.get("query_type") == "drift":
#             tasks = [(year, state["query"], 0) for year in years]
#         else:
#             tasks = [
#                 (year, sub_q, sq_idx)
#                 for sq_idx, sub_q in enumerate(sub_queries)
#                 for year in _years_for(sq_idx)
#             ]

#         def _run(task):
#             year, sub_q, sq_idx = task
#             query_type = state.get("query_type")
#             section_hint = state.get("section_hint")
#             hint = state.get("search_hint")
#             use_hint = query_type == "general" or (
#                 query_type == "numeric" and not state.get("concept")
#             )
#             is_general = use_hint
#             # logger.warning("[DBG] q_type=%s concept=%s hint=%s is_general=%s", query_type, state.get("concept"), section_hint, is_general)
#             retr_q = (
#                 f"{sub_q}. {hint}"
#                 if (config.use_search_hint and hint and use_hint)
#                 else sub_q
#             )
#             if query_type == "drift":
#                 filters = {
#                     "cik": cik,
#                     "fiscal_year": year,
#                     "item_key": {"$in": ["1A", "1C"]},
#                 }
#             elif section_hint and is_general:
#                 # Use section_hint as a Pinecone metadata filter for dense search
#                 # to focus on the right section, while BM25 sparse search remains
#                 # unfiltered (it already scopes by filing_id).
#                 filters = {
#                     "cik": cik,
#                     "fiscal_year": year,
#                     "item_key": {"$in": [section_hint]},
#                 }
#             else:
#                 # For numeric queries, don't filter by section — financial
#                 # figures appear across Item 7, 8, and notes with inconsistent
#                 # item_key labeling across filings. Let retrieval search all
#                 # sections and rely on the reranker to surface the right chunk.
#                 filters = {"cik": cik, "fiscal_year": year}

#             effective_top_k = config.final_top_k_by_query_type.get(
#                 query_type, config.final_top_k
#             )
#             # When searching all years, reduce per-year chunk count so total
#             # evidence stays within synthesis budget (MAX_SYNTHESIS_CHUNKS=8).
#             # 3 years × 3 chunks = 9, still fits; 3 years × 5 = 15, gets cut.
#             if state.get("search_all_years") and years:
#                 effective_top_k = max(2, 8 // len(years))
#             task_config = dataclasses.replace(config, final_top_k=effective_top_k)

#             hits = retrieve(
#                 query=retr_q,
#                 rerank_query=sub_q,
#                 embedder=embedder,
#                 pg=pg,
#                 pc=pc,
#                 bm25=bm25,
#                 reranker=reranker,
#                 config=task_config,
#                 filters=filters,
#                 concept=state.get("concept"),
#                 query_type=state.get("query_type"),
#                 section_hint=state.get("section_hint"),
#             )
            
#             hint_ids = (
#                 {h.chunk_id for h in hits} if (section_hint and is_general) else set()
#             )
#             # general queries: the section hint is a guess, so also search the
#             # whole filing and merge. If the year-scoped search still finds
#             # nothing, retry across every ingested year for this cik (a bare
#             # year in the query is often the event year, not the filing year).
#             if is_general:
#                 # section_hint is a guess, not a fact: also search the whole
#                 # filing for this year and let the reranker pick the best chunks.
#                 if section_hint:
#                     broad = retrieve(
#                         query=retr_q,
#                         rerank_query=sub_q,
#                         embedder=embedder,
#                         pg=pg,
#                         pc=pc,
#                         bm25=bm25,
#                         reranker=reranker,
#                         config=task_config,
#                         filters={"cik": cik, "fiscal_year": year},
#                         concept=state.get("concept"),
#                         query_type=state.get("query_type"),
#                         section_hint=None,
#                     )
#                     merged = {h.chunk_id: h for h in hits}
#                     for h in broad:
#                         old = merged.get(h.chunk_id)
#                         if old is None or h.rerank_score > old.rerank_score:
#                             merged[h.chunk_id] = h
#                     hits = sorted(
#                         merged.values(), key=lambda h: h.rerank_score, reverse=True
#                     )[:effective_top_k]

#                 if not hits:
#                     hits = retrieve(
#                         query=retr_q,
#                         rerank_query=sub_q,
#                         embedder=embedder,
#                         pg=pg,
#                         pc=pc,
#                         bm25=bm25,
#                         reranker=reranker,
#                         config=task_config,
#                         filters={"cik": cik},
#                         concept=state.get("concept"),
#                         query_type=state.get("query_type"),
#                         section_hint=state.get("section_hint"),
#                     )
#                     if hits:
#                         log_trace(
#                             state,
#                             "retrieval",
#                             "retrieval",
#                             sub_q,
#                             f"FY{year} filter starved this query -- broadened to all ingested years for cik={cik}",
#                         )
#             logger.warning(
#                 "[RETR-DEBUG] FY%s sub_q=%r -> %s",
#                 year,
#                 sub_q[:60],
#                 [(h.chunk_id, round(h.rerank_score, 3)) for h in hits],
#             )
#             return year, sq_idx, hits, hint_ids

#         all_chunks = []
#         with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as pool:
#             for year, sq_idx, hits, hint_ids in pool.map(_run, tasks):
#                 for h in hits:
#                     chunk = _hit_to_chunk_dict(h, year)
#                     chunk["sub_q_idx"] = sq_idx
#                     chunk["in_hint"] = h.chunk_id in hint_ids
#                     all_chunks.append(chunk)

#         if not all_chunks:
#             state["partial_result"] = True
#             state["partial_result_reason"] = (
#                 f"retrieval returned zero chunks for cik={cik} years={years}"
#             )

#         seen = set()
#         deduped_chunks = []
#         for c in all_chunks:
#             if c["chunk_id"] not in seen:
#                 seen.add(c["chunk_id"])
#                 deduped_chunks.append(c)

#         if state.get("query_type") != "drift" and deduped_chunks:
#             by_year: dict = {}
#             for c in deduped_chunks:
#                 by_year.setdefault((c["fiscal_year"], c.get("sub_q_idx", 0)), []).append(c)
#             for lst in by_year.values():
#                 lst.sort(key=lambda c: c["score"], reverse=True)
#                 for i, c in enumerate(lst):
#                     c["rank_in_year"] = i
#             # interleave: each year's best first, raw score only breaks ties
#             deduped_chunks.sort(key=lambda c: (c["rank_in_year"], -c["score"]))

#         # logger.warning(
#         #     "[RETR-DEBUG] merged order=%s", [c["chunk_id"] for c in deduped_chunks]
#         # )
#         logger.debug(
#             "retrieval query_type=%s final_chunks=%d chunk_ids=%s",
#             state.get("query_type"),
#             len(deduped_chunks),
#             [c["chunk_id"] for c in deduped_chunks],
#         )

#         # stamp each chunk with its filing's REAL fiscal year. The requested
#         # year is wrong for broadened general queries (other years pulled in).
#         if deduped_chunks:
#             fy_by_filing = pg.get_fiscal_years_for_filing_ids(
#                 {c["filing_id"] for c in deduped_chunks}
#             )
#             for c in deduped_chunks:
#                 c["fiscal_year"] = fy_by_filing.get(c["filing_id"], c["fiscal_year"])

#         # backstop: every chunk that reaches synthesis must actually belong
#         # to the resolved company. This should be unreachable if
#         # retriever.py's filters are correct -- if it ever fires, that's a
#         # real bug regression, not routine noise, so it's flagged loudly
#         # and the request degrades to partial_result rather than silently
#         # answering from the wrong company's filing.
#         if cik is not None:
#             filing_to_cik = pg.get_cik_for_filing_ids(
#                 {c["filing_id"] for c in deduped_chunks}
#             )
#             wrong_company = [
#                 c for c in deduped_chunks if filing_to_cik.get(c["filing_id"]) != cik
#             ]
#             if wrong_company:
#                 logger.error(
#                     "[SCOPING BUG] %d chunk(s) in evidence_pack do not match "
#                     "resolved_cik=%s: %s",
#                     len(wrong_company),
#                     cik,
#                     [c["chunk_id"] for c in wrong_company],
#                 )
#                 deduped_chunks = [c for c in deduped_chunks if c not in wrong_company]

#         state["evidence_pack"] = {"chunks": deduped_chunks}
#         return state

#     return retrieval_node

# def make_other_year_retriever(embedder, pg, pc, bm25, reranker, config=None):
#     config = config or load_retrieval_config()

#     def _fn(cik, year, query, k=5):
#         hits = retrieve(
#             query=query,
#             rerank_query=query,
#             embedder=embedder,
#             pg=pg,
#             pc=pc,
#             bm25=bm25,
#             reranker=reranker,
#             config=dataclasses.replace(config, final_top_k=k),
#             filters={
#                 "cik": cik,
#                 "fiscal_year": year,
#                 "item_key": {"$in": ["1A", "1C"]},
#             },
#             query_type="drift",
#         )
#         return [h.parent_text for h in hits]

#     return _fn


# def build_graph(
#     call_llm: Callable[[str, str], str],
#     embedder,
#     pg,
#     pc,
#     bm25,
#     reranker,
#     retrieval_config: RetrievalConfig | None = None,
#     entailment_checker: EntailmentChecker | None = None,
#     # trigger_ingest=None,
# ) -> StateGraph:
#     assert (
#         get_tools_for_agent("supervisor") == []
#     ), "supervisor must have zero bound tools (section 8.2)"

#     drift_agent = DriftAgent(
#         call_llm=call_llm,
#         entailment_checker=entailment_checker,
#         retrieve_other_year=make_other_year_retriever(
#             embedder, pg, pc, bm25, reranker, retrieval_config
#         ),
#     )
#     retrieval_node = make_retrieval_node(
#         embedder, pg, pc, bm25, reranker, retrieval_config
#     )

#     graph = StateGraph(FinDocState)
#     graph.add_node(
#         "entity_resolution",
#         _timed("entity_resolution", make_entity_resolution_node(call_llm)),
#     )
#     graph.add_node(
#         "query_decomposer",
#         _timed("query_decomposer", make_query_decomposer_node(call_llm)),
#     )
#     graph.add_node("resolution_failed", _resolution_failed_node)
#     # graph.add_node(
#     #     "year_resolution",
#     #     _timed("year_resolution", make_year_resolution_node(pg, trigger_ingest)),
#     # )
#     graph.add_node(
#         "year_resolution",
#         _timed("year_resolution", make_year_resolution_node(pg)),
#     )
#     graph.add_node("retrieval", _timed("retrieval", retrieval_node))
#     graph.add_node("drift_agent", _timed("drift_agent", drift_agent.run))
#     graph.add_node("synthesis", _timed("synthesis", synthesis_node(call_llm)))
#     graph.add_node(
#         "answer_verifier",
#         _timed("answer_verifier", answer_verifier_node(call_llm, entailment_checker)),
#     )

#     graph.set_entry_point("entity_resolution")
#     graph.add_edge("entity_resolution", "query_decomposer")
#     graph.add_conditional_edges(
#         "query_decomposer",
#         _route_after_resolution,
#         {
#             "resolution_failed": "resolution_failed",
#             "year_resolution": "year_resolution",
#         },
#     )
#     graph.add_edge("resolution_failed", END)
#     graph.add_conditional_edges(
#         "year_resolution",
#         _route_after_year_resolution,
#         {"end": END, "retrieval": "retrieval"},
#     )
#     graph.add_node(
#         "numeric_verification",
#         _timed("numeric_verification", numeric_verification_node),
#     )

#     graph.add_node("evidence_guard", _timed("evidence_guard", evidence_guard_node))
#     graph.add_edge("retrieval", "evidence_guard")
#     graph.add_edge("evidence_guard", "numeric_verification")

#     def _route_after_numeric_verification(state: FinDocState) -> str:
#         return "drift_agent" if state.get("query_type") == "drift" else "synthesis"

#     graph.add_conditional_edges(
#         "numeric_verification",
#         _route_after_numeric_verification,
#         {"drift_agent": "drift_agent", "synthesis": "synthesis"},
#     )
#     graph.add_edge("drift_agent", "synthesis")
#     graph.add_edge("synthesis", "answer_verifier")
#     graph.add_edge("answer_verifier", END)
#     return graph


# # def run_query(
# #     query: str,
# #     call_llm: Callable[[str, str], str],
# #     embedder,
# #     pg,
# #     pc,
# #     bm25,
# #     reranker,
# #     company_query: str | None = None,
# #     entailment_checker: EntailmentChecker | None = None,
# #     trigger_ingest=None,
# # ):
# #     state = new_state(query)
# #     if company_query:
# #         state["company_query"] = company_query
# #     compiled = build_graph(
# #         call_llm,
# #         embedder,
# #         pg,
# #         pc,
# #         bm25,
# #         reranker,
# #         entailment_checker=entailment_checker,
# #         trigger_ingest=trigger_ingest,
# #     ).compile()
# #     result = compiled.invoke(state)
# #     try:
# #         trace_path = dump_trace(result)
# #         logger.warning("[TRACE] %s", trace_path)
# #     except Exception:
# #         logger.exception("trace dump failed (non-fatal)")
# #     return result
# def run_query(query, compiled_graph, company_query=None, trigger_ingest=None):
#     state = new_state(query)
#     if company_query:
#         state["company_query"] = company_query
#     if trigger_ingest:
#         state["trigger_ingest_fn"] = trigger_ingest
#     result = compiled_graph.invoke(state)
#     try:
#         trace_path = dump_trace(result)
#         logger.warning("[TRACE] %s", trace_path)
#     except Exception:
#         logger.exception("trace dump failed (non-fatal)")
#     return result


"""Supervisor -- routes only, no data tools bound. DESIGN.md section 8.2.
Pipeline order: entity_resolution -> query_decomposer -> year_resolution
-> retrieval -> drift_agent (conditional) -> END.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from langgraph.graph import END, StateGraph

from findocgpt.agents.drift_agent import DriftAgent
from findocgpt.agents.entity_resolution import make_entity_resolution_node
from findocgpt.agents.query_decomposer import make_query_decomposer_node
from findocgpt.agents.state import FinDocState, new_state
from findocgpt.agents.synthesis import synthesis_node
from findocgpt.agents.answer_verifier import answer_verifier_node
from findocgpt.agents.tool_bindings import get_tools_for_agent
from findocgpt.agents.year_resolution import make_year_resolution_node
from findocgpt.retrieval.retriever import (
    RetrievalConfig,
    load_retrieval_config,
    retrieve,
)
from findocgpt.agents.state import FinDocState, new_state, log_trace
from findocgpt.agents.numeric_verification import numeric_verification_node
from findocgpt.agents.evidence_guard import evidence_guard_node
from findocgpt.verification.citation_checker import EntailmentChecker
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from findocgpt.tracing.trace_logger import dump_trace
from findocgpt.verification.answer_relevance import check_answer_relevance
from findocgpt.agents.drift_agent import DriftAgent, load_drift_config


logger = logging.getLogger(__name__)


def _timed(name: str, fn):
    def wrapped(state):
        t0 = time.monotonic()
        result = fn(state)
        elapsed = time.monotonic() - t0
        logger.warning(f"[TIMING] {name}: {elapsed:.2f}s")
        return result

    return wrapped


def _route_after_resolution(state: FinDocState) -> str:
    if state.get("resolved_cik") is None:
        return "resolution_failed"
    return "year_resolution"


def _route_after_year_resolution(state: FinDocState) -> str:
    if state.get("partial_result"):
        return "end"
    return "retrieval"


def _resolution_failed_node(state: FinDocState) -> FinDocState:
    state["partial_result"] = True
    state["partial_result_reason"] = (
        state.get("resolution_error") or "entity resolution failed"
    )
    return state


def _focus_text(parent, child):
    if not child or not parent:
        return None
    i = parent.find(child[:80])
    if i < 0:
        return child
    return parent[max(0, i - 150) : i + len(child)]


def _hit_to_chunk_dict(hit, fiscal_year: int) -> dict:
    return {
        "chunk_id": hit.chunk_id,
        "filing_id": hit.filing_id,
        "text": hit.parent_text,
        "focus_text": _focus_text(hit.parent_text, getattr(hit, "child_text", None)),
        "parent_chunk_id": hit.parent_chunk_id,
        "score": hit.rerank_score,
        "fiscal_year": fiscal_year,
    }


def _record_to_chunk_dict(record, fiscal_year: int) -> dict:
    """Adapt a source-of-truth Postgres record to the shared evidence shape."""
    return {
        "chunk_id": record.chunk_id,
        "filing_id": record.filing_id,
        "text": record.content,
        "parent_chunk_id": record.parent_chunk_id,
        "item_key": record.item_key,
        "section": record.item_key,
        "section_title": record.section_title,
        "fiscal_year": fiscal_year,
        "score": 1.0,
    }


def make_retrieval_node(
    embedder, pg, pc, bm25, reranker, config: RetrievalConfig | None = None,
    drift_sections: tuple[str, ...] = ("1A", "1C"),
):
    config = config or load_retrieval_config()

    def retrieval_node(state: FinDocState) -> FinDocState:
        cik = state.get("resolved_cik")
        years = state.get("resolved_years") or []

        if not years:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                "retrieval node: no resolved_years to filter on"
            )
            return state

        # Drift must compare complete sections, not a relevance-ranked
        # sample. Query-ranking is appropriate for QA but cannot prove that
        # language is absent from another filing.
        if state.get("query_type") == "drift":
            hint = state.get("section_hint")
            item_keys = [hint] if hint in drift_sections else list(drift_sections)
            all_chunks: list[dict] = []
            sections: dict[int, dict[str, list[dict]]] = {}
            missing_years: list[int] = []
            for year in years:
                filing_ids = pg.get_filing_ids(cik, year)
                records = pg.get_chunks_for_filings_by_item(filing_ids, item_keys)
                chunks_for_year = [_record_to_chunk_dict(record, year) for record in records]
                if not chunks_for_year:
                    missing_years.append(year)
                    continue
                all_chunks.extend(chunks_for_year)
                sections[year] = {}
                for chunk in chunks_for_year:
                    sections[year].setdefault(chunk["item_key"] or "unknown", []).append(chunk)
            state["evidence_pack"] = {"chunks": all_chunks, "sections": sections}
            if missing_years:
                state["partial_result"] = True
                state["partial_result_reason"] = (
                    f"full drift sections missing for fiscal year(s) {missing_years}"
                )
            log_trace(
                state,
                "retrieval",
                "drift_full_section_loader",
                state["query"],
                f"loaded {len(all_chunks)} child chunks across years={years} sections={item_keys}",
            )
            return state

        sub_queries = state.get("sub_queries") or [state["query"]]
        sq_years = state.get("sub_query_years") or []

        def _years_for(sq_idx: int) -> list[int]:
            # a sub-query that names its own year(s) searches only those
            # filings; calendar-kind queries keep the +1 widening
            stated = sq_years[sq_idx] if sq_idx < len(sq_years) else []
            if not stated:
                return years
            allowed = set(stated)
            if state.get("year_kind") == "calendar":
                allowed |= {y + 1 for y in stated}
            return [y for y in years if y in allowed] or years

        tasks = [
            (year, sub_q, sq_idx)
            for sq_idx, sub_q in enumerate(sub_queries)
            for year in _years_for(sq_idx)
        ]

        def _run(task):
            year, sub_q, sq_idx = task
            query_type = state.get("query_type")
            section_hint = state.get("section_hint")
            hint = state.get("search_hint")
            use_hint = query_type == "general" or (
                query_type == "numeric" and not state.get("concept")
            )
            is_general = use_hint
            # logger.warning("[DBG] q_type=%s concept=%s hint=%s is_general=%s", query_type, state.get("concept"), section_hint, is_general)
            retr_q = (
                f"{sub_q}. {hint}"
                if (config.use_search_hint and hint and use_hint)
                else sub_q
            )
            if section_hint and is_general:
                # Use section_hint as a Pinecone metadata filter for dense search
                # to focus on the right section, while BM25 sparse search remains
                # unfiltered (it already scopes by filing_id).
                filters = {
                    "cik": cik,
                    "fiscal_year": year,
                    "item_key": {"$in": [section_hint]},
                }
            else:
                # For numeric queries, don't filter by section — financial
                # figures appear across Item 7, 8, and notes with inconsistent
                # item_key labeling across filings. Let retrieval search all
                # sections and rely on the reranker to surface the right chunk.
                filters = {"cik": cik, "fiscal_year": year}

            effective_top_k = config.final_top_k_by_query_type.get(
                query_type, config.final_top_k
            )
            # When searching all years, reduce per-year chunk count so total
            # evidence stays within synthesis budget (MAX_SYNTHESIS_CHUNKS=8).
            # 3 years × 3 chunks = 9, still fits; 3 years × 5 = 15, gets cut.
            if state.get("search_all_years") and years:
                effective_top_k = max(2, 8 // len(years))
            task_config = dataclasses.replace(config, final_top_k=effective_top_k)

            hits = retrieve(
                query=retr_q,
                rerank_query=sub_q,
                embedder=embedder,
                pg=pg,
                pc=pc,
                bm25=bm25,
                reranker=reranker,
                config=task_config,
                filters=filters,
                concept=state.get("concept"),
                query_type=state.get("query_type"),
                section_hint=state.get("section_hint"),
            )
            
            hint_ids = (
                {h.chunk_id for h in hits} if (section_hint and is_general) else set()
            )
            # general queries: the section hint is a guess, so also search the
            # whole filing and merge. If the year-scoped search still finds
            # nothing, retry across every ingested year for this cik (a bare
            # year in the query is often the event year, not the filing year).
            if is_general:
                # section_hint is a guess, not a fact: also search the whole
                # filing for this year and let the reranker pick the best chunks.
                if section_hint:
                    broad = retrieve(
                        query=retr_q,
                        rerank_query=sub_q,
                        embedder=embedder,
                        pg=pg,
                        pc=pc,
                        bm25=bm25,
                        reranker=reranker,
                        config=task_config,
                        filters={"cik": cik, "fiscal_year": year},
                        concept=state.get("concept"),
                        query_type=state.get("query_type"),
                        section_hint=None,
                    )
                    merged = {h.chunk_id: h for h in hits}
                    for h in broad:
                        old = merged.get(h.chunk_id)
                        if old is None or h.rerank_score > old.rerank_score:
                            merged[h.chunk_id] = h
                    hits = sorted(
                        merged.values(), key=lambda h: h.rerank_score, reverse=True
                    )[:effective_top_k]

                if not hits:
                    hits = retrieve(
                        query=retr_q,
                        rerank_query=sub_q,
                        embedder=embedder,
                        pg=pg,
                        pc=pc,
                        bm25=bm25,
                        reranker=reranker,
                        config=task_config,
                        filters={"cik": cik},
                        concept=state.get("concept"),
                        query_type=state.get("query_type"),
                        section_hint=state.get("section_hint"),
                    )
                    if hits:
                        log_trace(
                            state,
                            "retrieval",
                            "retrieval",
                            sub_q,
                            f"FY{year} filter starved this query -- broadened to all ingested years for cik={cik}",
                        )
            logger.warning(
                "[RETR-DEBUG] FY%s sub_q=%r -> %s",
                year,
                sub_q[:60],
                [(h.chunk_id, round(h.rerank_score, 3)) for h in hits],
            )
            return year, sq_idx, hits, hint_ids

        all_chunks = []
        with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as pool:
            for year, sq_idx, hits, hint_ids in pool.map(_run, tasks):
                for h in hits:
                    chunk = _hit_to_chunk_dict(h, year)
                    chunk["sub_q_idx"] = sq_idx
                    chunk["in_hint"] = h.chunk_id in hint_ids
                    all_chunks.append(chunk)

        if not all_chunks:
            state["partial_result"] = True
            state["partial_result_reason"] = (
                f"retrieval returned zero chunks for cik={cik} years={years}"
            )

        best_by_id: dict = {}
        for c in all_chunks:
            old = best_by_id.get(c["chunk_id"])
            if old is None or c["score"] > old["score"]:
                best_by_id[c["chunk_id"]] = c
        deduped_chunks = list(best_by_id.values())

        if state.get("query_type") != "drift" and deduped_chunks:
            by_year: dict = {}
            for c in deduped_chunks:
                by_year.setdefault((c["fiscal_year"], c.get("sub_q_idx", 0)), []).append(c)
            for lst in by_year.values():
                lst.sort(key=lambda c: c["score"], reverse=True)
                for i, c in enumerate(lst):
                    c["rank_in_year"] = i
            # interleave: each year's best first, raw score only breaks ties
            deduped_chunks.sort(key=lambda c: (c["rank_in_year"], -c["score"]))

        # logger.warning(
        #     "[RETR-DEBUG] merged order=%s", [c["chunk_id"] for c in deduped_chunks]
        # )
        logger.debug(
            "retrieval query_type=%s final_chunks=%d chunk_ids=%s",
            state.get("query_type"),
            len(deduped_chunks),
            [c["chunk_id"] for c in deduped_chunks],
        )

        # stamp each chunk with its filing's REAL fiscal year. The requested
        # year is wrong for broadened general queries (other years pulled in).
        if deduped_chunks:
            fy_by_filing = pg.get_fiscal_years_for_filing_ids(
                {c["filing_id"] for c in deduped_chunks}
            )
            for c in deduped_chunks:
                c["fiscal_year"] = fy_by_filing.get(c["filing_id"], c["fiscal_year"])

        # backstop: every chunk that reaches synthesis must actually belong
        # to the resolved company. This should be unreachable if
        # retriever.py's filters are correct -- if it ever fires, that's a
        # real bug regression, not routine noise, so it's flagged loudly
        # and the request degrades to partial_result rather than silently
        # answering from the wrong company's filing.
        if cik is not None:
            filing_to_cik = pg.get_cik_for_filing_ids(
                {c["filing_id"] for c in deduped_chunks}
            )
            wrong_company = [
                c for c in deduped_chunks if filing_to_cik.get(c["filing_id"]) != cik
            ]
            if wrong_company:
                logger.error(
                    "[SCOPING BUG] %d chunk(s) in evidence_pack do not match "
                    "resolved_cik=%s: %s",
                    len(wrong_company),
                    cik,
                    [c["chunk_id"] for c in wrong_company],
                )
                deduped_chunks = [c for c in deduped_chunks if c not in wrong_company]

        state["evidence_pack"] = {"chunks": deduped_chunks}
        return state

    return retrieval_node

def build_graph(
    call_llm: Callable[[str, str], str],
    embedder,
    pg,
    pc,
    bm25,
    reranker,
    retrieval_config: RetrievalConfig | None = None,
    entailment_checker: EntailmentChecker | None = None,
    # trigger_ingest=None,
) -> StateGraph:
    assert (
        get_tools_for_agent("supervisor") == []
    ), "supervisor must have zero bound tools (section 8.2)"

    drift_cfg = load_drift_config()
    drift_agent = DriftAgent(call_llm=call_llm, embedder=embedder, config=drift_cfg)
    retrieval_node = make_retrieval_node(
        embedder, pg, pc, bm25, reranker, retrieval_config,
        drift_sections=drift_cfg.sections,
    )

    graph = StateGraph(FinDocState)
    graph.add_node(
        "entity_resolution",
        _timed("entity_resolution", make_entity_resolution_node(call_llm)),
    )
    graph.add_node(
        "query_decomposer",
        _timed("query_decomposer", make_query_decomposer_node(call_llm)),
    )
    graph.add_node("resolution_failed", _resolution_failed_node)
    # graph.add_node(
    #     "year_resolution",
    #     _timed("year_resolution", make_year_resolution_node(pg, trigger_ingest)),
    # )
    graph.add_node(
        "year_resolution",
        _timed("year_resolution", make_year_resolution_node(pg)),
    )
    graph.add_node("retrieval", _timed("retrieval", retrieval_node))
    graph.add_node("drift_agent", _timed("drift_agent", drift_agent.run))
    graph.add_node("synthesis", _timed("synthesis", synthesis_node(call_llm)))
    graph.add_node(
        "answer_verifier",
        _timed("answer_verifier", answer_verifier_node(call_llm, entailment_checker)),
    )

    graph.set_entry_point("entity_resolution")
    graph.add_edge("entity_resolution", "query_decomposer")
    graph.add_conditional_edges(
        "query_decomposer",
        _route_after_resolution,
        {
            "resolution_failed": "resolution_failed",
            "year_resolution": "year_resolution",
        },
    )
    graph.add_edge("resolution_failed", END)
    graph.add_conditional_edges(
        "year_resolution",
        _route_after_year_resolution,
        {"end": END, "retrieval": "retrieval"},
    )
    graph.add_node(
        "numeric_verification",
        _timed(
            "numeric_verification",
            lambda s: numeric_verification_node(s, pg=pg),
        ),
    )

    graph.add_node("evidence_guard", _timed("evidence_guard", evidence_guard_node))
    graph.add_edge("retrieval", "evidence_guard")

    def _route_after_evidence_guard(state: FinDocState) -> str:
        return "drift_agent" if state.get("query_type") == "drift" else "numeric_verification"

    graph.add_conditional_edges(
        "evidence_guard",
        _route_after_evidence_guard,
        {"drift_agent": "drift_agent", "numeric_verification": "numeric_verification"},
    )

    def _route_after_numeric_verification(state: FinDocState) -> str:
        return "synthesis"

    graph.add_conditional_edges(
        "numeric_verification",
        _route_after_numeric_verification,
        {"synthesis": "synthesis"},
    )
    graph.add_edge("drift_agent", "synthesis")
    graph.add_edge("synthesis", "answer_verifier")
    graph.add_edge("answer_verifier", END)
    return graph


# def run_query(
#     query: str,
#     call_llm: Callable[[str, str], str],
#     embedder,
#     pg,
#     pc,
#     bm25,
#     reranker,
#     company_query: str | None = None,
#     entailment_checker: EntailmentChecker | None = None,
#     trigger_ingest=None,
# ):
#     state = new_state(query)
#     if company_query:
#         state["company_query"] = company_query
#     compiled = build_graph(
#         call_llm,
#         embedder,
#         pg,
#         pc,
#         bm25,
#         reranker,
#         entailment_checker=entailment_checker,
#         trigger_ingest=trigger_ingest,
#     ).compile()
#     result = compiled.invoke(state)
#     try:
#         trace_path = dump_trace(result)
#         logger.warning("[TRACE] %s", trace_path)
#     except Exception:
#         logger.exception("trace dump failed (non-fatal)")
#     return result
def run_query(query, compiled_graph, company_query=None, trigger_ingest=None):
    state = new_state(query)
    if company_query:
        state["company_query"] = company_query
    if trigger_ingest:
        state["trigger_ingest_fn"] = trigger_ingest
    result = compiled_graph.invoke(state)
    try:
        trace_path = dump_trace(result)
        logger.warning("[TRACE] %s", trace_path)
    except Exception:
        logger.exception("trace dump failed (non-fatal)")
    return result
