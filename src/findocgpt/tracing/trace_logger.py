"""Per-query JSON trace. Answers 'what exact text did the checker judge? not committed"""
from __future__ import annotations

import dataclasses
import datetime
import json
import os
from pathlib import Path

TRACE_DIR = Path(os.getenv("FINDOC_TRACE_DIR", "data/traces"))


def _default(o):
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def dump_trace(state) -> Path:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    chunks = (state.get("evidence_pack") or {}).get("chunks", [])
    record = {
        "query": state.get("query"),
        "resolved_cik": state.get("resolved_cik"),
        "resolved_years": state.get("resolved_years"),
        "query_type": state.get("query_type"),
        "sub_queries": state.get("sub_queries"),
        "evidence": [
            {
                "chunk_id": c["chunk_id"],
                "parent_chunk_id": c.get("parent_chunk_id"),
                "fiscal_year": c.get("fiscal_year"),
                "score": c.get("score"),
                "text": c["text"],  # exact premise the checker sees
            }
            for c in chunks
        ],
        "numeric_verifications": state.get("numeric_verifications"),
        "raw_llm_output": state.get("_debug_raw_llm_output"),
        "prose_claims": state.get("prose_claims"),
        "answer": state.get("answer"),
        "citations": state.get("citations"),
        "verification_report": state.get("verification_report"),
        "partial_result": state.get("partial_result"),
        "partial_result_reason": state.get("partial_result_reason"),
        "agent_trace": state.get("agent_trace"),
    }
    path = TRACE_DIR / f"{ts}.json"
    path.write_text(
        json.dumps(record, default=_default, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path