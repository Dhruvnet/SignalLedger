from __future__ import annotations

import contextlib
import functools
import logging
import os
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _client():
    from langfuse import get_client

    return get_client()


def _md(d: dict) -> dict[str, str]:
    """Langfuse v4 propagated metadata: str values, max 200 chars."""
    return {str(k): str(v)[:200] for k, v in d.items() if v is not None}


def observe(**kw: Any):
    """Lazy @observe: real decorator when keys exist, passthrough otherwise."""

    def deco(fn):
        wrapped = None

        @functools.wraps(fn)
        def inner(*a, **k):
            nonlocal wrapped
            if not enabled():
                return fn(*a, **k)
            if wrapped is None:
                from langfuse import observe as _observe

                wrapped = _observe(**kw)(fn)
            return wrapped(*a, **k)

        return inner

    return deco


@contextlib.contextmanager
def span(name: str):
    if not enabled():
        yield
        return
    try:
        cm = _client().start_as_current_observation(name=name)
    except Exception:  # noqa: BLE001
        logger.exception("langfuse span init failed")
        yield
        return
    with cm:
        yield


@contextlib.contextmanager
def propagate(trace_name: str, tags: list[str] | None = None, metadata: dict | None = None):
    """Attach trace-level attributes to this span and every child (v4 model)."""
    if not enabled():
        yield
        return
    try:
        from langfuse import propagate_attributes

        cm = propagate_attributes(
            trace_name=trace_name,
            tags=[t[:200] for t in (tags or [])],
            metadata=_md(metadata or {}),
        )
    except Exception:  # noqa: BLE001
        logger.exception("langfuse propagate init failed")
        yield
        return
    with cm:
        yield


def update_generation(**kw: Any) -> None:
    if not enabled():
        return
    try:
        _client().update_current_generation(
            **{k: v for k, v in kw.items() if v is not None}
        )
    except Exception:  # noqa: BLE001
        logger.exception("langfuse update_generation failed")


def set_input(data: dict) -> None:
    if not enabled():
        return
    try:
        _client().update_current_span(input=data)
    except Exception:  # noqa: BLE001
        logger.exception("langfuse set_input failed")


def current_trace_id() -> str | None:
    if not enabled():
        return None
    try:
        return _client().get_current_trace_id()
    except Exception:  # noqa: BLE001
        return None


def record_result(state: dict, source: str) -> None:
    """Root-span output/metadata and scores. Never raises."""
    if not enabled():
        return
    try:
        lf = _client()
        report = [r for r in (state.get("verification_report") or []) if isinstance(r, dict)]
        qtype = state.get("query_type") or "unknown"
        lf.update_current_span(
            output={
                "answer": state.get("answer"),
                "citations": state.get("citations") or [],
            },
            metadata=_md(
                {
                    "query_type": qtype,
                    "source": source,
                    "cik": state.get("resolved_cik"),
                    "years": state.get("resolved_years"),
                    "partial_reason": state.get("partial_result_reason") or "",
                    "verification_labels": dict(Counter(str(r.get("label")) for r in report)),
                }
            ),
        )
        lf.score_current_trace(
            name="partial_result",
            value=1.0 if state.get("partial_result") else 0.0,
        )
        if report:
            passed = sum(1 for r in report if r.get("passed"))
            lf.score_current_trace(name="verification_pass_rate", value=passed / len(report))
    except Exception:  # noqa: BLE001
        logger.exception("langfuse record_result failed")


def flush() -> None:
    if not enabled():
        return
    try:
        _client().flush()
    except Exception:  # noqa: BLE001
        logger.exception("langfuse flush failed")