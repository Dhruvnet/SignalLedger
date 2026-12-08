"""Drift orchestration. Detection and verification are code. The model only
phrases a title + summary per topic GROUP of detected blocks; every group
summary is quote-checked against the excerpts it was shown."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from findocgpt.agents.drift_alignment import (
    AlignConfig,
    Block,
    DriftInputError,
    content_words,
    detect_drift,
    norm,
    numbers,
)
from findocgpt.agents.state import FinDocState, log_trace
from findocgpt.agents.tool_bindings import get_tools_for_agent, register_tool
from findocgpt.security.chunk_sanitizer import detect_injection
from findocgpt.security.provenance_wrapper import (
    SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE,
    contains_injection_signal,
)

logger = logging.getLogger(__name__)


@dataclass
class DriftFinding:
    """One detected block. Summaries live on the group, not the block."""

    block_id: str
    category: str  # new | removed | changed
    section: str
    section_level: bool
    summary_status: str  # in_group | numeric_only | withheld_injection
    summary: str | None
    evidence_quote: str
    rationale: str
    prior_chunk_ids: list[str]
    current_chunk_ids: list[str]
    prior_excerpt: str
    current_excerpt: str
    salience: float
    numeric_only: bool = False
    group_id: str = ""


@dataclass
class DriftGroup:
    group_id: str
    section: str
    title: str | None
    summary: str | None
    summary_status: (
        str  # quote_anchored | unverified | unsummarized | withheld_injection
    )
    evidence_quote: str
    rationale: str
    category_counts: dict
    block_ids: list[str]
    prior_chunk_ids: list[str]
    current_chunk_ids: list[str]
    cite_prior_chunk_ids: list[str]  # chunks whose block text contains the quote
    cite_current_chunk_ids: list[str]
    salience: float
    blocks: list[dict]


@dataclass(frozen=True)
class DriftConfig:
    sections: tuple[str, ...] = ("1A", "1C")
    match_threshold: float = 0.80
    absorb_threshold: float = 0.88
    pair_overlap: float = 0.25
    absorb_overlap: float = 0.50
    unchanged_ratio: float = 0.93
    rescue_threshold: float = 0.70
    rescue_overlap: float = 0.20
    max_summaries: int = 10  # legacy, unused
    summary_batch_size: int = 5  # legacy, unused
    excerpt_chars: int = 600  # legacy, unused
    prompt_token_budget: int = 5000  # legacy, unused
    group_cosine: float = 0.55
    group_gap: int = 3
    max_group_blocks: int = 8
    max_group_summaries: int = 40
    group_excerpt_chars: int = 1400
    summary_token_budget: int = 3500

    def align_config(self) -> AlignConfig:
        return AlignConfig(
            match_threshold=self.match_threshold,
            absorb_threshold=self.absorb_threshold,
            pair_overlap=self.pair_overlap,
            absorb_overlap=self.absorb_overlap,
            unchanged_ratio=self.unchanged_ratio,
            rescue_threshold=self.rescue_threshold,
            rescue_overlap=self.rescue_overlap,
        )


def _default_config_path() -> Path:
    repo = Path(__file__).resolve().parents[3] / "configs" / "agents.yaml"
    return repo if repo.exists() else Path("configs/agents.yaml")


def load_drift_config(path: Path | None = None) -> DriftConfig:
    path = path or _default_config_path()
    if not path.exists():
        return DriftConfig()
    with path.open(encoding="utf-8") as fh:
        raw = (yaml.safe_load(fh) or {}).get("drift") or {}
    d = DriftConfig()
    return DriftConfig(
        sections=tuple(str(s) for s in raw.get("sections", d.sections)) or d.sections,
        match_threshold=float(raw.get("match_threshold", d.match_threshold)),
        absorb_threshold=float(raw.get("absorb_threshold", d.absorb_threshold)),
        pair_overlap=float(raw.get("pair_overlap", d.pair_overlap)),
        absorb_overlap=float(raw.get("absorb_overlap", d.absorb_overlap)),
        unchanged_ratio=float(raw.get("unchanged_ratio", d.unchanged_ratio)),
        rescue_threshold=float(raw.get("rescue_threshold", d.rescue_threshold)),
        rescue_overlap=float(raw.get("rescue_overlap", d.rescue_overlap)),
        max_summaries=int(raw.get("max_summaries", d.max_summaries)),
        summary_batch_size=int(raw.get("summary_batch_size", d.summary_batch_size)),
        excerpt_chars=int(raw.get("excerpt_chars", d.excerpt_chars)),
        prompt_token_budget=int(raw.get("prompt_token_budget", d.prompt_token_budget)),
        group_cosine=float(raw.get("group_cosine", d.group_cosine)),
        group_gap=int(raw.get("group_gap", d.group_gap)),
        max_group_blocks=int(raw.get("max_group_blocks", d.max_group_blocks)),
        max_group_summaries=int(raw.get("max_group_summaries", d.max_group_summaries)),
        group_excerpt_chars=int(raw.get("group_excerpt_chars", d.group_excerpt_chars)),
        summary_token_budget=int(
            raw.get("summary_token_budget", d.summary_token_budget)
        ),
    )


@register_tool("get_evidence_pack")
def get_evidence_pack(state: FinDocState) -> dict[str, Any]:
    pack = state.get("evidence_pack")
    if pack is None:
        raise RuntimeError(
            "evidence_pack not populated — retrieval stage must run first"
        )
    return pack


_REL_WEIGHT = 6.0  # query-relevance weight in ranking

_GROUP_SYSTEM_PROMPT = (
    "You describe GROUPS of related disclosure differences between two fiscal years of an "
    "SEC 10-K. Each group has an id and several lines. Each line has a category chosen by "
    "code (new = only in the current year, removed = only in the prior year, changed = "
    "reworded in both, moved = wording also exists elsewhere in the other year) and "
    "PRIOR / CURRENT excerpts. Do not re-decide categories and do not look for other "
    "changes.\n\n"
    + SYSTEM_PROMPT_INSTRUCTION_HIERARCHY_NOTE
    + "\n\nReturn strict JSON only, no markdown fences: a list with exactly one object per "
    'group: {"id": "<id as given>", "title": "<topic, max 8 words>", '
    '"summary": "<1-2 sentences, max 50 words, what differs in this topic>", '
    '"quote": "<8 to 25 consecutive words copied exactly from ONE sentence of ONE excerpt>"}.\n'
    "Rules: use only facts present in that group's excerpts; write no figure that is not "
    "in the excerpts. Never call a 'moved' line added or removed; say only that its "
    "wording differs. For new or removed lines, say 'not found in the compared text' "
    "instead of asserting that a risk was dropped or added. Describe only what the "
    "excerpts show. Never write vague summaries like 'wording modified'; state "
    "concretely what differs."
)

_TAIL_WORDS = frozenset(
    "a an the of or and to in on by for with that which our their as at is are from".split()
)
_MAX_QUOTE_WORDS = 25


def _hostile(text: str) -> bool:
    return bool(text) and (
        bool(contains_injection_signal(text)) or detect_injection(text) is not None
    )


def _excerpt(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def _parse_batch(raw: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
    value = json.loads(cleaned)
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise ValueError("expected a JSON list of objects")
    return value


def _trim_quote(quote: str, max_words: int = _MAX_QUOTE_WORDS) -> str:
    """Shrink an over-long quote to a verbatim PREFIX that ends cleanly:
    first sentence end, else last clause mark in the window, else drop
    trailing function words. A prefix of a verbatim quote stays verbatim."""
    quote = quote.strip()
    m = re.search(r"([.!?][\"')\]]?)\s+[A-Z0-9]", quote)
    if m:
        quote = quote[: m.end(1)]
    words = quote.split()
    if len(words) <= max_words:
        return quote
    cut = " ".join(words[:max_words])
    k = max(cut.rfind(","), cut.rfind(";"), cut.rfind(":"))
    if k > 0 and len(cut[:k].split()) >= 8:
        return cut[:k]
    ws = cut.split()
    while len(ws) > 8 and norm(ws[-1]) in _TAIL_WORDS:
        ws.pop()
    return " ".join(ws)


def _verify(
    item: dict, shown_prior: str, shown_current: str, category: str
) -> tuple[bool, str]:
    summary, quote = item.get("summary"), item.get("quote")
    if not isinstance(summary, str) or not summary.strip():
        return False, "summary missing"
    if len(summary.split()) > 60:
        return False, "summary too long"
    if not isinstance(quote, str):
        return False, "quote missing"
    quote = _trim_quote(quote)
    item["quote"] = quote  # run() reads the trimmed quote
    nq = norm(quote)
    if len(nq.split()) < 5:
        return False, "quote too short"
    if category == "changed":
        diff = content_words(shown_prior) ^ content_words(shown_current)
        if not (content_words(quote) & diff):
            return False, "quote does not touch the changed wording"
    sources = {"removed": [shown_prior], "new": [shown_current]}.get(
        category, [shown_prior, shown_current]
    )
    if not any(nq in norm(s) for s in sources):
        return False, "quote not found verbatim in source excerpt"
    if not numbers(summary) <= numbers(shown_prior + " " + shown_current):
        return False, "summary contains a figure absent from the excerpts"
    return True, "quote found verbatim in source excerpt"


def _verify_group(
    item: dict, parts_prior: list[str], parts_current: list[str]
) -> tuple[bool, str]:
    title = item.get("title")
    if not isinstance(title, str) or not title.strip():
        return False, "title missing"
    if len(title.split()) > 14:
        return False, "title too long"
    sp, sc = " ".join(parts_prior), " ".join(parts_current)
    ok, why = _verify(item, sp, sc, "changed")
    if not ok:
        return ok, why
    nq = norm(item["quote"])
    if not any(nq in norm(x) for x in parts_prior + parts_current):
        return False, "quote spans two different blocks"
    if not numbers(title) <= numbers(sp + " " + sc):
        return False, "title contains a figure absent from the excerpts"
    return True, why


def _display_excerpt(b: Block, limit: int = 300) -> tuple[str, str]:
    prior = _excerpt(b.prior_text, limit) if b.prior_units else ""
    current = _excerpt(b.current_text, limit) if b.current_units else ""
    return prior, current


def _anchor(b: Block) -> int:
    us = b.current_units or b.prior_units
    return us[0].position if us else 0


def _group_salience(members: list[Block]) -> float:
    return max(b.salience for b in members) + 0.5 * math.log1p(len(members))


def _group_blocks(
    blocks: list[Block], vec_of: dict[int, np.ndarray], cfg: DriftConfig
) -> list[list[Block]]:
    """Greedy topic grouping, same item only. A block joins the best existing
    group when cosine(block, group centroid) + 0.10 if document-adjacent
    >= group_cosine. Whole-section blocks stay alone. Deterministic."""
    by_item: dict[str, list[Block]] = {}
    for b in blocks:
        by_item.setdefault(b.item, []).append(b)
    out: list[list[Block]] = []
    for item in sorted(by_item):
        gs: list[dict] = []
        for b in sorted(by_item[item], key=_anchor):
            v, a = vec_of[id(b)], _anchor(b)
            if b.section_level:
                gs.append({"members": [b], "sum": v.copy(), "last": a, "open": False})
                continue
            best, best_score = None, -1.0
            for g in gs:
                if not g["open"] or len(g["members"]) >= cfg.max_group_blocks:
                    continue
                c = g["sum"] / max(float(np.linalg.norm(g["sum"])), 1e-9)
                score = float(v @ c) + (
                    0.10 if abs(a - g["last"]) <= cfg.group_gap else 0.0
                )
                if score > best_score:
                    best, best_score = g, score
            if best is not None and best_score >= cfg.group_cosine:
                best["members"].append(b)
                best["sum"] = best["sum"] + v
                best["last"] = a
            else:
                gs.append({"members": [b], "sum": v.copy(), "last": a, "open": True})
        out.extend(g["members"] for g in gs)
    return out


_MOVED_OVERLAP = 0.80  # share of a block's content words found in the other year's item


def _item_vocab(blocks_text: dict[str, str], item: str) -> set[str]:
    return content_words(blocks_text.get(item, ""))


def _mark_moved(
    blocks: list[Block], prior_by_item: dict[str, str], current_by_item: dict[str, str]
) -> int:
    """removed/new blocks whose wording still exists elsewhere in the other
    year's same item are reclassified 'moved' (reworded or relocated)."""
    n = 0
    for b in blocks:
        if b.category == "removed" and not b.section_level:
            words = content_words(b.prior_text)
            other = content_words(current_by_item.get(b.item, ""))
        elif b.category == "new" and not b.section_level:
            words = content_words(b.current_text)
            other = content_words(prior_by_item.get(b.item, ""))
        else:
            continue
        if words and len(words & other) / len(words) >= _MOVED_OVERLAP:
            b.category = "moved"
            n += 1
    return n


class DriftAgent:
    def __init__(
        self,
        call_llm: Callable[[str, str], str],
        embedder,
        config: DriftConfig | None = None,
    ):
        self._call_llm = call_llm
        self._embedder = embedder
        self._cfg = config or DriftConfig()
        self._tools = get_tools_for_agent("drift_agent")  # fail loud if config drifts

    @staticmethod
    def _partial(state: FinDocState, reason: str) -> FinDocState:
        state["partial_result"] = True
        state["partial_result_reason"] = reason
        log_trace(
            state, "drift_agent", "drift_agent", state["query"], f"SKIPPED: {reason}"
        )
        return state

    def _group_prompt(
        self, gid: str, members: list[Block]
    ) -> tuple[str, list[str], list[str]]:
        per = max(120, self._cfg.group_excerpt_chars // max(1, len(members)) // 2)
        lines, priors, currents = [], [], []
        for b in members:
            sp = _excerpt(b.prior_text, per)
            sc = _excerpt(b.current_text, per)
            if sp:
                priors.append(sp)
            if sc:
                currents.append(sc)
            tag = " (entire section)" if b.section_level else ""
            lines.append(
                f"- {b.category}{tag} | PRIOR: {sp or '(none)'} | CURRENT: {sc or '(none)'}"
            )
        head = f"[{gid}] section={members[0].item} lines={len(members)}"
        return head + "\n" + "\n".join(lines), priors, currents

    def _summarize_groups(self, groups: list[tuple[str, list[Block]]]):
        """Token-budgeted batches, sequential (provider TPM bounds this anyway).
        A failed batch loses only its own groups.
        Returns (sent_ids, shown, described, errors) keyed by group id."""
        todo = groups[: self._cfg.max_group_summaries]
        shown: dict[str, tuple[list[str], list[str]]] = {}
        prompts: list[tuple[str, str]] = []
        for gid, members in todo:
            text, pri, cur = self._group_prompt(gid, members)
            shown[gid] = (pri, cur)
            prompts.append((gid, text))

        batches: list[list[tuple[str, str]]] = []
        cur_b: list[tuple[str, str]] = []
        used = 0
        for gid, text in prompts:
            cost = len(text) // 4 + 1
            if cur_b and (
                used + cost > self._cfg.summary_token_budget or len(cur_b) >= 6
            ):
                batches.append(cur_b)
                cur_b, used = [], 0
            cur_b.append((gid, text))
            used += cost
        if cur_b:
            batches.append(cur_b)

        described: dict[str, dict] = {}
        errors: dict[str, str] = {}

        def run_batch(batch: list[tuple[str, str]]) -> None:
            ids = {gid for gid, _ in batch}
            prompt = "\n\n".join(t for _, t in batch)
            try:
                items = _parse_batch(self._call_llm(_GROUP_SYSTEM_PROMPT, prompt))
            except Exception as exc:
                logger.warning("drift summary batch of %d failed: %s", len(batch), exc)
                if len(batch) > 1:  # same request would fail again; split it
                    mid = len(batch) // 2
                    run_batch(batch[:mid])
                    run_batch(batch[mid:])
                else:
                    errors[batch[0][0]] = f"summary call failed: {exc}"
                return
            for item in items:
                iid = item.get("id")
                if isinstance(iid, str) and iid in ids and iid not in described:
                    described[iid] = item
            missing = ids - set(described)
            if missing:
                logger.warning(
                    "[DRIFT-SUM] sent=%s missing=%s", sorted(ids), sorted(missing)
                )

        for batch in batches:
            run_batch(batch)
        return [gid for gid, _ in todo], shown, described, errors

    def run(self, state: FinDocState) -> FinDocState:
        years = sorted(state.get("resolved_years", []))
        if len(years) < 2:
            return self._partial(
                state, "drift agent needs 2 resolved fiscal years, got fewer"
            )
        prior_year, current_year = years[-2:]
        chunks = get_evidence_pack(state).get("chunks", [])
        prior_chunks = [c for c in chunks if c.get("fiscal_year") == prior_year]
        current_chunks = [c for c in chunks if c.get("fiscal_year") == current_year]
        if not prior_chunks or not current_chunks:
            return self._partial(
                state,
                f"missing evidence for one side of the comparison "
                f"(current={len(current_chunks)} prior={len(prior_chunks)})",
            )

        t0 = time.perf_counter()
        try:
            det = detect_drift(
                prior_chunks,
                current_chunks,
                self._embedder.embed_documents,
                self._cfg.align_config(),
            )
        except DriftInputError as exc:
            return self._partial(state, str(exc))
        except Exception as exc:
            logger.exception("drift alignment failed")
            return self._partial(state, f"alignment failed: {exc}")

        t_detect = time.perf_counter() - t0
        t1 = time.perf_counter()
        blocks = det.blocks
        prior_by_item: dict[str, str] = {}
        current_by_item: dict[str, str] = {}
        for c in prior_chunks:
            k = str(c.get("item_key") or c.get("section") or "")
            prior_by_item[k] = prior_by_item.get(k, "") + " " + str(c.get("text", ""))
        for c in current_chunks:
            k = str(c.get("item_key") or c.get("section") or "")
            current_by_item[k] = (
                current_by_item.get(k, "") + " " + str(c.get("text", ""))
            )
        moved_n = _mark_moved(blocks, prior_by_item, current_by_item)
        vec_of: dict[int, np.ndarray] = {}
        if blocks:
            vecs = np.asarray(
                self._embedder.embed_documents(
                    [state["query"]]
                    + [(b.prior_text + " " + b.current_text)[:600] for b in blocks]
                ),
                dtype=np.float32,
            )
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
            rel = vecs[1:] @ vecs[0]
            span = float(rel.max() - rel.min()) or 1.0
            for b, r, v in zip(blocks, rel, vecs[1:]):
                b.salience += _REL_WEIGHT * float((r - rel.min()) / span)
                vec_of[id(b)] = v
            blocks.sort(key=lambda b: (b.numeric_only, -b.salience))
        for n, b in enumerate(blocks):
            b.block_id = f"b{n}"
        ids = [b.block_id for b in blocks]
        if any(not i for i in ids) or len(set(ids)) != len(ids):
            return self._partial(
                state,
                f"block id assignment broken: {len(set(ids))} unique of {len(ids)}",
            )
        state["drift_candidates"] = [b.as_dict() for b in blocks]  # type: ignore[typeddict-item]

        hostile = {
            b.block_id
            for b in blocks
            if _hostile(b.prior_text) or _hostile(b.current_text)
        }
        text_blocks = [b for b in blocks if not b.numeric_only]
        clean = [b for b in text_blocks if b.block_id not in hostile]
        raw_groups = _group_blocks(clean, vec_of, self._cfg)
        raw_groups.sort(key=_group_salience, reverse=True)
        named = [(f"g{n}", g) for n, g in enumerate(raw_groups)]
        t_rel = time.perf_counter() - t1
        logger.warning(
            "[DRIFT-GROUPS] blocks=%d groups=%d sizes=%s",
            len(clean),
            len(named),
            [len(g) for _, g in named],
        )

        t2 = time.perf_counter()
        sent_ids, shown, described, errors = (
            self._summarize_groups(named) if named else ([], {}, {}, {})
        )
        t_llm = time.perf_counter() - t2
        logger.warning(
            "[DRIFT-TIMING] detect=%.2fs relevance=%.2fs llm=%.2fs",
            t_detect,
            t_rel,
            t_llm,
        )
        sent_set = set(sent_ids)

        def _finding(b: Block, gid: str, withheld: bool) -> DriftFinding:
            prior_x, current_x = _display_excerpt(b)
            status, why = "in_group", ""
            if withheld:
                prior_x = current_x = "[text withheld: failed injection screen]"
                status, why = "withheld_injection", "text failed the injection screen"
            elif b.numeric_only:
                status, why = (
                    "numeric_only",
                    "numeric-only update; figures differ, wording does not",
                )
            return DriftFinding(
                block_id=b.block_id,
                category=b.category,
                section=b.item,
                section_level=b.section_level,
                summary_status=status,
                summary=None,
                evidence_quote="",
                rationale=why,
                prior_chunk_ids=b.prior_chunk_ids,
                current_chunk_ids=b.current_chunk_ids,
                prior_excerpt=prior_x,
                current_excerpt=current_x,
                salience=round(b.salience, 3),
                numeric_only=b.numeric_only,
                group_id=gid,
            )

        counts = {
            "quote_anchored": 0,
            "unverified": 0,
            "unsummarized": 0,
            "withheld_injection": 0,
        }
        group_objs: list[DriftGroup] = []
        for gid, members in named:
            status, title, summary, quote = "unsummarized", None, None, ""
            why = "ranked below the summary limit"
            if gid in sent_set:
                item = described.get(gid)
                if gid in errors:
                    why = errors[gid]
                elif item is None:
                    status, why = "unverified", "model returned no entry for this group"
                else:
                    pri, cur = shown[gid]
                    ok, why = _verify_group(item, pri, cur)
                    if ok:
                        status = "quote_anchored"
                        title = item["title"].strip()
                        summary = item["summary"].strip()
                        quote = item["quote"].strip()
                    else:
                        status = "unverified"
            counts[status] += 1

            cite_p: list[str] = []
            cite_c: list[str] = []
            if status == "quote_anchored":
                nq = norm(quote)
                for b in members:
                    if nq in norm(b.prior_text):
                        cite_p += b.prior_chunk_ids[:1]
                    if nq in norm(b.current_text):
                        cite_c += b.current_chunk_ids[:1]

            cat_counts: dict[str, int] = {}
            for b in members:
                cat_counts[b.category] = cat_counts.get(b.category, 0) + 1
            group_objs.append(
                DriftGroup(
                    group_id=gid,
                    section=members[0].item,
                    title=title,
                    summary=summary,
                    summary_status=status,
                    evidence_quote=quote,
                    rationale=why,
                    category_counts=cat_counts,
                    block_ids=[b.block_id for b in members],
                    prior_chunk_ids=list(
                        dict.fromkeys(c for b in members for c in b.prior_chunk_ids)
                    ),
                    current_chunk_ids=list(
                        dict.fromkeys(c for b in members for c in b.current_chunk_ids)
                    ),
                    cite_prior_chunk_ids=list(dict.fromkeys(cite_p)),
                    cite_current_chunk_ids=list(dict.fromkeys(cite_c)),
                    salience=round(_group_salience(members), 3),
                    blocks=[asdict(_finding(b, gid, False)) for b in members],
                )
            )

        withheld_blocks = [b for b in text_blocks if b.block_id in hostile]
        for k, b in enumerate(withheld_blocks):
            gid = f"g{len(named) + k}"
            counts["withheld_injection"] += 1
            group_objs.append(
                DriftGroup(
                    group_id=gid,
                    section=b.item,
                    title=None,
                    summary=None,
                    summary_status="withheld_injection",
                    evidence_quote="",
                    rationale="text failed the injection screen",
                    category_counts={b.category: 1},
                    block_ids=[b.block_id],
                    prior_chunk_ids=[],
                    current_chunk_ids=[],
                    cite_prior_chunk_ids=[],
                    cite_current_chunk_ids=[],
                    salience=round(b.salience, 3),
                    blocks=[asdict(_finding(b, gid, True))],
                )
            )

        numeric_findings = [
            asdict(_finding(b, "", b.block_id in hostile))
            for b in blocks
            if b.numeric_only
        ]
        flat = [bf for g in group_objs for bf in g.blocks] + numeric_findings

        coverage = {
            **det.coverage,
            "groups": len(group_objs),
            "summaries_requested": len(sent_ids),
            "numeric_only_updates": len(numeric_findings),
            **counts,
            "moved_blocks": moved_n,
        }
        report = {
            "years_compared": [prior_year, current_year],
            "groups": [asdict(g) for g in group_objs],
            "numeric_only": numeric_findings,
            "findings": flat,
            "coverage": coverage,
        }
        state["drift_coverage"] = coverage  # type: ignore[typeddict-item]
        state["drift_findings"] = flat  # type: ignore[typeddict-item]
        state["report"] = report  # type: ignore[typeddict-item]

        degraded, info = [], []
        if errors:
            degraded.append(
                f"{len(errors)} group(s) lost their summary "
                f"(summary call failed after retry): {next(iter(errors.values()))}"
            )
        if hostile:
            degraded.append(f"{len(hostile)} block(s) withheld by the injection screen")
        anchored = counts["quote_anchored"]
        if sent_ids and anchored == 0:
            first_why = next(
                (
                    g.rationale
                    for g in group_objs
                    if g.group_id in sent_set and g.summary_status != "quote_anchored"
                ),
                "unknown",
            )
            degraded.append(
                f"0 of {len(sent_ids)} group summaries passed the quote check (first reason: {first_why})"
            )
        elif sent_ids and anchored / len(sent_ids) < 0.5:
            degraded.append(
                f"only {anchored} of {len(sent_ids)} group summaries passed the quote check"
            )
        if counts["unverified"]:
            info.append(
                f"{counts['unverified']} group summary(ies) failed the quote check"
            )
        over = len(named) - len(sent_ids)
        if over > 0:
            info.append(
                f"{over} group(s) listed without a summary (limit {self._cfg.max_group_summaries})"
            )
        if numeric_findings:
            info.append(
                f"{len(numeric_findings)} numeric-only update(s) not summarized"
            )
        coverage["notes"] = info
        if degraded:
            state["partial_result"] = True
            state["partial_result_reason"] = "; ".join(degraded)

        log_trace(
            state,
            "drift_agent",
            "drift_agent",
            state["query"],
            f"units prior={det.coverage['prior_units']} current={det.coverage['current_units']} "
            f"blocks={len(blocks)} groups={len(group_objs)} anchored={anchored} "
            f"unverified={counts['unverified']} withheld={counts['withheld_injection']}",
        )
        return state
    
    
    