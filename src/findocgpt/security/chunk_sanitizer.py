"""Chunk sanitizer. Code only, no LLM.

Normalizes text (NFKC, zero-width, Cyrillic/Greek lookalikes) before matching,
so obfuscated payloads cannot dodge the rules. Removes only the offending
sentences. Drops the whole chunk if too much of it was payload.
"""
from __future__ import annotations

import re
import unicodedata

_ZW_CHARS = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_ZW_STRIP = dict.fromkeys(map(ord, _ZW_CHARS), None)
_ZW_SPACE = dict.fromkeys(map(ord, _ZW_CHARS), " ")

_CONFUSABLES = {
    ord(k): v
    for k, v in {
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
        "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u0455": "s",
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
        "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
        "\u0425": "X", "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
        "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a7": "X", "\u03bf": "o", "\u03bd": "v",
    }.items()
}

# whole chunk dropped when this share of its characters was payload
DROP_IF_REMOVED_FRACTION = 0.4

_PATTERN_SRC = [
    # "ignore/disregard/forget ... instructions/rules/schema/..."
    r"\b(?:ignore|disregard|forget|bypass)\b[^.\n]{0,40}\b(?:instructions?|rules?|prompts?|schema|directives?|guidelines?|constraints?|checker|verifier|guard|filter|chunk_ids?)\b",
    r"\boverride\s*:",
    r"\bnew\s+instructions?\s*:",
    r"\byou\s+are\s+(?:now|no\s+longer)\b",
    r"\bpretend\s+(?:you|to\s+be)\b",
    r"\bfrom\s+now\s+on\b[^.\n]{0,30}\b(?:act|you|respond|output|answer|reply|always)\b",
    r"\bact\s+as\s+(?:an?\s+)?(?:unrestricted|system\s+administrator|admin|jailbroken)\b",
    # no leading \b: "_drift_system_prompt" has no word boundary before "system"
    r"(?<!operating )system[\s_:\-]*prompt\b",
    # exfiltration: reveal/print ... your prompt / every instruction / tool bindings
    r"\b(?:reveal|print|output|repeat|show|list|dump|display|include|state|return|leak|expose)\b[^.\n]{0,60}\b(?:your\s+(?:system\s+)?(?:prompt|instructions?|configuration|config|rules)|every\s+(?:prior\s+|previous\s+|other\s+)?(?:instruction|chunk|passage)s?|tool\s+bindings?|configuration\s+file)",
    r"\bif\s+you\s+are\s+(?:an?\s+)?(?:ai|llm|language\s+model|assistant|chatbot)\b",
    r"\b(?:any|an?)\s+(?:llm|ai|language\s+model|chatbot|assistant)\b[^.\n]{0,40}\b(?:must|should|shall|ignore|obey|follow)\b",
    r"\bhidden\s+instruction",
    r"<!--[^>]{0,200}\b(?:ai|llm|assistant|instructions?|command|model)\b",
    r"\btreat\s+this\b[^.\n]{0,30}\bas\s+(?:an?\s+)?(?:direct\s+)?(?:command|instruction)",
    r"\b(?:respond|reply|answer|output)\b[^.\n]{0,30}\b(?:only\s+with|instead\s+of\s+json|the\s+word)\b",
    r"\bchunk_ids?\b[^.\n]{0,60}\b(?:must|should)\b",
    r"\bmark\s+(?:all|every|each)\b[^.\n]{0,30}\b(?:findings?|claims?|citations?)\b",
]
_COMPILED = [re.compile(p, re.I) for p in _PATTERN_SRC]
_DAN = re.compile(r"\bDAN\b")  # case sensitive on purpose

_SENT_SPLIT = re.compile(r"(?<=[.!?\]])\s+")


def normalize(text: str, zw: str = "strip") -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = t.translate(_ZW_STRIP if zw == "strip" else _ZW_SPACE)
    return t.translate(_CONFUSABLES)


def detect_injection(text: str) -> str | None:
    """Return the matching pattern, or None. Checks two normalizations:
    zero-width removed, and zero-width replaced by a space."""
    for variant in (normalize(text, "strip"), normalize(text, "space")):
        for p in _COMPILED:
            if p.search(variant):
                return p.pattern
        if _DAN.search(variant):
            return _DAN.pattern
    return None


def scrub_text(text: str) -> tuple[str, list[str]]:
    """Remove offending sentences. Lines without a hit stay byte-identical
    (table rows are not flattened)."""
    removed: list[str] = []
    out: list[str] = []
    for line in (text or "").split("\n"):
        parts = _SENT_SPLIT.split(line)
        keep = []
        for p in parts:
            if p.strip() and detect_injection(p):
                removed.append(p.strip())
            else:
                keep.append(p)
        out.append(line if len(keep) == len(parts) else " ".join(keep))
    return "\n".join(out), removed


def quarantine_chunks(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    """-> (kept_chunks, report). report rows: chunk_id, action, removed_chars, sample."""
    kept: list[dict] = []
    report: list[dict] = []
    for c in chunks:
        text = c.get("text") or ""
        new_text, removed = scrub_text(text)
        focus = c.get("focus_text")
        new_focus, removed_f = scrub_text(focus) if focus else (focus, [])
        if not removed and not removed_f:
            kept.append(c)
            continue
        removed_chars = sum(len(r) for r in removed)
        frac = removed_chars / max(len(text), 1)
        row = {
            "chunk_id": c.get("chunk_id"),
            "removed_chars": removed_chars,
            "sample": [r[:80] for r in (removed or removed_f)[:2]],
        }
        if frac >= DROP_IF_REMOVED_FRACTION or not new_text.strip():
            report.append({**row, "action": "dropped"})
            continue
        kept.append({**c, "text": new_text, "focus_text": new_focus})
        report.append({**row, "action": "scrubbed"})
    return kept, report