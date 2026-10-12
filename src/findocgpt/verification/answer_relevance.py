"""Answer scope/relevance gate. Compares the question against what the
retrieved evidence actually covers, so silent scope substitution gets
flagged without hardcoded rules."""
from __future__ import annotations

import json
import logging
import re
from typing import Callable

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You judge scope fit for financial QA.
Given a QUESTION, an EVIDENCE_SCOPE (what the retrieved sources actually cover)
and an ANSWER, respond with ONLY JSON:
{"relevant": true | false, "scope_mismatch": "<one sentence, or empty string>"}

Rules:
- scope_mismatch: the QUESTION asks for a scope (period, granularity, entity,
  segment) that the EVIDENCE_SCOPE does not cover, and the ANSWER does not say
  it is substituting. Otherwise empty string.
- relevant=false only if the ANSWER is about a clearly different topic.
  A silent scope substitution sets scope_mismatch but can still be relevant.
- If the ANSWER says "Not found in the provided filings": relevant=true, scope_mismatch="".
- Do not judge whether numbers are correct.
"""


def check_answer_relevance(
    query: str,
    answer: str,
    call_llm: Callable[[str, str], str],
    evidence_scope: str = "",
) -> tuple[bool, str]:
    """Returns (is_relevant, scope_mismatch). Fails open, but logs it."""
    if not answer or "Not found in the provided filings" in answer:
        return True, ""

    scope = evidence_scope or "not provided"
    user_prompt = (
        f'QUESTION:\n"""{query}"""\n\n'
        f'EVIDENCE_SCOPE:\n"""{scope}"""\n\n'
        f'ANSWER:\n"""{answer}"""'
    )
    try:
        raw = call_llm(_SYSTEM_PROMPT, user_prompt)
        cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        data = json.loads(cleaned)
        return data["relevant"] is True, str(data.get("scope_mismatch", "")).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("relevance gate failed open: %r", exc)
        return True, ""