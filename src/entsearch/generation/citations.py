"""Citation parsing and enforcement: every [chunk_id] the model cites must be in its context."""
from __future__ import annotations

import re

from entsearch.schema import Answer

REFUSAL = "I couldn't find this in the available documents."
_CITE = re.compile(r"\[([A-Za-z0-9_\-.:]+::\d+)\]")


def parse_citations(text: str) -> list[str]:
    seen, out = set(), []
    for cid in _CITE.findall(text):
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def is_refusal(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith(REFUSAL.lower()[:30]) or t.startswith("i don't know") or t.startswith("i do not know")


def validate_answer(text: str, context_chunk_ids: list[str]) -> Answer:
    cited = parse_citations(text)
    allowed = set(context_chunk_ids)
    invalid = [c for c in cited if c not in allowed]
    refused = is_refusal(text)
    return Answer(
        text=text.strip(),
        cited_chunk_ids=[c for c in cited if c in allowed],
        refused=refused,
        invalid_citations=invalid,
        raw=text,
    )


def strip_invalid(answer: Answer) -> Answer:
    """Enforcement policy: remove hallucinated citation markers before showing the user."""
    text = answer.text
    for c in answer.invalid_citations:
        text = text.replace(f"[{c}]", "")
    answer.text = text
    return answer
