from __future__ import annotations

from typing import Protocol

from entsearch.schema import ScoredChunk


class Retriever(Protocol):
    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]: ...


def matches(meta_and_src: dict, filters: dict | None) -> bool:
    """Metadata filter: {"source_type": ["slack","jira"], "channel": "hr"}; list = any-of."""
    if not filters:
        return True
    for key, want in filters.items():
        have = meta_and_src.get(key)
        if isinstance(want, (list, tuple, set)):
            if have not in want:
                return False
        elif have != want:
            return False
    return True
