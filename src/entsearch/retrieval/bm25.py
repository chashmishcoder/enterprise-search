"""Okapi BM25, dependency-free. Fine up to ~1M chunks in memory; use OpenSearch/Tantivy beyond."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from entsearch.retrieval.base import matches
from entsearch.schema import Chunk, ScoredChunk

_STOP = set("a an and are as at be by for from has have how i in is it of on or our that the this to was we what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOP]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lens = []
        for i, c in enumerate(chunks):
            toks = tokenize(c.render())
            self.lens.append(len(toks))
            for t, f in Counter(toks).items():
                self.postings[t].append((i, f))
        self.N = len(chunks)
        self.avgdl = (sum(self.lens) / self.N) if self.N else 0.0

    def _idf(self, t: str) -> float:
        n = len(self.postings.get(t, ()))
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self._idf(t)
            for i, f in self.postings.get(t, ()):
                denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                scores[i] += idf * f * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for i, s in ranked:
            c = self.chunks[i]
            if matches({**c.metadata, "source_type": c.source_type}, filters):
                out.append(ScoredChunk(c, s, "bm25"))
                if len(out) >= k:
                    break
        return out
