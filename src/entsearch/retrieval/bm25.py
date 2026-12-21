"""Okapi BM25, numpy only. Fine up to a few million chunks in memory; use OpenSearch/Tantivy beyond.

The inverted index is stored as flat arrays (CSR: one int32 chunk-id array and one uint16 term-frequency
array, sliced per term) instead of a dict of Python lists of tuples. Same scores as the dict version,
~8x less memory (each Python (doc, tf) tuple cost ~100 bytes vs 6 bytes here) and faster scoring,
which matters on a 4 GB VM where the old index got swapped out.
"""
from __future__ import annotations

import math
import re
from array import array
from collections import Counter

import numpy as np

from entsearch.retrieval.base import matches
from entsearch.schema import Chunk, ScoredChunk

_STOP = set("a an and are as at be by for from has have how i in is it of on or our that the this to was we what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOP]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.vocab: dict[str, int] = {}
        term_ids, doc_ids, tfs = array("i"), array("i"), array("H")
        lens = np.zeros(len(chunks), dtype=np.float64)
        for i, c in enumerate(chunks):
            toks = tokenize(c.render())
            lens[i] = len(toks)
            for t, f in Counter(toks).items():
                term_ids.append(self.vocab.setdefault(t, len(self.vocab)))
                doc_ids.append(i)
                tfs.append(min(f, 65535))
        t_arr = np.frombuffer(term_ids, dtype=np.int32)
        order = np.argsort(t_arr, kind="stable")  # group by term, keep chunk order inside a term
        self.doc_ids = np.frombuffer(doc_ids, dtype=np.int32)[order].copy()
        self.tfs = np.frombuffer(tfs, dtype=np.uint16)[order].copy()
        self.indptr = np.zeros(len(self.vocab) + 1, dtype=np.int64)
        np.cumsum(np.bincount(t_arr, minlength=len(self.vocab)), out=self.indptr[1:])
        del term_ids, doc_ids, tfs, t_arr, order
        self.lens = lens
        self.N = len(chunks)
        self.avgdl = float(lens.sum() / self.N) if self.N else 0.0
        # per-chunk length normalisation, computed once: k1 * (1 - b + b * len / avgdl)
        self._norm = self.k1 * (1 - self.b + self.b * self.lens / (self.avgdl or 1))

    def _postings(self, t: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.vocab.get(t)
        if j is None:
            return self.doc_ids[:0], self.tfs[:0]
        lo, hi = self.indptr[j], self.indptr[j + 1]
        return self.doc_ids[lo:hi], self.tfs[lo:hi]

    def _idf(self, t: str) -> float:
        n = len(self._postings(t)[0])
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """(chunk indices that match any query term, their BM25 scores)."""
        scores = np.zeros(self.N, dtype=np.float64)
        hit = np.zeros(self.N, dtype=bool)
        for t in set(tokenize(query)):
            ids, f = self._postings(t)
            if not len(ids):
                continue
            f = f.astype(np.float64)
            scores[ids] += self._idf(t) * f * (self.k1 + 1) / (f + self._norm[ids])  # ids are unique per term
            hit[ids] = True
        idx = np.flatnonzero(hit)
        return idx, scores[idx]

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        idx, s = self.scores(query)
        if not len(idx):
            return []
        if not filters and len(idx) > 4 * k:  # only the top k matter: partial sort
            top = np.argpartition(-s, k)[:k]
            idx, s = idx[top], s[top]
        order = np.lexsort((idx, -s))  # score descending, ties by chunk order (deterministic)
        out = []
        for j in order:
            c = self.chunks[idx[j]]
            if matches({**c.metadata, "source_type": c.source_type}, filters):
                out.append(ScoredChunk(c, float(s[j]), "bm25"))
                if len(out) >= k:
                    break
        return out
