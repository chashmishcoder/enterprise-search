from __future__ import annotations

import time

from entsearch.schema import ScoredChunk


class CrossEncoderReranker:
    """Re-score the top-N candidates with a cross-encoder, e.g. BAAI/bge-reranker-base or
    cross-encoder/ms-marco-MiniLM-L-6-v2. Measure whether the recall gain is worth the latency."""

    def __init__(self, base, model: str = "BAAI/bge-reranker-base", candidates: int = 50):
        from sentence_transformers import CrossEncoder

        from entsearch.embeddings import torch_device

        self.base, self.model, self.candidates = base, CrossEncoder(model, device=torch_device()), candidates

    last_timings: dict[str, float] = {}

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        t = time.perf_counter()
        cands = self.base.search(query, self.candidates, filters)
        t_search = (time.perf_counter() - t) * 1000
        if not cands:
            self.last_timings = {"search": t_search, "rerank": 0.0}
            return []
        t = time.perf_counter()
        scores = self.model.predict([(query, c.chunk.render()) for c in cands])
        self.last_timings = {"search": t_search, "rerank": (time.perf_counter() - t) * 1000}
        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:k]
        return [ScoredChunk(c.chunk, float(s), "rerank") for c, s in ranked]


class FastEmbedReranker(CrossEncoderReranker):
    """Same idea with fastembed's ONNX cross-encoders (no torch)."""

    def __init__(self, base, model: str = "BAAI/bge-reranker-base", candidates: int = 50):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.base, self.model, self.candidates = base, TextCrossEncoder(model), candidates

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        t = time.perf_counter()
        cands = self.base.search(query, self.candidates, filters)
        t_search = (time.perf_counter() - t) * 1000
        if not cands:
            self.last_timings = {"search": t_search, "rerank": 0.0}
            return []
        t = time.perf_counter()
        scores = list(self.model.rerank(query, [c.chunk.render() for c in cands]))
        self.last_timings = {"search": t_search, "rerank": (time.perf_counter() - t) * 1000}
        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:k]
        return [ScoredChunk(c.chunk, float(s), "rerank") for c, s in ranked]
