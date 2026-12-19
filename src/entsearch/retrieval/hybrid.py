from __future__ import annotations

from entsearch.schema import ScoredChunk


class HybridRetriever:
    """Reciprocal Rank Fusion of keyword + dense results. RRF needs no score calibration."""

    def __init__(self, retrievers: list, weights: list[float] | None = None, rrf_k: int = 60, fanout: int = 50):
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.rrf_k, self.fanout = rrf_k, fanout

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        fused: dict[str, float] = {}
        by_id = {}
        for r, w in zip(self.retrievers, self.weights):
            for rank, sc in enumerate(r.search(query, self.fanout, filters)):
                cid = sc.chunk.chunk_id
                by_id[cid] = sc.chunk
                fused[cid] = fused.get(cid, 0.0) + w / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [ScoredChunk(by_id[c], s, "hybrid") for c, s in ranked]
