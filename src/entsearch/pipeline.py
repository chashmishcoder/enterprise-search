"""End-to-end RAG pipeline with per-stage timings (used by both the API and the eval harness)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from entsearch.chunking import chunk_corpus
from entsearch.generation import GeneratorUnavailable, build_generator
from entsearch.ingest import load_corpus
from entsearch.retrieval import build_retriever
from entsearch.schema import Answer, ScoredChunk


@dataclass
class Result:
    answer: Answer | None
    retrieved: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, cfg: dict, with_generator: bool = True):
        self.cfg = cfg
        t = time.perf_counter()
        docs = load_corpus(cfg["data"]["corpus"], cfg["data"].get("source_types"), cfg["data"].get("max_docs"))
        self.docs = {d.doc_id: d for d in docs}
        ch = cfg.get("chunking", {})
        self.chunks = chunk_corpus(docs, ch.get("strategy", "structure"), size=ch.get("size", 512), overlap=ch.get("overlap", 0))
        self.retriever, self.build_stats = build_retriever(self.chunks, cfg)
        self.build_stats.update(n_docs=len(docs), build_s=round(time.perf_counter() - t, 2))
        self.generator = build_generator(cfg.get("generation", {})) if with_generator and cfg.get("generation") else None
        self.k = cfg["retrieval"].get("k", 10)
        self.context_k = cfg.get("generation", {}).get("context_k", 5)

    def retrieve(self, query: str, k: int | None = None, filters: dict | None = None) -> tuple[list[ScoredChunk], float]:
        t = time.perf_counter()
        hits = self.retriever.search(query, k or self.k, filters)
        return hits, (time.perf_counter() - t) * 1000

    def stage_timings(self) -> dict[str, float]:
        """Sub-stages of the last retrieve(): candidate search vs cross-encoder rerank (if any)."""
        return dict(getattr(self.retriever, "last_timings", {}) or {})

    def run(self, query: str, filters: dict | None = None, generate: bool = True,
            retrieved: tuple[list[ScoredChunk], float] | None = None) -> Result:
        """`retrieved` = (hits, retrieval_ms) from an earlier retrieve() call, to skip retrieval."""
        if retrieved is not None:
            hits, t_ret = retrieved
            sub = {}
        else:
            hits, t_ret = self.retrieve(query, filters=filters)
            sub = self.stage_timings()
        # "retrieval" stays the full search time (candidates + rerank) so results tables stay comparable;
        # "search" and "rerank" split it when a reranker is configured.
        res = Result(answer=None, retrieved=hits, timings_ms={"retrieval": t_ret, **sub})
        if generate and self.generator:
            t = time.perf_counter()
            try:
                res.answer, res.usage = self.generator.answer(query, hits[: self.context_k])
            except GeneratorUnavailable as e:  # hosted demo: free LLM quotas used up -> search results only
                res.usage = {"error": str(e)}
            res.timings_ms["generation"] = (time.perf_counter() - t) * 1000
        res.timings_ms["total"] = t_ret + res.timings_ms.get("generation", 0.0)
        return res
