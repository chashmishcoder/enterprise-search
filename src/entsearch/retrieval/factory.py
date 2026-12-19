from __future__ import annotations

import time

from entsearch.embeddings import build_embedder
from entsearch.retrieval.bm25 import BM25Retriever
from entsearch.retrieval.dense import DenseRetriever, InMemoryVectorStore, QdrantVectorStore
from entsearch.retrieval.hybrid import HybridRetriever
from entsearch.schema import Chunk


def build_retriever(chunks: list[Chunk], cfg: dict) -> tuple[object, dict]:
    """Build a retriever from the `retrieval` + `embeddings` config. Returns (retriever, build_stats)."""
    mode = cfg["retrieval"]["mode"]  # bm25 | dense | hybrid
    stats: dict = {"n_chunks": len(chunks)}
    bm25 = dense = None
    if mode in ("bm25", "hybrid"):
        t = time.perf_counter()
        bm25 = BM25Retriever(chunks)
        stats["bm25_index_s"] = round(time.perf_counter() - t, 2)
    if mode in ("dense", "hybrid"):
        emb = build_embedder(cfg.get("embeddings", {}))
        t = time.perf_counter()
        vecs = emb.embed_documents([c.render() for c in chunks])
        stats["embed_s"] = round(time.perf_counter() - t, 2)
        store_kind = cfg.get("vector_store", {}).get("kind", "memory")
        store = (QdrantVectorStore(chunks, vecs, url=cfg["vector_store"].get("url"))
                 if store_kind == "qdrant" else InMemoryVectorStore(chunks, vecs))
        dense = DenseRetriever(store, emb)
    if mode == "bm25":
        r = bm25
    elif mode == "dense":
        r = dense
    elif mode == "hybrid":
        rc = cfg["retrieval"]
        r = HybridRetriever([bm25, dense], rc.get("weights"), rc.get("rrf_k", 60), rc.get("fanout", 50))
    else:
        raise ValueError(f"unknown retrieval mode {mode}")
    rr = cfg.get("rerank") or {}
    if rr.get("enabled"):
        from entsearch.retrieval.rerank import CrossEncoderReranker, FastEmbedReranker

        cls = FastEmbedReranker if rr.get("kind", "fastembed") == "fastembed" else CrossEncoderReranker
        r = cls(r, rr.get("model", "BAAI/bge-reranker-base"), rr.get("candidates", 50))
    return r, stats
