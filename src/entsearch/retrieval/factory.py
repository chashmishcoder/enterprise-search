from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

import numpy as np

from entsearch.embeddings import build_embedder
from entsearch.retrieval.bm25 import BM25Retriever
from entsearch.retrieval.dense import DenseRetriever, InMemoryVectorStore, QdrantVectorStore
from entsearch.retrieval.hybrid import HybridRetriever
from entsearch.schema import Chunk


def _cache_path(chunks: list[Chunk], cfg: dict, emb_name: str) -> Path:
    """Key: embedder kind/model/doc prefix, chunking strategy/size/overlap, corpus path, chunk count, plus a hash of the
    chunk ids and texts so an edited corpus or chunker never reuses stale vectors."""
    ch = cfg.get("chunking", {})
    h = hashlib.sha1()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.render().encode())
    corpus = Path(cfg.get("data", {}).get("corpus", "corpus")).stem
    ec = cfg.get("embeddings", {})
    prefix = hashlib.sha1(str(ec.get("doc_prefix", "")).encode()).hexdigest()[:6]
    parts = [ec.get("kind", "hash"), emb_name, prefix, ch.get("strategy"), ch.get("size"), ch.get("overlap", 0), corpus, len(chunks), h.hexdigest()[:12]]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", "__".join(str(p) for p in parts))
    return Path(cfg.get("vector_cache", {}).get("dir", "indexes/vectors")) / f"{name}.npy"


def embed_chunks(chunks: list[Chunk], emb, cfg: dict, stats: dict) -> np.ndarray:
    """Embed chunk texts, reusing vectors saved under indexes/ by an earlier run with the same key.
    Off for the hash embedder (cheap) or when `vector_cache: {enabled: false}`."""
    vc = cfg.get("vector_cache", {})
    use = vc.get("enabled", True) and cfg.get("embeddings", {}).get("kind", "hash") != "hash"
    path = _cache_path(chunks, cfg, emb.name) if use else None
    if path is not None and not path.exists() and os.environ.get("ENTSEARCH_REQUIRE_VECTOR_CACHE") == "1":
        # Hosted CPU box: embedding ~200K chunks there would take hours. Copy the vectors built on the GPU.
        raise FileNotFoundError(f"vector cache missing: {path} (run scripts/package_deploy.py on the machine that built it)")
    t = time.perf_counter()
    if path is not None and path.exists():
        vecs = np.load(path)
        stats["embed_cache"] = "hit"
    else:
        vecs = emb.embed_documents([c.render() for c in chunks])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
            stats["embed_cache"] = "miss"
    stats["embed_s"] = round(time.perf_counter() - t, 2)
    return vecs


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
        vecs = embed_chunks(chunks, emb, cfg, stats)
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
    qe = cfg.get("query_expansion") or {}
    if qe.get("enabled"):
        from entsearch.retrieval.expand import MultiQueryRetriever, load_expansions

        exp = load_expansions(qe.get("cache", "data/processed/query_expansions.jsonl"))
        r = MultiQueryRetriever(r, exp, tuple(qe.get("use", ["rewrites", "hyde"])), qe.get("w_original", 1.0),
                                qe.get("w_expansion", 0.5), qe.get("rrf_k", 60), qe.get("fanout", 50),
                                qe.get("live"))
        stats["expansions_cached"] = len(exp)
    rr = cfg.get("rerank") or {}
    if rr.get("enabled"):
        from entsearch.retrieval.rerank import CrossEncoderReranker, FastEmbedReranker

        cls = FastEmbedReranker if rr.get("kind", "fastembed") == "fastembed" else CrossEncoderReranker
        r = cls(r, rr.get("model", "BAAI/bge-reranker-base"), rr.get("candidates", 50), rr.get("max_words"))
    return r, stats
