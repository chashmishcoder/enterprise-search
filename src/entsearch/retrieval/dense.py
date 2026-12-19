from __future__ import annotations

import numpy as np

from entsearch.embeddings import Embedder
from entsearch.retrieval.base import matches
from entsearch.schema import Chunk, ScoredChunk


class InMemoryVectorStore:
    """Exact cosine search with numpy (flat index). Swap for Qdrant/pgvector (HNSW) at scale."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks, self.vectors = chunks, vectors.astype(np.float32)

    def query(self, qvec: np.ndarray, k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
        if not len(self.chunks):
            return []
        sims = self.vectors @ qvec
        if filters:
            mask = np.array([matches({**c.metadata, "source_type": c.source_type}, filters) for c in self.chunks])
            sims = np.where(mask, sims, -np.inf)
        top = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top if np.isfinite(sims[i])]


class QdrantVectorStore:
    """Qdrant backend: HNSW index + payload filtering. `pip install -e .[qdrant]`."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, collection: str = "entsearch",
                 url: str | None = None):
        from qdrant_client import QdrantClient, models

        self.m = models
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.collection, self.chunks = collection, {c.chunk_id: c for c in chunks}
        self.client.recreate_collection(
            collection, vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        )
        self.client.upload_collection(
            collection, vectors=vectors.tolist(),
            payload=[{"chunk_id": c.chunk_id, "source_type": c.source_type, **{k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float))}} for c in chunks],
            ids=list(range(len(chunks))),
        )

    def query(self, qvec: np.ndarray, k: int, filters: dict | None = None):
        flt = None
        if filters:
            must = []
            for key, want in filters.items():
                vals = list(want) if isinstance(want, (list, tuple, set)) else [want]
                must.append(self.m.FieldCondition(key=key, match=self.m.MatchAny(any=vals)))
            flt = self.m.Filter(must=must)
        hits = self.client.query_points(self.collection, query=qvec.tolist(), limit=k, query_filter=flt).points
        return [(self.chunks[h.payload["chunk_id"]], float(h.score)) for h in hits]


class DenseRetriever:
    def __init__(self, store, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        q = self.embedder.embed_query(query)
        return [ScoredChunk(c, s, "dense") for c, s in self.store.query(q, k, filters)]
