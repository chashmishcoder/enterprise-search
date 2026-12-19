"""Embedding models behind one interface so the harness can swap them.

- hash:   deterministic hashed bag-of-words. No downloads, for tests and smoke runs only.
- fastembed: ONNX versions of BGE/E5 etc. (pip install fastembed), fast on CPU
- st:     any sentence-transformers model, e.g. BAAI/bge-small-en-v1.5, intfloat/e5-base-v2
- voyage: API embeddings (voyage-3.5 etc.), to compare quality vs cost vs latency
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.name, self.dim = f"hash-{dim}", dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.stack([self._one(t) for t in texts])) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(self._one(text))


def torch_device() -> str:
    """cuda when a GPU is usable, else cpu. Override with ENTSEARCH_DEVICE=cpu|cuda."""
    import os

    if os.environ.get("ENTSEARCH_DEVICE"):
        return os.environ["ENTSEARCH_DEVICE"]
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class SentenceTransformerEmbedder:
    """BGE/E5 need instruction prefixes; set them in config (see configs/)."""

    def __init__(self, model: str, query_prefix: str = "", doc_prefix: str = "", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=torch_device())
        self.name = model
        self.dim = self.model.get_sentence_embedding_dimension()
        self.qp, self.dp, self.bs = query_prefix, doc_prefix, batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.dp + t for t in texts], batch_size=self.bs, normalize_embeddings=True,
            show_progress_bar=len(texts) > 1000,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(self.qp + text, normalize_embeddings=True)


class FastEmbedEmbedder:
    """ONNX runtime models via fastembed: no torch, quick to install, good on CPU.
    query_embed/passage_embed add the model's instruction prefixes (e.g. for BGE/E5)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, threads: int | None = None):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model, threads=threads)
        self.name, self.bs = model, batch_size
        self.dim = len(next(iter(self.model.query_embed(["probe"]))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(list(self.model.passage_embed(texts, batch_size=self.bs)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(np.asarray(next(iter(self.model.query_embed([text]))), dtype=np.float32))


class VoyageEmbedder:
    def __init__(self, model: str = "voyage-3.5", batch_size: int = 128):
        import voyageai

        self.client = voyageai.Client()
        self.name, self.bs = model, batch_size
        self.dim = 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.bs):
            r = self.client.embed(texts[i : i + self.bs], model=self.name, input_type="document")
            out.extend(r.embeddings)
        arr = _l2(np.asarray(out, dtype=np.float32))
        self.dim = arr.shape[1]
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        r = self.client.embed([text], model=self.name, input_type="query")
        return _l2(np.asarray(r.embeddings[0], dtype=np.float32))


def build_embedder(cfg: dict) -> Embedder:
    kind = cfg.get("kind", "hash")
    if kind == "hash":
        return HashEmbedder(cfg.get("dim", 512))
    if kind == "st":
        return SentenceTransformerEmbedder(
            cfg["model"], cfg.get("query_prefix", ""), cfg.get("doc_prefix", ""), cfg.get("batch_size", 64)
        )
    if kind == "fastembed":
        return FastEmbedEmbedder(cfg.get("model", "BAAI/bge-small-en-v1.5"), cfg.get("batch_size", 64), cfg.get("threads"))
    if kind == "voyage":
        return VoyageEmbedder(cfg.get("model", "voyage-3.5"))
    raise ValueError(f"unknown embedder kind: {kind}")
