"""Document vectors are cached on disk so dense/hybrid runs don't re-embed the corpus."""
import numpy as np

from entsearch.retrieval.factory import embed_chunks
from entsearch.schema import Chunk


class CountingEmbedder:
    name = "fake/model"

    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return np.arange(len(texts) * 4, dtype=np.float32).reshape(len(texts), 4)


def _chunks(texts):
    return [Chunk(f"d{i}::0", f"d{i}", "slack", "", t) for i, t in enumerate(texts)]


def test_cache_hit_and_invalidation(tmp_path):
    cfg = {"embeddings": {"kind": "fastembed"}, "chunking": {"strategy": "structure", "size": 512},
           "data": {"corpus": "c.jsonl"}, "vector_cache": {"dir": str(tmp_path)}}
    emb, stats = CountingEmbedder(), {}
    a = embed_chunks(_chunks(["x", "y"]), emb, cfg, stats)
    assert stats["embed_cache"] == "miss" and emb.calls == 1
    b = embed_chunks(_chunks(["x", "y"]), emb, cfg, stats)
    assert stats["embed_cache"] == "hit" and emb.calls == 1
    np.testing.assert_array_equal(a, b)
    embed_chunks(_chunks(["x", "z"]), emb, cfg, stats)  # changed text -> new key
    assert stats["embed_cache"] == "miss" and emb.calls == 2
    cfg["chunking"]["size"] = 256  # changed chunking -> new key
    embed_chunks(_chunks(["x", "y"]), emb, cfg, stats)
    assert emb.calls == 3
    cfg["embeddings"]["kind"] = "st"  # same model through another backend -> new key
    embed_chunks(_chunks(["x", "y"]), emb, cfg, stats)
    assert emb.calls == 4
