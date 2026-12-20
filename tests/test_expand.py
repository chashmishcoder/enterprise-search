"""Query expansion: weighted RRF over original + expansions, cache fallback, LLM output parsing."""
import json

import entsearch.generation.generator as G
from entsearch.retrieval.expand import MultiQueryRetriever, generate_expansions
from entsearch.schema import Chunk, ScoredChunk


def _c(i):
    return Chunk(f"d{i}::0", f"d{i}", "slack", "", f"text {i}")


class FakeBase:
    """Returns a fixed ranked list per query."""
    lists = {"orig": [1, 2, 3], "rw1": [4, 1], "hyde text": [4, 5]}

    def __init__(self):
        self.seen = []

    def search(self, q, k=10, filters=None):
        self.seen.append(q)
        return [ScoredChunk(_c(i), 1.0) for i in self.lists.get(q, [])][:k]


def test_multiquery_fuses_and_keeps_original_first():
    base = FakeBase()
    r = MultiQueryRetriever(base, {"orig": {"rewrites": ["rw1"], "hyde": "hyde text"}}, w_original=1.0, w_expansion=0.5)
    ids = [h.chunk.doc_id for h in r.search("orig", k=5)]
    assert base.seen == ["orig", "rw1", "hyde text"]
    assert ids[0] == "d1"           # rank 1 in original + rank 2 in a rewrite
    assert set(ids) == {"d1", "d2", "d3", "d4", "d5"}
    assert ids.index("d4") < ids.index("d3")  # found by two expansions


def test_multiquery_variants_and_cache_miss():
    base = FakeBase()
    exp = {"orig": {"rewrites": ["rw1"], "hyde": "hyde text"}}
    MultiQueryRetriever(base, exp, use=("hyde",)).search("orig")
    assert base.seen == ["orig", "hyde text"]
    base.seen.clear()
    MultiQueryRetriever(base, exp, use=("rewrites",)).search("unknown question")
    assert base.seen == ["unknown question"]  # not cached, no live LLM -> original only


def test_generate_expansions_parses_schema_output(monkeypatch):
    def fake_chat(base_url, payload, timeout=600):
        assert payload["format"]["required"] == ["rewrites", "hyde"] and payload["think"] is False
        return {"message": {"content": json.dumps({"rewrites": [" a ", "", "b", "c", "d"], "hyde": "p"})}}

    monkeypatch.setattr(G, "ollama_chat", fake_chat)
    e = generate_expansions("q?", n=3)
    assert e["rewrites"] == ["a", "b", "c"] and e["hyde"] == "p"
