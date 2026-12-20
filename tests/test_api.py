"""API on the offline sample config (hash embedder, extractive generator): no GPU, no LLM."""
import importlib
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    log = tmp_path_factory.mktemp("logs") / "queries.jsonl"
    os.environ["ENTSEARCH_CONFIG"] = "configs/sample.yaml"
    os.environ["ENTSEARCH_QUERY_LOG"] = str(log)
    import app.api as api

    api = importlib.reload(api)
    from fastapi.testclient import TestClient

    c = TestClient(api.app)
    c.log_path = log
    return c


def test_health_lists_sources(client):
    h = client.get("/health").json()
    assert h["ok"] and h["config"] == "sample" and set(h["source_types"]) >= {"confluence", "slack"}


def test_search_returns_answer_citations_and_stage_timings(client):
    d = client.post("/search", json={"query": "How many weeks of parental leave do birthing parents get?"}).json()
    assert d["answer"] and not d["no_results"]
    assert d["results"] and {"chunk_id", "title", "source_type", "snippet", "author", "created_at"} <= set(d["results"][0])
    assert {"retrieval", "total"} <= set(d["timings_ms"])
    for c in d["citations"]:
        assert c["chunk_id"] in {r["chunk_id"] for r in d["results"]}


def test_source_filter_and_empty_query(client):
    d = client.post("/search", json={"query": "parental leave", "source_types": ["slack"]}).json()
    assert all(r["source_type"] == "slack" for r in d["results"])
    assert client.post("/search", json={"query": "   "}).status_code == 400


def test_queries_are_logged_and_latency_reported(client):
    lines = [json.loads(l) for l in client.log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) >= 2 and {"ts", "timings_ms", "n_citations", "refused"} <= set(lines[0])
    m = client.get("/metrics/latency").json()
    assert m["n"] == len(lines)
    assert {"p50", "p95", "p99"} <= set(m["stages"]["retrieval"]) and m["stages"]["total"]["p95"] >= m["stages"]["total"]["p50"]


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "/metrics/latency" in r.text


def test_rerank_timings_split():
    from entsearch.retrieval.rerank import CrossEncoderReranker
    from entsearch.schema import Chunk, ScoredChunk

    class Base:
        def search(self, q, k, filters=None):
            return [ScoredChunk(Chunk(f"d{i}::0", f"d{i}", "slack", "", "t"), 1.0) for i in range(3)]

    class Model:
        def predict(self, pairs):
            return [0.1, 0.9, 0.5]

    r = CrossEncoderReranker.__new__(CrossEncoderReranker)
    r.base, r.model, r.candidates = Base(), Model(), 3
    hits = r.search("q", 2)
    assert [h.chunk.doc_id for h in hits] == ["d1", "d2"]
    assert set(r.last_timings) == {"search", "rerank"}
