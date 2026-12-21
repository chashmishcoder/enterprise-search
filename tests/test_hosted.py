"""Hosted-demo pieces: OpenAI-compatible generator, provider fallback, answer cache, rate limit, latency log."""
import importlib
import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from entsearch.generation import GeneratorUnavailable, build_generator
from entsearch.generation import generator as gen_mod
from entsearch.schema import Chunk, ScoredChunk

CHUNKS = [ScoredChunk(Chunk("doc1::0", "doc1", "slack", "Leave", "Parental leave is 16 weeks."), 1.0)]


def _openai(name="p", key_env="TEST_KEY", model="m"):
    return {"kind": "openai", "name": name, "base_url": "https://example.invalid/v1", "api_key_env": key_env,
            "model": model}


def _http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("u", code, "err", headers, io.BytesIO(b""))


def test_openai_compat_parses_answer_and_usage(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen.update(url=url, payload=payload, headers=headers)
        return {"choices": [{"message": {"content": "16 weeks [doc1::0] [bogus::9]"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5}}

    monkeypatch.setattr(gen_mod, "_post_json", fake_post)
    g = build_generator({**_openai(), "extra": {"reasoning_effort": "low"}})
    ans, usage = g.answer("How long is parental leave?", CHUNKS)
    assert seen["url"] == "https://example.invalid/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k" and seen["payload"]["reasoning_effort"] == "low"
    assert ans.cited_chunk_ids == ["doc1::0"] and "bogus" not in ans.text
    assert usage["provider"] == "p" and usage["input_tokens"] == 50


def test_model_env_overrides_model(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    monkeypatch.setenv("TEST_MODEL", "other")
    assert build_generator({**_openai(), "model_env": "TEST_MODEL"}).model == "other"


def test_fallback_skips_missing_keys_and_rests_after_429(monkeypatch):
    monkeypatch.setenv("KEY_A", "a")
    monkeypatch.setenv("KEY_B", "b")
    monkeypatch.delenv("KEY_NONE", raising=False)
    calls = []

    def fake_post(url, payload, headers, timeout):
        calls.append(payload["model"])
        if payload["model"] == "a":
            raise _http_error(429, "120")
        return {"choices": [{"message": {"content": "16 weeks [doc1::0]"}}]}

    monkeypatch.setattr(gen_mod, "_post_json", fake_post)
    g = build_generator({"kind": "fallback", "providers": [
        _openai("none", "KEY_NONE", "x"), _openai("a", "KEY_A", "a"), _openai("b", "KEY_B", "b")]})
    _, usage = g.answer("q", CHUNKS)
    assert usage["provider"] == "b" and usage["fallbacks"] == 1 and calls == ["a", "b"]
    g.answer("q", CHUNKS)  # provider a is resting after its 429: not called again
    assert calls == ["a", "b", "b"]


def test_fallback_raises_when_all_fail(monkeypatch):
    monkeypatch.setenv("KEY_A", "a")

    def fake_post(*a, **k):
        raise _http_error(503)

    monkeypatch.setattr(gen_mod, "_post_json", fake_post)
    g = build_generator({"kind": "fallback", "providers": [_openai("a", "KEY_A", "a")]})
    with pytest.raises(GeneratorUnavailable):
        g.answer("q", CHUNKS)


pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTSEARCH_CONFIG", "configs/sample.yaml")
    monkeypatch.setenv("ENTSEARCH_QUERY_LOG", str(tmp_path / "q.jsonl"))
    monkeypatch.setenv("ENTSEARCH_RATE_PER_MIN", "2")
    monkeypatch.setenv("ENTSEARCH_CACHE_TTL_S", "3600")
    import app.api as mod

    mod = importlib.reload(mod)
    from fastapi.testclient import TestClient

    return mod, TestClient(mod.app)


def _log(mod):
    return [json.loads(l) for l in mod.LOG.read_text(encoding="utf-8").splitlines()]


def test_cache_rate_limit_and_log_fields(api):
    mod, c = api
    q = "How many weeks of parental leave do birthing parents get?"
    first = c.post("/search", json={"query": q}).json()
    again = c.post("/search", json={"query": "  how many weeks of parental LEAVE do birthing parents get? "}).json()
    assert first["answer_status"] == "ok" and again["answer_status"] == "cached" and again["answer"] == first["answer"]
    c.post("/search", json={"query": "Who approves expense reports?"})
    limited = c.post("/search", json={"query": "What is the on-call rotation?"}).json()
    assert limited["answer_status"] == "rate_limited" and limited["answer"] is None and limited["results"]
    rows = _log(mod)
    assert [r["answer_status"] for r in rows] == ["ok", "cached", "ok", "rate_limited"]
    assert all({"queue", "retrieval", "server"} <= set(r["timings_ms"]) for r in rows)
    assert "query" not in rows[0]  # query text is not logged by default


def test_load_test_traffic_excluded_and_windows(api):
    _, c = api
    c.post("/search", json={"query": "parental leave"})
    c.post("/search", json={"query": "parental leave policy"}, headers={"X-Load-Test": "1"})
    assert c.get("/metrics/latency").json()["n"] == 1
    m = c.get("/metrics/latency?synthetic=true&window=24h").json()
    assert m["n"] == 2 and {"p50", "p95", "p99"} <= set(m["stages"]["server"]) and m["series"]
    assert c.get("/metrics/latency?window=2y").status_code == 400


def test_errors_are_logged(api, monkeypatch):
    mod, c = api

    def boom(*a, **k):
        raise RuntimeError("index gone")

    monkeypatch.setattr(mod.pipe, "retrieve", boom)
    c2 = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(mod.app, raise_server_exceptions=False)
    assert c2.post("/search", json={"query": "parental leave"}).status_code == 500
    row = _log(mod)[-1]
    assert row["status"] == "error" and row["error"] == "RuntimeError"
    assert c.get("/metrics/latency").json()["error_rate"] == 1.0


def test_window_filter_drops_old_rows(tmp_path):
    from app.latency import latency_stats

    now = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    log = tmp_path / "q.jsonl"
    rows = [{"ts": (now - timedelta(hours=h)).isoformat(), "status": "ok", "timings_ms": {"server": 100.0 * (h + 1)}}
            for h in (0, 2, 30)]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n{broken", encoding="utf-8")
    assert latency_stats(log, "24h", now=now)["n"] == 2
    assert latency_stats(log, "all", now=now)["stages"]["server"]["p50"] == 300.0


def test_compact_bm25_matches_reference_scores():
    """The CSR BM25 index must score exactly like the textbook dict-of-postings version."""
    import math
    import random
    from collections import Counter, defaultdict

    from entsearch.retrieval.bm25 import BM25Retriever, tokenize

    rnd = random.Random(3)
    vocab = [f"term{i}" for i in range(40)]
    chunks = [Chunk(f"d{i}::0", f"d{i}", rnd.choice(["slack", "jira"]), f"title {i}",
                    " ".join(rnd.choices(vocab, k=rnd.randint(3, 30)))) for i in range(300)]
    r = BM25Retriever(chunks)
    post, lens = defaultdict(list), []
    for i, c in enumerate(chunks):
        toks = tokenize(c.render())
        lens.append(len(toks))
        for t, f in Counter(toks).items():
            post[t].append((i, f))
    avgdl, n, k1, b = sum(lens) / len(lens), len(chunks), 1.5, 0.75
    for q in ["term1 term7", "term3 title 12", "nothing here", "term39 term0 term5 term5"]:
        ref = defaultdict(float)
        for t in set(tokenize(q)):
            idf = math.log(1 + (n - len(post[t]) + 0.5) / (len(post[t]) + 0.5))
            for i, f in post[t]:
                ref[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[i] / avgdl))
        idx, s = r.scores(q)
        assert dict(zip(idx.tolist(), s.tolist())) == pytest.approx(dict(ref))
        hits = r.search(q, 10)
        assert [h.score for h in hits] == sorted(ref.values(), reverse=True)[:10]
        jira = r.search(q, 5, {"source_type": ["jira"]})
        assert all(h.chunk.source_type == "jira" for h in jira)


def test_reranker_max_words_truncates_passages():
    from entsearch.retrieval.rerank import CrossEncoderReranker

    seen = []

    class Base:
        def search(self, q, k, filters=None):
            return [ScoredChunk(Chunk("d::0", "d", "slack", "T", "one two three four five"), 1.0)]

    class Model:
        def predict(self, pairs):
            seen.extend(p[1] for p in pairs)
            return [0.5]

    r = CrossEncoderReranker.__new__(CrossEncoderReranker)
    r.base, r.model, r.candidates, r.max_words = Base(), Model(), 5, 3
    r.search("q", 1)
    assert seen == ["T one two"]


def test_fullwidth_citations_are_normalized():
    from entsearch.generation.citations import validate_answer

    a = validate_answer("Priya approves it \u3010doc1::0\u3011 and \u3010 doc2::3 \u3011.", ["doc1::0", "doc2::3"])
    assert a.cited_chunk_ids == ["doc1::0", "doc2::3"] and "[doc1::0]" in a.text
    b = validate_answer("Yes \u3010doc1::0\u2020L1-L3\u3011.", ["doc1::0"])
    assert b.cited_chunk_ids == ["doc1::0"] and b.text == "Yes [doc1::0]."


def test_requests_send_a_user_agent(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        return Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    gen_mod._post_json("https://example.invalid", {}, {}, 5)
    assert seen["ua"].startswith("entsearch/")
