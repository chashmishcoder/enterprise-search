"""ClaudeGenerator's parsing and citation enforcement, with the API call faked."""
from types import SimpleNamespace

import pytest

from entsearch.schema import Chunk, ScoredChunk

anthropic = pytest.importorskip("anthropic")


def _resp(text, stop="end_turn"):
    return SimpleNamespace(
        stop_reason=stop,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def test_claude_generator_strips_hallucinated_citations(monkeypatch):
    from entsearch.generation.generator import ClaudeGenerator

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    g = ClaudeGenerator()
    captured = {}

    def fake_create(**kw):
        captured.update(kw)
        return _resp("20 weeks [d::0]. Also 5 days [ghost::3].")

    monkeypatch.setattr(g.client.beta.messages, "create", fake_create)
    ctx = [ScoredChunk(Chunk("d::0", "d", "confluence", "Leave", "Birthing parents get 20 weeks."), 1.0)]
    ans, usage = g.answer("How long?", ctx)
    assert ans.cited_chunk_ids == ["d::0"] and ans.invalid_citations == ["ghost::3"]
    assert "[ghost::3]" not in ans.text
    assert usage["input_tokens"] == 100
    assert '<chunk id="d::0"' in captured["messages"][0]["content"]


def test_claude_generator_refusal_stop_reason(monkeypatch):
    from entsearch.generation.generator import ClaudeGenerator

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    g = ClaudeGenerator()
    monkeypatch.setattr(g.client.beta.messages, "create", lambda **kw: _resp("", stop="refusal"))
    ans, _ = g.answer("q", [])
    assert ans.refused
