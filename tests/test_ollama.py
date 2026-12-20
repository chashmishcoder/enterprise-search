"""Ollama generator and judge with the HTTP call faked (no server needed)."""
import json

import evals.judge as J
import entsearch.generation.generator as G
from entsearch.schema import Chunk, ScoredChunk


def test_ollama_generator_citations_and_usage(monkeypatch):
    seen = {}

    def fake_chat(base_url, payload, timeout=600):
        seen.update(payload)
        return {"message": {"content": "20 weeks [d::0]. Also 5 days [ghost::3]."},
                "prompt_eval_count": 321, "eval_count": 12, "done_reason": "stop"}

    monkeypatch.setattr(G, "ollama_chat", fake_chat)
    g = G.build_generator({"kind": "ollama", "model": "qwen3.5:9b"})
    ctx = [ScoredChunk(Chunk("d::0", "d", "confluence", "Leave", "Birthing parents get 20 weeks."), 1.0)]
    ans, usage = g.answer("How long?", ctx)
    assert ans.cited_chunk_ids == ["d::0"] and ans.invalid_citations == ["ghost::3"]
    assert "[ghost::3]" not in ans.text
    assert usage["input_tokens"] == 321 and usage["output_tokens"] == 12
    assert seen["options"]["temperature"] == 0 and seen["think"] is False
    assert seen["messages"][0]["role"] == "system" and '<chunk id="d::0"' in seen["messages"][1]["content"]


def test_ollama_generator_refusal(monkeypatch):
    from entsearch.generation.citations import REFUSAL

    monkeypatch.setattr(G, "ollama_chat", lambda *a, **k: {"message": {"content": REFUSAL}})
    ans, _ = G.build_generator({"kind": "ollama"}).answer("q", [])
    assert ans.refused


def test_ollama_judge_structured_output(monkeypatch):
    calls = []

    def fake_chat(base_url, payload, timeout=600):
        calls.append(payload)
        if "facts_present" in json.dumps(payload["format"]):
            body = {"reasoning": "ok", "correct": True, "facts_present": [True, False]}
        else:
            body = {"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}
        return {"message": {"content": json.dumps(body)}}

    monkeypatch.setattr(G, "ollama_chat", fake_chat)
    j = J.build_judge({"kind": "ollama", "model": "granite4.1:8b"})
    c = j.correctness("q", "gold", ["f1", "f2"], "answer")
    assert c["correct"] is True and c["completeness"] == 0.5
    assert j.faithfulness("answer", "<context></context>")["faithfulness"] == 0.5
    assert all(p["model"] == "granite4.1:8b" and p["format"]["type"] == "object" for p in calls)


def test_refusals_scored_by_rule_not_judge():
    from types import SimpleNamespace

    from evals.harness import judge_row

    class Boom:
        def correctness(self, *a):
            raise AssertionError("judge should not be called for refusals")

    q_ans = SimpleNamespace(answerable=True, question="q", gold_answer="g", answer_facts=[])
    q_unans = SimpleNamespace(answerable=False, question="q", gold_answer="g", answer_facts=[])
    r1, r2 = {"answer": "x", "refused": True}, {"answer": "x", "refused": True}
    judge_row(r1, q_ans, Boom())
    judge_row(r2, q_unans, Boom())
    assert r1["correct"] == 0.0 and r2["correct"] == 1.0


def test_judge_agreement_stats():
    from evals.calibrate_judge import agreement_stats

    # judge, key: 2 true pass, 1 true fail, 1 false pass, 0 false fail
    s = agreement_stats([(True, True), (True, True), (False, False), (True, False)])
    assert s["agreement"] == 0.75 and s["fp"] == 1 and s["fn"] == 0
    assert s["false_pass_rate"] == 0.5 and s["false_fail_rate"] == 0.0
    assert abs(s["kappa"] - 0.5) < 1e-9
