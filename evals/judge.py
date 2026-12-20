"""LLM-as-judge for the metrics that need semantics:

- correctness:   is the answer broadly consistent with the gold answer? (binary)
- completeness:  fraction of gold atomic facts the answer states or implies
- faithfulness:  fraction of the answer's claims supported by the cited/retrieved context

Uses structured outputs so the judge always returns valid JSON. Validate the judge itself:
hand-label ~30 answers and check agreement before trusting these numbers.
"""
from __future__ import annotations

import json

JUDGE_SYSTEM = "You are a strict evaluator of answers from an enterprise search assistant. Judge only what is asked."

CORRECTNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "correct": {"type": "boolean"},
        "facts_present": {"type": "array", "items": {"type": "boolean"}},
    },
    "required": ["reasoning", "correct", "facts_present"],
    "additionalProperties": False,
}

FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


class _JudgeBase:
    """Prompts and scoring; subclasses implement _call(prompt, schema) -> dict."""

    def _call(self, prompt: str, schema: dict) -> dict:
        raise NotImplementedError

    def correctness(self, question: str, gold: str, facts: list[str], answer: str) -> dict:
        facts_txt = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts)) or "(none)"
        prompt = (
            f"Question: {question}\n\nGold answer: {gold}\n\nGold facts:\n{facts_txt}\n\n"
            f"Candidate answer: {answer}\n\n"
            "correct = true if the candidate is broadly consistent with the gold answer and does not "
            "contradict it. If the gold answer says the information is not available, correct = true "
            "only if the candidate also says it cannot find it.\n"
            "correct = false if the candidate says it cannot find the answer or that the documents do "
            "not specify it while the gold answer gives it, if it gives a different fix, cause, value or "
            "procedure than the gold answer, or if it misses the gold answer's main point.\n"
            "facts_present: one boolean per gold fact, in order, true if the candidate states or "
            "clearly implies it."
        )
        out = self._call(prompt, CORRECTNESS_SCHEMA)
        fp = out.get("facts_present", [])[: len(facts)]
        out["completeness"] = (sum(fp) / len(facts)) if facts else (1.0 if out["correct"] else 0.0)
        return out

    def faithfulness(self, answer: str, context: str) -> dict:
        prompt = (
            f"{context}\n\nAnswer to check:\n{answer}\n\n"
            "Split the answer into atomic factual claims (ignore citation markers). For each claim, "
            "supported = true only if the context above states it."
        )
        out = self._call(prompt, FAITHFULNESS_SCHEMA)
        claims = out.get("claims", [])
        out["faithfulness"] = (sum(c["supported"] for c in claims) / len(claims)) if claims else 1.0
        return out


class LLMJudge(_JudgeBase):
    """Claude as judge (structured outputs)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def _call(self, prompt: str, schema: dict) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("judge refused")
        return json.loads(next(b.text for b in resp.content if b.type == "text"))


class OllamaJudge(_JudgeBase):
    """Local open-weight judge via Ollama structured output ("format": JSON schema). Use a
    different model family than the generator to limit self-preference. A small local judge is
    much weaker than a frontier model: spot-check its verdicts by hand."""

    def __init__(self, model: str = "granite4.1:8b", base_url: str = "http://localhost:11434", num_ctx: int = 8192,
                 max_tokens: int = 1500):
        # max_tokens caps runaway JSON (small models can loop on structured output); a cut-off
        # reply fails to parse and is counted as a judge error instead of hanging the run.
        self.model, self.base_url, self.num_ctx, self.max_tokens = model, base_url, num_ctx, max_tokens

    def _call(self, prompt: str, schema: dict) -> dict:
        from entsearch.generation.generator import ollama_chat

        out = ollama_chat(self.base_url, {
            "model": self.model,
            "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
            "format": schema,
            "think": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }, timeout=300)
        return json.loads((out.get("message") or {}).get("content", ""))


def build_judge(cfg: dict):
    kind = cfg.get("kind", "anthropic")
    if kind == "anthropic":
        return LLMJudge(cfg.get("model", "claude-opus-5-5"), cfg.get("effort", "low"))
    if kind == "ollama":
        return OllamaJudge(cfg.get("model", "granite4.1:8b"), cfg.get("base_url", "http://localhost:11434"),
                           cfg.get("num_ctx", 8192), cfg.get("max_tokens", 1500))
    raise ValueError(f"unknown judge kind {kind}")
