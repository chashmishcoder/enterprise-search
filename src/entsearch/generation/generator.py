"""Answer generators.

- claude:     Claude with grounded prompt + inline [chunk_id] citations, validated in code.
- extractive: no-LLM baseline (returns the best-matching sentences from the top chunk, or
              refuses below a score threshold). Lets the whole harness run offline and gives a
              floor every LLM config has to beat.
"""
from __future__ import annotations

import re

from entsearch.generation.citations import REFUSAL, strip_invalid, validate_answer
from entsearch.generation.prompts import SYSTEM, user_prompt
from entsearch.retrieval.bm25 import tokenize
from entsearch.schema import Answer, ScoredChunk


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, min_overlap: float = 0.3, max_sentences: int = 2):
        self.min_overlap, self.max_sentences = min_overlap, max_sentences

    def answer(self, question: str, chunks: list[ScoredChunk]) -> tuple[Answer, dict]:
        q = set(tokenize(question))
        best: list[tuple[float, str, str]] = []
        for sc in chunks[:3]:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", sc.chunk.text):
                toks = set(tokenize(sent))
                if toks and q:
                    best.append((len(q & toks) / len(q), sent.strip(), sc.chunk.chunk_id))
        best.sort(key=lambda x: -x[0])
        if not best or best[0][0] < self.min_overlap:
            text = REFUSAL
        else:
            text = " ".join(f"{s} [{cid}]" for _, s, cid in best[: self.max_sentences])
        return validate_answer(text, [c.chunk.chunk_id for c in chunks]), {"input_tokens": 0, "output_tokens": 0}


class ClaudeGenerator:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 4000):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.name = f"{model}@{effort}"

    def answer(self, question: str, chunks: list[ScoredChunk]) -> tuple[Answer, dict]:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM,
            messages=[{"role": "user", "content": user_prompt(question, chunks)}],
            output_config={"effort": self.effort},
            # On a safety-classifier refusal, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        if resp.stop_reason == "refusal":
            return validate_answer(REFUSAL, []), {**usage, "stop_reason": "refusal"}
        text = "".join(b.text for b in resp.content if b.type == "text")
        ans = strip_invalid(validate_answer(text, [c.chunk.chunk_id for c in chunks]))
        return ans, {**usage, "stop_reason": resp.stop_reason}


def build_generator(cfg: dict):
    kind = cfg.get("kind", "extractive")
    if kind == "extractive":
        return ExtractiveGenerator(cfg.get("min_overlap", 0.3))
    if kind == "claude":
        return ClaudeGenerator(cfg.get("model", "claude-opus-5-5"), cfg.get("effort", "low"), cfg.get("max_tokens", 4000))
    raise ValueError(f"unknown generator kind {kind}")
