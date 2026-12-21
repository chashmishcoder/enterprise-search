"""Answer generators.

- claude:     Claude with grounded prompt + inline [chunk_id] citations, validated in code.
- ollama:     any local open-weight model served by Ollama (e.g. qwen3.5:9b), same prompt and
              citation rules as claude, $0 per query.
- openai:     any OpenAI-compatible chat API (Groq, Gemini, OpenRouter, Cerebras...), used by the
              hosted demo where there is no GPU for Ollama. Same prompt and citation rules.
- fallback:   tries a list of generators in order and moves on when one is rate-limited or down
              (free API tiers allow only ~50-100 requests a day each).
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


def ollama_chat(base_url: str, payload: dict, timeout: float = 600) -> dict:
    """POST /api/chat to a local Ollama server (stdlib only, non-streaming)."""
    import json
    import urllib.request

    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat", data=json.dumps({**payload, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class OllamaGenerator:
    """Local open-weight model via Ollama. Temperature 0, thinking off, same SYSTEM prompt and
    [chunk_id] citation validation as ClaudeGenerator."""

    def __init__(self, model: str = "qwen3.5:9b", base_url: str = "http://localhost:11434",
                 num_ctx: int = 8192, max_tokens: int = 1024, think: bool = False, system_prompt: str = "v1"):
        from entsearch.generation.prompts import SYSTEM_PROMPTS

        self.model, self.base_url, self.num_ctx, self.max_tokens, self.think = model, base_url, num_ctx, max_tokens, think
        self.system = SYSTEM_PROMPTS[system_prompt]
        self.name = f"ollama:{model}"

    def answer(self, question: str, chunks: list[ScoredChunk]) -> tuple[Answer, dict]:
        out = ollama_chat(self.base_url, {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": user_prompt(question, chunks)}],
            "think": self.think,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }, timeout=300)
        usage = {"input_tokens": out.get("prompt_eval_count", 0), "output_tokens": out.get("eval_count", 0),
                 "stop_reason": out.get("done_reason")}
        text = (out.get("message") or {}).get("content", "").strip()
        return strip_invalid(validate_answer(text, [c.chunk.chunk_id for c in chunks])), usage


class GeneratorUnavailable(RuntimeError):
    """Every configured LLM was rate-limited, failed or had no API key. The API still returns search results."""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    import json
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          # Groq's edge returns 403 (Cloudflare 1010) for urllib's default UA
                                          "User-Agent": "entsearch/0.1",
                                          **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class OpenAICompatGenerator:
    """POST {base_url}/chat/completions with an API key from the environment (stdlib only).
    `extra` is merged into the request body for provider options (e.g. {"reasoning_effort": "low"})."""

    def __init__(self, model: str, base_url: str, api_key_env: str, name: str | None = None,
                 max_tokens: int = 1024, timeout: float = 60, extra: dict | None = None, system_prompt: str = "v1"):
        import os

        from entsearch.generation.prompts import SYSTEM_PROMPTS

        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.api_key = os.environ.get(api_key_env, "").strip()
        self.max_tokens, self.timeout, self.extra = max_tokens, timeout, extra or {}
        self.system = SYSTEM_PROMPTS[system_prompt]
        self.provider = name or base_url
        self.name = f"{self.provider}:{model}"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def answer(self, question: str, chunks: list[ScoredChunk]) -> tuple[Answer, dict]:
        out = _post_json(self.base_url + "/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": user_prompt(question, chunks)}],
            "temperature": 0, "max_tokens": self.max_tokens, **self.extra,
        }, {"Authorization": f"Bearer {self.api_key}"}, self.timeout)
        choice = (out.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise RuntimeError(f"{self.name}: empty completion ({choice.get('finish_reason')})")
        u = out.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),
                 "stop_reason": choice.get("finish_reason"), "provider": self.provider, "model": self.model}
        return strip_invalid(validate_answer(text, [c.chunk.chunk_id for c in chunks])), usage


class FallbackGenerator:
    """Try each generator in order; skip ones without an API key, and after a 429 rest that provider for
    `cooldown_s` (or its Retry-After) so later requests don't wait on a provider we know is out of quota."""

    def __init__(self, generators: list, cooldown_s: float = 60):
        self.generators, self.cooldown_s = generators, cooldown_s
        self._rest_until: dict[str, float] = {}
        self.name = "fallback[" + ", ".join(g.name for g in generators) + "]"

    def answer(self, question: str, chunks: list[ScoredChunk]) -> tuple[Answer, dict]:
        import time
        import urllib.error

        errors = []
        for g in self.generators:
            if not getattr(g, "available", True):
                continue
            if time.monotonic() < self._rest_until.get(g.name, 0):
                errors.append(f"{g.name}: resting after 429")
                continue
            try:
                ans, usage = g.answer(question, chunks)
                return ans, {**usage, "fallbacks": len(errors)}
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    retry = e.headers.get("Retry-After") if e.headers else None
                    wait = float(retry) if retry and retry.replace(".", "", 1).isdigit() else self.cooldown_s
                    self._rest_until[g.name] = time.monotonic() + min(wait, 3600)
                errors.append(f"{g.name}: HTTP {e.code}")
            except Exception as e:  # timeouts, connection errors, bad payloads: try the next provider
                errors.append(f"{g.name}: {type(e).__name__}")
        raise GeneratorUnavailable("; ".join(errors) or "no LLM provider has an API key set")


def build_generator(cfg: dict):
    kind = cfg.get("kind", "extractive")
    if kind == "extractive":
        return ExtractiveGenerator(cfg.get("min_overlap", 0.3))
    if kind == "claude":
        return ClaudeGenerator(cfg.get("model", "claude-opus-5-5"), cfg.get("effort", "low"), cfg.get("max_tokens", 4000))
    if kind == "ollama":
        return OllamaGenerator(cfg.get("model", "qwen3.5:9b"), cfg.get("base_url", "http://localhost:11434"),
                               cfg.get("num_ctx", 8192), cfg.get("max_tokens", 1024), cfg.get("think", False),
                               cfg.get("system_prompt", "v1"))
    if kind == "openai":
        import os

        model = os.environ.get(cfg["model_env"], "").strip() if cfg.get("model_env") else ""
        return OpenAICompatGenerator(model or cfg["model"], cfg["base_url"], cfg["api_key_env"], cfg.get("name"),
                                     cfg.get("max_tokens", 1024), cfg.get("timeout", 60), cfg.get("extra"),
                                     cfg.get("system_prompt", "v1"))
    if kind == "fallback":
        return FallbackGenerator([build_generator(p) for p in cfg["providers"]], cfg.get("cooldown_s", 60))
    raise ValueError(f"unknown generator kind {kind}")
