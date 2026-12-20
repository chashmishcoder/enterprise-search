"""Query expansion: LLM rewrites and a HyDE passage, fused with the original query by RRF.

A local LLM turns a question into (a) a few search queries worded the way internal docs, Slack
threads and tickets are written, and (b) a short hypothetical passage that would answer it (HyDE).
`MultiQueryRetriever` runs the base retriever (hybrid BM25 + dense) for the original query and for
each expansion, and fuses the lists with weighted RRF. A reranker placed above it still scores the
fused candidates against the ORIGINAL question.

Expansions are cached in a JSONL file (precomputed by `python -m evals.make_rewrites`) because a
local LLM and the GPU reranker don't share an 8 GB GPU well. Questions missing from the cache fall
back to the original query alone, unless `live: true`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from entsearch.schema import ScoredChunk

EXPAND_SYSTEM = (
    "You help search the internal knowledge base of a software company that runs an AI inference "
    "platform: Slack threads, emails, wiki and Confluence pages, runbooks, policies and Jira tickets. "
    "Do not answer from your own knowledge; only help find the documents."
)
EXPAND_PROMPT = """Question: {question}

1. "rewrites": write {n} different search queries for this question. Word them the way the internal
   documents themselves would be written: specific technical terms, likely system, team or document
   names, and synonyms for the question's key words. Keep each under 25 words. Do not repeat the
   question verbatim.
2. "hyde": write one short passage (2-4 sentences) that could appear in such a document and answer
   the question. Plausible made-up specifics are fine; it is only used to search."""

EXPAND_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {"type": "string"}}, "hyde": {"type": "string"}},
    "required": ["rewrites", "hyde"],
}


def generate_expansions(question: str, model: str = "qwen3.5:9b", base_url: str = "http://localhost:11434",
                        n: int = 3, timeout: float = 120) -> dict:
    from entsearch.generation.generator import ollama_chat

    t = time.perf_counter()
    out = ollama_chat(base_url, {
        "model": model, "think": False, "format": EXPAND_SCHEMA,
        "messages": [{"role": "system", "content": EXPAND_SYSTEM},
                     {"role": "user", "content": EXPAND_PROMPT.format(question=question, n=n)}],
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 600},
    }, timeout=timeout)
    d = json.loads(out["message"]["content"])
    rewrites = [r.strip() for r in d.get("rewrites", []) if isinstance(r, str) and r.strip()][:n]
    return {"rewrites": rewrites, "hyde": str(d.get("hyde", "")).strip(), "ms": (time.perf_counter() - t) * 1000}


def load_expansions(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["question"]: r for r in rows}


class MultiQueryRetriever:
    """Weighted RRF over base.search(original) and base.search(expansion) for each expansion."""

    def __init__(self, base, expansions: dict[str, dict], use: tuple[str, ...] = ("rewrites", "hyde"),
                 w_original: float = 1.0, w_expansion: float = 0.5, rrf_k: int = 60, fanout: int = 50,
                 live: dict | None = None):
        self.base, self.expansions, self.use = base, expansions, tuple(use)
        self.w_original, self.w_expansion, self.rrf_k, self.fanout = w_original, w_expansion, rrf_k, fanout
        self.live = live
        self.last_expand_ms = 0.0

    def queries_for(self, query: str) -> list[str]:
        e = self.expansions.get(query)
        self.last_expand_ms = 0.0
        if e is None and self.live:
            e = generate_expansions(query, **self.live)
            self.expansions[query] = e
            self.last_expand_ms = e["ms"]
        if e is None:
            return []
        qs = list(e.get("rewrites", [])) if "rewrites" in self.use else []
        if "hyde" in self.use and e.get("hyde"):
            qs.append(e["hyde"])
        return qs

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[ScoredChunk]:
        fused: dict[str, float] = {}
        by_id = {}
        lists = [(query, self.w_original)] + [(q, self.w_expansion) for q in self.queries_for(query)]
        for q, w in lists:
            for rank, sc in enumerate(self.base.search(q, self.fanout, filters)):
                cid = sc.chunk.chunk_id
                by_id[cid] = sc.chunk
                fused[cid] = fused.get(cid, 0.0) + w / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [ScoredChunk(by_id[c], s, "multiquery") for c, s in ranked]
