"""FastAPI backend.

    $env:ENTSEARCH_CONFIG = "configs/experiments/27_ctx10.yaml"
    uvicorn app.api:app --port 8000      # then open http://localhost:8000

ENTSEARCH_CONFIG picks the pipeline config (default configs/sample.yaml, the offline 12-doc sample).
Every request to /search is appended to logs/queries.jsonl (timestamp, per-stage ms, end-to-end server ms,
status, which LLM answered, cache hit, citations, refusal). /metrics/latency reports P50/P95/P99 per stage
from that log over a time window (see app/latency.py).

Settings for a public deployment (environment variables):
  ENTSEARCH_RATE_PER_MIN    LLM answers per client IP per minute (default 6; 0 = no limit). Over the
                            limit the client still gets search results, without an answer.
  ENTSEARCH_CACHE_TTL_S     reuse an answer for the same question + source filter for this long
                            (default 86400; 0 = off). Free LLM tiers allow ~100 requests a day.
  ENTSEARCH_TRUST_PROXY     1 = take the client IP from X-Forwarded-For (set behind Caddy/nginx).
  ENTSEARCH_LOG_QUERIES     1 = also log the query text (off by default: real users' questions).
  ENTSEARCH_LOW_MEMORY      1 = drop the full documents after indexing (saves RAM on a 4 GB VM).
Requests with the header X-Load-Test: 1 are logged with synthetic=true and left out of /metrics/latency
unless ?synthetic=true, so load tests don't mix with real traffic.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.latency import WINDOWS
from app.latency import latency_stats as _latency_stats
from entsearch.config import load_config
from entsearch.pipeline import Pipeline

CFG = load_config(os.environ.get("ENTSEARCH_CONFIG", "configs/sample.yaml"))
LOG = Path(os.environ.get("ENTSEARCH_QUERY_LOG", "logs/queries.jsonl"))
RATE_PER_MIN = int(os.environ.get("ENTSEARCH_RATE_PER_MIN", "6"))
CACHE_TTL_S = float(os.environ.get("ENTSEARCH_CACHE_TTL_S", "86400"))
TRUST_PROXY = os.environ.get("ENTSEARCH_TRUST_PROXY", "0") == "1"
LOG_QUERIES = os.environ.get("ENTSEARCH_LOG_QUERIES", "0") == "1"
MAX_QUERY_CHARS = 500

pipe = Pipeline(CFG)
if os.environ.get("ENTSEARCH_LOW_MEMORY") == "1":
    # The API only needs chunks; the full documents (kept for eval error analysis) cost a few hundred MB.
    import gc

    pipe.docs = {}
    gc.collect()
app = FastAPI(title="Enterprise Search")
_log_lock = threading.Lock()
# Retrieval is CPU-bound (BM25 in Python, embedding, cross-encoder), so on a 2-core host running requests
# side by side only makes each one slower; one at a time, and the wait is logged as its own "queue" stage.
# Generation is a network call to an LLM API and runs concurrently.
_search_lock = threading.Lock()
SOURCE_TYPES = sorted({c.source_type for c in pipe.chunks})


class AnswerCache:
    """LRU of generated answers keyed on (normalised question, source filter), entries expire after ttl_s."""

    def __init__(self, ttl_s: float, max_items: int = 2000):
        self.ttl_s, self.max_items = ttl_s, max_items
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(query: str, source_types: list[str] | None) -> tuple:
        return (" ".join(query.lower().split()), tuple(sorted(source_types or [])))

    def get(self, key):
        if self.ttl_s <= 0:
            return None
        with self._lock:
            item = self._d.get(key)
            if not item or time.monotonic() - item[0] > self.ttl_s:
                self._d.pop(key, None)
                return None
            self._d.move_to_end(key)
            return item[1]

    def put(self, key, value) -> None:
        if self.ttl_s <= 0:
            return
        with self._lock:
            self._d[key] = (time.monotonic(), value)
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)


class RateLimiter:
    """Sliding one-minute window per client."""

    def __init__(self, per_min: int):
        self.per_min = per_min
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        if self.per_min <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            q = self._hits[client]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_min:
                return False
            q.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                for c in [c for c, d in self._hits.items() if not d or now - d[-1] > 60]:
                    del self._hits[c]
            return True


cache = AnswerCache(CACHE_TTL_S)
limiter = RateLimiter(RATE_PER_MIN)


class SearchRequest(BaseModel):
    query: str
    source_types: list[str] | None = None
    generate: bool = True


def _chunk_view(h, snippet_len: int = 600) -> dict:
    c = h.chunk
    return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "source_type": c.source_type, "title": c.title,
            "author": c.metadata.get("author"), "created_at": c.metadata.get("created_at"),
            "channel": c.metadata.get("channel"), "url": c.metadata.get("url"),
            "snippet": c.text[:snippet_len], "score": round(float(h.score), 4)}


def _log(entry: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _client_ip(request: Request) -> str:
    if TRUST_PROXY and request.headers.get("x-forwarded-for"):
        return request.headers["x-forwarded-for"].split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.post("/search")
def search(req: SearchRequest, request: Request):
    t0 = time.perf_counter()
    q = req.query.strip()
    if not q:
        raise HTTPException(400, "empty query")
    if len(q) > MAX_QUERY_CHARS:
        raise HTTPException(400, f"query longer than {MAX_QUERY_CHARS} characters")
    filters = {"source_type": req.source_types} if req.source_types else None
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "config": CFG["name"],
             "filtered": bool(filters), "synthetic": request.headers.get("x-load-test") == "1"}
    if LOG_QUERIES:
        entry["query"] = q
    try:
        t_wait = time.perf_counter()
        with _search_lock:
            queue_ms = (time.perf_counter() - t_wait) * 1000
            hits, t_ret = pipe.retrieve(q, filters=filters)
            sub = pipe.stage_timings()

        ckey = AnswerCache.key(q, req.source_types)
        cached = cache.get(ckey) if req.generate and pipe.generator else None
        if not (req.generate and pipe.generator):
            answer_status, do_generate = "off", False
        elif cached is not None:
            answer_status, do_generate = "cached", False
        elif not limiter.allow(_client_ip(request)):
            answer_status, do_generate = "rate_limited", False
        else:
            answer_status, do_generate = "ok", True

        res = pipe.run(q, filters=filters, generate=do_generate, retrieved=(hits, t_ret))
        if cached is not None:
            res.answer, res.usage = cached
        elif do_generate and res.answer is None:
            answer_status = "llm_busy"  # every LLM provider rate-limited or down
        elif do_generate:
            cache.put(ckey, (res.answer, res.usage))

        ctx = res.retrieved[: pipe.context_k]
        cited_ids = list(res.answer.cited_chunk_ids) if res.answer else []
        by_id = {h.chunk.chunk_id: h for h in ctx}
        citations = [_chunk_view(by_id[c]) for c in cited_ids if c in by_id]
        refused = bool(res.answer.refused) if res.answer else None
        timings = {"queue": queue_ms, **res.timings_ms, **sub}
        body = {
            "answer": res.answer.text if res.answer else None,
            "answer_status": answer_status,
            "provider": (res.usage or {}).get("model"),
            "refused": refused,
            "no_results": not res.retrieved,
            "citations": citations,
            "results": [_chunk_view(h, 240) for h in res.retrieved[:10]],
            "timings_ms": timings,
        }
        timings["server"] = (time.perf_counter() - t0) * 1000
        entry.update(status="ok", answer_status=answer_status, provider=(res.usage or {}).get("provider"),
                     model=(res.usage or {}).get("model"), fallbacks=(res.usage or {}).get("fallbacks"),
                     timings_ms={k: round(v, 1) for k, v in timings.items()},
                     n_citations=len(citations), refused=refused, n_results=len(res.retrieved))
        if (res.usage or {}).get("error"):
            entry["llm_error"] = res.usage["error"][:300]
        return body
    except Exception as e:
        entry.update(status="error", error=type(e).__name__,
                     timings_ms={"server": round((time.perf_counter() - t0) * 1000, 1)})
        raise
    finally:
        _log(entry)


def latency_stats(path: Path = LOG, window: str = "all", synthetic: bool = False, cached: bool = True) -> dict:
    return _latency_stats(path, window, synthetic, cached)


@app.get("/metrics/latency")
def latency(window: str = "all", synthetic: bool = False, cached: bool = True):
    if window not in WINDOWS:
        raise HTTPException(400, f"window must be one of {', '.join(WINDOWS)}")
    return latency_stats(LOG, window, synthetic, cached)


@app.get("/health")
def health():
    gen = CFG.get("generation") or {}
    kind = gen.get("kind")
    if kind in ("claude", "ollama"):
        generator = gen.get("model")
    elif kind == "fallback":
        live = [g for g in pipe.generator.generators if getattr(g, "available", True)] if pipe.generator else []
        generator = ", ".join(g.model for g in live) or "none (no API keys set)"
    else:
        generator = kind
    return {"ok": True, "config": CFG["name"], "source_types": SOURCE_TYPES, "generator": generator,
            **pipe.build_stats}


@app.get("/")
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
