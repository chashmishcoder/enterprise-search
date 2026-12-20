"""FastAPI backend.

    $env:ENTSEARCH_CONFIG = "configs/experiments/27_ctx10.yaml"
    uvicorn app.api:app --port 8000      # then open http://localhost:8000

ENTSEARCH_CONFIG picks the pipeline config (default configs/sample.yaml, the offline 12-doc sample).
Every query is appended to logs/queries.jsonl (timestamp, per-stage ms, citations, refusal);
/metrics/latency reports P50/P95/P99 per stage from that log.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from entsearch.config import load_config
from entsearch.pipeline import Pipeline
from evals.metrics import percentile

CFG = load_config(os.environ.get("ENTSEARCH_CONFIG", "configs/sample.yaml"))
LOG = Path(os.environ.get("ENTSEARCH_QUERY_LOG", "logs/queries.jsonl"))
pipe = Pipeline(CFG)
app = FastAPI(title="Enterprise Search")
_log_lock = threading.Lock()
SOURCE_TYPES = sorted({c.source_type for c in pipe.chunks})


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


@app.post("/search")
def search(req: SearchRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(400, "empty query")
    filters = {"source_type": req.source_types} if req.source_types else None
    res = pipe.run(q, filters=filters, generate=req.generate)
    ctx = res.retrieved[: pipe.context_k]
    cited_ids = list(res.answer.cited_chunk_ids) if res.answer else []
    by_id = {h.chunk.chunk_id: h for h in ctx}
    citations = [_chunk_view(by_id[c]) for c in cited_ids if c in by_id]
    refused = bool(res.answer.refused) if res.answer else None
    _log({"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "config": CFG["name"],
          "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()}, "n_citations": len(citations),
          "refused": refused, "filtered": bool(filters), "n_results": len(res.retrieved)})
    return {
        "answer": res.answer.text if res.answer else None,
        "refused": refused,
        "no_results": not res.retrieved,
        "citations": citations,
        "results": [_chunk_view(h, 240) for h in res.retrieved[:10]],
        "timings_ms": res.timings_ms,
    }


def latency_stats(path: Path = LOG, last: int = 1000) -> dict:
    """P50/P95/P99 per stage over the last `last` logged queries."""
    if not path.exists():
        return {"n": 0, "stages": {}}
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()][-last:]
    stages: dict[str, list[float]] = {}
    for l in lines:
        for s, v in json.loads(l).get("timings_ms", {}).items():
            stages.setdefault(s, []).append(float(v))
    return {"n": len(lines), "stages": {s: {"p50": percentile(v, 50), "p95": percentile(v, 95),
                                             "p99": percentile(v, 99), "n": len(v)} for s, v in stages.items()}}


@app.get("/metrics/latency")
def latency():
    return latency_stats(LOG)


@app.get("/health")
def health():
    gen = CFG.get("generation") or {}
    return {"ok": True, "config": CFG["name"], "source_types": SOURCE_TYPES,
            "generator": gen.get("model") if gen.get("kind") in ("claude", "ollama") else gen.get("kind"),
            **pipe.build_stats}


@app.get("/")
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
