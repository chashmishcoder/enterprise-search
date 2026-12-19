"""FastAPI backend: `uvicorn app.api:app --reload` then open http://localhost:8000

ENTSEARCH_CONFIG picks the pipeline config (default configs/sample.yaml).
"""
from __future__ import annotations

import os
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from entsearch.config import load_config
from entsearch.pipeline import Pipeline
from evals.metrics import percentile

CFG = load_config(os.environ.get("ENTSEARCH_CONFIG", "configs/sample.yaml"))
pipe = Pipeline(CFG)
app = FastAPI(title="Enterprise Search")
LAT: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))


class SearchRequest(BaseModel):
    query: str
    source_types: list[str] | None = None
    generate: bool = True


@app.post("/search")
def search(req: SearchRequest):
    filters = {"source_type": req.source_types} if req.source_types else None
    res = pipe.run(req.query, filters=filters, generate=req.generate)
    for stage, ms in res.timings_ms.items():
        LAT[stage].append(ms)
    ctx = {h.chunk.chunk_id for h in res.retrieved[: pipe.context_k]}
    return {
        "answer": res.answer.text if res.answer else None,
        "refused": res.answer.refused if res.answer else None,
        "citations": [
            {"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "source_type": h.chunk.source_type,
             "title": h.chunk.title, "snippet": h.chunk.text[:300], "metadata": h.chunk.metadata}
            for h in res.retrieved if res.answer and h.chunk.chunk_id in set(res.answer.cited_chunk_ids) & ctx
        ],
        "results": [
            {"chunk_id": h.chunk.chunk_id, "title": h.chunk.title, "source_type": h.chunk.source_type,
             "score": h.score, "snippet": h.chunk.text[:200]}
            for h in res.retrieved[:10]
        ],
        "timings_ms": res.timings_ms,
    }


@app.get("/metrics/latency")
def latency():
    return {s: {f"p{p}": percentile(list(v), p) for p in (50, 95, 99)} | {"n": len(v)} for s, v in LAT.items()}


@app.get("/health")
def health():
    return {"ok": True, **pipe.build_stats}


@app.get("/")
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
