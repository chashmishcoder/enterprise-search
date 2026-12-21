"""Query log -> latency percentiles.

Every /search request appends one JSON line to the log (see app/api.py). This module turns the log into
P50/P95/P99 per pipeline stage, over a time window, with load-test traffic and answer-cache hits
optionally excluded, plus a time series of the end-to-end ("server") latency for the Performance panel.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evals.metrics import percentile

WINDOWS = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "7d": timedelta(days=7),
           "30d": timedelta(days=30), "all": None}


def _pcts(values: list[float]) -> dict:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "p99": percentile(values, 99),
            "n": len(values)}


def read_log(path: Path, max_lines: int = 200_000) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[-max_lines:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut off by a crash; skip it
            continue
    return out


def latency_stats(path: Path, window: str = "all", synthetic: bool = False, cached: bool = True,
                  now: datetime | None = None) -> dict:
    """`synthetic`: include load-test requests. `cached`: include answers served from the answer cache."""
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {sorted(WINDOWS)}")
    now = now or datetime.now(timezone.utc)
    span = WINDOWS[window]
    since = now - span if span else None
    rows = []
    for r in read_log(path):
        ts = datetime.fromisoformat(r["ts"]) if r.get("ts") else None
        if since and (ts is None or ts < since):
            continue
        if r.get("synthetic") and not synthetic:
            continue
        if r.get("answer_status") == "cached" and not cached:
            continue
        r["_ts"] = ts
        rows.append(r)

    stages: dict[str, list[float]] = {}
    by_provider: dict[str, list[float]] = {}
    for r in rows:
        if r.get("status", "ok") != "ok":
            continue
        for s, v in (r.get("timings_ms") or {}).items():
            stages.setdefault(s, []).append(float(v))
        if r.get("provider") and "generation" in (r.get("timings_ms") or {}):
            by_provider.setdefault(r["provider"], []).append(float(r["timings_ms"]["generation"]))

    statuses = Counter(r.get("status", "ok") for r in rows)
    answers = Counter(r.get("answer_status") for r in rows if r.get("answer_status"))
    n = len(rows)
    return {
        "n": n, "window": window, "since": since.isoformat(timespec="seconds") if since else None,
        "include_synthetic": synthetic, "include_cached": cached,
        "error_rate": (n - statuses.get("ok", 0)) / n if n else 0.0,
        "statuses": dict(statuses), "answer_status": dict(answers),
        "stages": {s: _pcts(v) for s, v in stages.items()},
        "generation_by_provider": {p: _pcts(v) for p, v in by_provider.items()},
        "series": _series(rows, window),
    }


def _series(rows: list[dict], window: str) -> list[dict]:
    """End-to-end latency per bucket: 5-minute buckets for 1h, hourly for 24h, daily otherwise."""
    if window == "1h":
        key = lambda t: t.replace(minute=t.minute - t.minute % 5, second=0, microsecond=0)  # noqa: E731
    elif window == "24h":
        key = lambda t: t.replace(minute=0, second=0, microsecond=0)  # noqa: E731
    else:
        key = lambda t: t.replace(hour=0, minute=0, second=0, microsecond=0)  # noqa: E731
    buckets: dict[datetime, list[float]] = {}
    for r in rows:
        t, v = r.get("_ts"), (r.get("timings_ms") or {}).get("server")
        if t is not None and v is not None and r.get("status", "ok") == "ok":
            buckets.setdefault(key(t), []).append(float(v))
    return [{"t": b.isoformat(timespec="minutes"), **_pcts(v)} for b, v in sorted(buckets.items())]
