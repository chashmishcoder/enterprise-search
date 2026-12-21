"""Send eval questions to a running deployment and report client-side P50/P95/P99.

    python scripts/loadtest.py --url https://your-name.duckdns.org --n 200 --concurrency 2
    python scripts/loadtest.py --url ... --generate      # also call the LLM (uses free-tier quota!)

Requests carry `X-Load-Test: 1`, so the server logs them as synthetic and leaves them out of the
Performance panel's real-traffic numbers (tick "Include load tests" to see them). By default it asks for
search results only (generate=false) so it doesn't burn the free LLM quota; that measures retrieval
latency under load. Client-side time includes the network round trip; the server-side `server` timing
does not.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = ["src", "."]
from evals.metrics import percentile  # noqa: E402


def ask(url: str, query: str, generate: bool, timeout: float) -> tuple[float, int, dict]:
    body = json.dumps({"query": query, "generate": generate}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/search", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "X-Load-Test": "1"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
            return (time.perf_counter() - t) * 1000, r.status, d.get("timings_ms", {})
    except urllib.error.HTTPError as e:
        return (time.perf_counter() - t) * 1000, e.code, {}
    except Exception:
        return (time.perf_counter() - t) * 1000, 0, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--questions", default="data/eval/eval_set.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    qs = [json.loads(l)["question"] for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    random.Random(a.seed).shuffle(qs)
    qs = (qs * (a.n // max(len(qs), 1) + 1))[: a.n]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda q: ask(a.url, q, a.generate, a.timeout), qs))
    wall = time.perf_counter() - t0
    ok = [r for r in res if r[1] == 200]
    client = [r[0] for r in ok]
    print(f"{len(res)} requests, {len(ok)} ok, {len(res) - len(ok)} failed, concurrency {a.concurrency}, "
          f"{len(res) / wall:.2f} req/s")
    rows = [("client (incl. network)", client)]
    for stage in ("queue", "search", "rerank", "retrieval", "generation", "server"):
        vals = [r[2][stage] for r in ok if stage in r[2]]
        if vals:
            rows.append((stage, vals))
    print(f"{'stage':<24}{'P50':>10}{'P95':>10}{'P99':>10}")
    for name, v in rows:
        print(f"{name:<24}" + "".join(f"{percentile(v, p):>9.0f}ms" for p in (50, 95, 99)))


if __name__ == "__main__":
    main()
