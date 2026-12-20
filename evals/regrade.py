"""Re-judge the answers of an existing run with a different judge, without generating them again.

    python -m evals.regrade --run results/runs/<run_id> --config configs/experiments/24_generate_qwen_local.yaml

Reads <run>/per_question.jsonl, rebuilds each answer's context by re-running retrieval (the
pipeline is deterministic; a mismatch with the stored retrieved_docs is counted), frees the GPU,
then judges every answer with the config's eval.judge. Writes a new run directory named
"<config>+regrade-<judge>-<time>" with per_question.jsonl and summary.json, and appends a results row.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from entsearch.config import load_config
from entsearch.generation.prompts import format_context
from entsearch.ingest import load_questions
from entsearch.pipeline import Pipeline
from evals import harness as H

_JUDGE_KEYS = ("correct", "completeness", "faithfulness", "judge_reasoning", "judge_error")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/runs/<run_id> of the run to re-judge")
    ap.add_argument("--config", required=True, help="config whose eval.judge to use (and whose retrieval built the run)")
    ap.add_argument("--model", help="override eval.judge.model")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = cfg.get("eval", {})
    jcfg = dict(ev.get("judge", {}))
    if a.model:
        jcfg["model"] = a.model
    src = Path(a.run)
    rows = [json.loads(l) for l in (src / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qmap = {q.question_id: q for q in load_questions(ev["questions"], cfg["data"].get("source_types"))}

    t0 = time.perf_counter()
    pipe = Pipeline(cfg, with_generator=False)
    mismatches = 0
    for r in rows:
        if "answer" not in r:
            continue
        hits, _ = pipe.retrieve(r["question"])
        got = H.M.dedupe_docs([h.chunk.doc_id for h in hits])[:20]
        mismatches += got[:5] != r["retrieved_docs"][:5]
        r["_context"] = format_context(hits[: pipe.context_k])
    del pipe, hits
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()  # leave the GPU to the judge
    except Exception:
        pass
    print(f"contexts rebuilt in {time.perf_counter() - t0:.0f}s; top-5 doc mismatches vs stored run: {mismatches}")

    from evals.judge import build_judge

    judge = build_judge(jcfg)
    for i, r in enumerate(rows):
        for k in _JUDGE_KEYS:
            r.pop(k, None)
        if "answer" in r:
            H.judge_row(r, qmap[r["question_id"]], judge)
        if (i + 1) % 10 == 0:
            print(f"  judged {i + 1}/{len(rows)} ({time.perf_counter() - t0:.0f}s)", flush=True)

    tag = jcfg.get("model", jcfg.get("kind", "judge")).replace(":", "_")
    run_id = f"{cfg['name']}+regrade-{tag}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')[:-3]}"
    out = H.RESULTS_DIR / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            r.pop("_context", None)
            f.write(json.dumps(r, default=str) + "\n")
    s = H.summarize(rows, cfg, cfg.get("generation", {}).get("prices", {}))
    s.update(run_id=run_id, regraded_from=src.name, judge=jcfg, context_mismatches=mismatches,
             judge_wall_s=round(time.perf_counter() - t0, 1), git=H._git_sha())
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    gen = cfg.get("generation") or {}
    H.append_table(s, {
        "run_id": run_id, "config": f"{cfg['name']} (regraded {jcfg.get('model')})",
        "chunking": f"{cfg.get('chunking', {}).get('strategy')}/{cfg.get('chunking', {}).get('size')}",
        "retrieval": cfg["retrieval"]["mode"], "embedder": H._embedder_label(cfg),
        "rerank": (cfg.get("rerank") or {}).get("model", "-") if (cfg.get("rerank") or {}).get("enabled") else "-",
        "generator": gen.get("model", "-"),
    })
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                      if k not in ("by_type", "judge")}, indent=2, default=str))
    print(json.dumps(s["by_type"], indent=1))


if __name__ == "__main__":
    main()
