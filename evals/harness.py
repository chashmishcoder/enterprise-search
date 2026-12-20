"""Eval harness: run one pipeline config over a question set and record every metric.

    python -m evals.harness --config configs/sample.yaml
    python -m evals.harness --config configs/experiments/hybrid_bge.yaml --judge --limit 200

Writes results/runs/<run_id>/{per_question.jsonl,summary.json} and appends one row to
results/results.csv and results/results.md (the experiment table you keep for the write-up).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from entsearch.config import load_config
from entsearch.generation.prompts import format_context
from entsearch.ingest import load_questions
from entsearch.pipeline import Pipeline
from evals import metrics as M

KS = (1, 5, 10, 20)
RESULTS_DIR = Path("results")
TABLE_COLS = [
    "run_id", "config", "chunking", "retrieval", "embedder", "rerank", "generator", "n_q",
    "recall@5", "recall@10", "mrr", "ndcg@10", "ctx_precision",
    "correct", "completeness", "faithfulness", "citation_valid", "citation_precision",
    "refusal_on_unanswerable", "false_refusal",
    "ret_p50_ms", "ret_p95_ms", "ret_p99_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "cost_per_q_usd",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "nogit"


def _cost(usage: dict, prices: dict) -> float:
    return (usage.get("input_tokens", 0) * prices.get("input_per_mtok", 0)
            + usage.get("output_tokens", 0) * prices.get("output_per_mtok", 0)) / 1e6


def split_questions(qs: list, split: str = "all") -> list:
    """Deterministic ~50/50 dev/test split, stratified by question_type so every type (including
    info_not_found) lands in both halves. Within a type, questions are ordered by a hash of their
    id and alternate dev, test, dev, ... Tune on dev, report on test."""
    if split == "all":
        return qs
    if split not in ("dev", "test"):
        raise ValueError(f"unknown split {split!r}: use all, dev or test")
    import hashlib

    by_type: dict[str, list] = defaultdict(list)
    for q in qs:
        by_type[q.question_type].append(q)
    keep = set()
    for t, group in by_type.items():
        group = sorted(group, key=lambda q: hashlib.sha1(str(q.question_id).encode()).hexdigest())
        offset = 0 if split == "dev" else 1
        keep.update(id(q) for q in group[offset::2])
    return [q for q in qs if id(q) in keep]


def evaluate_question(pipe: Pipeline, q, judge=None, generate=True, retrieved=None) -> dict:
    res = pipe.run(q.question, generate=generate, retrieved=retrieved)
    doc_ids = [h.chunk.doc_id for h in res.retrieved]
    gold = q.expected_doc_ids
    row: dict = {
        "question_id": q.question_id, "question_type": q.question_type, "answerable": q.answerable,
        "question": q.question, "gold_docs": gold, "retrieved_docs": M.dedupe_docs(doc_ids)[:20],
        "timings_ms": res.timings_ms, "usage": res.usage,
    }
    if gold:
        for k in KS:
            row[f"recall@{k}"] = M.recall_at_k(doc_ids, gold, k)
        row["mrr"] = M.mrr(doc_ids, gold)
        row["ndcg@10"] = M.ndcg_at_k(doc_ids, gold, 10)
        row["ctx_precision"] = M.context_precision(doc_ids[: pipe.context_k], gold)
    a = res.answer
    if a is not None:
        cited_docs = M.dedupe_docs([c.split("::")[0] for c in a.cited_chunk_ids])
        n_cited = len(a.cited_chunk_ids) + len(a.invalid_citations)
        row.update(
            answer=a.text, refused=a.refused, cited=a.cited_chunk_ids, invalid_citations=a.invalid_citations,
            citation_valid=(len(a.cited_chunk_ids) / n_cited) if n_cited else float("nan"),
            citation_precision=M.citation_precision(cited_docs, gold) if gold else float("nan"),
            citation_recall=M.citation_recall(cited_docs, gold) if gold else float("nan"),
            uncited_answer=(not a.refused and n_cited == 0),
        )
        row["_context"] = format_context(res.retrieved[: pipe.context_k])
        if judge is not None:
            judge_row(row, q, judge)
    return row


def judge_row(row: dict, q, judge, faithfulness: bool = True) -> None:
    """LLM-judge one answered row in place (correctness/completeness, and faithfulness to the
    context it was given). Judge failures are recorded, not raised."""
    if row["refused"]:
        # Refusals need no judge: right on unanswerable questions, wrong on answerable ones.
        # (A small local judge was seen grading refusals of answerable questions as correct.)
        ok = float(not q.answerable)
        row.update(correct=ok, completeness=ok, judge_reasoning="refusal, scored by rule")
        return
    try:
        j = judge.correctness(q.question, q.gold_answer, q.answer_facts, row["answer"])
        row.update(correct=float(j["correct"]), completeness=j["completeness"], judge_reasoning=j["reasoning"])
        if faithfulness:
            f = judge.faithfulness(row["answer"], row["_context"])
            row["faithfulness"] = f["faithfulness"]
    except Exception as e:  # keep the run going; count judge failures
        row["judge_error"] = repr(e)


def sample_questions(qs: list, n: int | None) -> list:
    """Deterministic sample of n questions, stratified by question_type (proportional, at least
    one per type, hash-ordered within a type), so a small run still covers info_not_found etc."""
    if not n or n >= len(qs):
        return qs
    import hashlib

    by_type: dict[str, list] = defaultdict(list)
    for q in qs:
        by_type[q.question_type].append(q)
    quota = {t: max(1, round(n * len(g) / len(qs))) for t, g in by_type.items()}
    while sum(quota.values()) > n:  # trim rounding overshoot from the largest types
        t = max(quota, key=lambda t: quota[t])
        quota[t] -= 1
    keep = set()
    for t, group in by_type.items():
        group = sorted(group, key=lambda q: hashlib.sha1(str(q.question_id).encode()).hexdigest())
        keep.update(id(q) for q in group[: quota[t]])
    return [q for q in qs if id(q) in keep]


def summarize(rows: list[dict], cfg: dict, prices: dict) -> dict:
    def col(name, subset=rows):
        return [r[name] for r in subset if name in r and isinstance(r[name], (int, float)) and not isinstance(r[name], bool)]

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    s: dict = {"n_q": len(rows), "n_answerable": len(ans), "n_unanswerable": len(unans)}
    for k in KS:
        s[f"recall@{k}"] = M.nanmean(col(f"recall@{k}"))
    for m in ("mrr", "ndcg@10", "ctx_precision", "citation_valid", "citation_precision", "citation_recall",
              "correct", "completeness", "faithfulness"):
        s[m] = M.nanmean(col(m))
    if rows and "refused" in rows[0]:
        s["refusal_on_unanswerable"] = M.nanmean([float(r["refused"]) for r in unans]) if unans else float("nan")
        s["false_refusal"] = M.nanmean([float(r["refused"]) for r in ans]) if ans else float("nan")
        s["uncited_answer_rate"] = M.nanmean([float(r["uncited_answer"]) for r in rows])
    for stage in ("retrieval", "generation", "total"):
        vals = [r["timings_ms"][stage] for r in rows if stage in r["timings_ms"]]
        short = {"retrieval": "ret", "generation": "gen", "total": "e2e"}[stage]
        for p in (50, 95, 99):
            s[f"{short}_p{p}_ms"] = M.percentile(vals, p)
    s["cost_per_q_usd"] = M.nanmean([_cost(r.get("usage", {}), prices) for r in rows])
    s["judge_errors"] = sum("judge_error" in r for r in rows)
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    s["by_type"] = {
        t: {"n": len(rs), "recall@10": M.nanmean(col("recall@10", rs)), "correct": M.nanmean(col("correct", rs)),
            "refused": M.nanmean([float(r["refused"]) for r in rs if "refused" in r])}
        for t, rs in sorted(by_type.items())
    }
    return s


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if math.isnan(v) else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}")
    return str(v)


def append_table(summary: dict, meta: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    row = {**meta, **{k: summary.get(k, float("nan")) for k in TABLE_COLS if k not in meta}}
    csv_path, md_path = RESULTS_DIR / "results.csv", RESULTS_DIR / "results.md"
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    if not md_path.exists():
        md_path.write_text(
            "# Results\n\nOne row per eval run, appended by `evals/harness.py`. Retrieval metrics are "
            "document-level over answerable questions. Latencies in ms.\n\n"
            "| " + " | ".join(TABLE_COLS) + " |\n|" + "---|" * len(TABLE_COLS) + "\n"
        )
    with md_path.open("a") as f:
        f.write("| " + " | ".join(_fmt(row.get(c, "")) for c in TABLE_COLS) + " |\n")


def _embedder_label(cfg: dict) -> str:
    if cfg["retrieval"]["mode"] == "bm25":
        return "-"
    e = cfg.get("embeddings", {})
    return e.get("model", "-") if e.get("kind") in ("st", "voyage") else e.get("kind", "-")


def run(config_path: str, questions: str | None = None, limit: int | None = None, judge: bool = False,
        no_generate: bool = False, split: str = "all", sample: int | None = None, faithfulness: bool = True) -> dict:
    cfg = load_config(config_path)
    if split != "all":
        cfg["name"] = f"{cfg['name']}@{split}"
    pipe = Pipeline(cfg, with_generator=not no_generate)  # retrieval-only runs need no LLM SDK
    ev = cfg.get("eval", {})
    qs = load_questions(
        questions or ev["questions"], cfg["data"].get("source_types"), ev.get("question_types"),
        corpus_doc_ids=set(pipe.docs) if ev.get("only_indexed_gold", True) else None,
        limit=limit or ev.get("limit"),
    )
    qs = sample_questions(split_questions(qs, split), sample)
    if sample:
        cfg["name"] = f"{cfg['name']}#n{len(qs)}"
    judge_obj = None
    if judge:
        from evals.judge import build_judge

        judge_obj = build_judge(ev.get("judge", {}))
    run_id = f"{cfg['name']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')[:-3]}"
    out_dir = RESULTS_DIR / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{run_id}] {pipe.build_stats} | {len(qs)} questions")
    rows = []
    t0 = time.perf_counter()
    # Two passes: answer every question, then judge them all. A local generator and a local judge
    # can't both fit in GPU memory, so interleaving them would reload a model on every question.
    # Retrieve for every question first: with a local LLM on the same GPU, the GPU reranker
    # otherwise competes with it for memory and slows retrieval ~30x.
    retrieved = [pipe.retrieve(q.question) for q in qs] if pipe.generator is not None else [None] * len(qs)
    for i, q in enumerate(qs):
        rows.append(evaluate_question(pipe, q, None, generate=not no_generate, retrieved=retrieved[i]))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(qs)}", flush=True)
    if judge_obj is not None:
        for i, (q, r) in enumerate(zip(qs, rows)):
            if "answer" in r:
                judge_row(r, q, judge_obj, faithfulness)
            if (i + 1) % 25 == 0:
                print(f"  judged {i + 1}/{len(qs)}", flush=True)
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            r.pop("_context", None)
            f.write(json.dumps(r, default=str) + "\n")
    summary = summarize(rows, cfg, cfg.get("generation", {}).get("prices", {}))
    summary.update(split=split, run_id=run_id, config=cfg, build=pipe.build_stats, git=_git_sha(),
                   wall_s=round(time.perf_counter() - t0, 1), judged=judge)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    gen = cfg.get("generation") or {}
    meta = {
        "run_id": run_id, "config": cfg["name"],
        "chunking": f"{cfg.get('chunking', {}).get('strategy')}/{cfg.get('chunking', {}).get('size')}",
        "retrieval": cfg["retrieval"]["mode"],
        "embedder": _embedder_label(cfg),
        "rerank": (cfg.get("rerank") or {}).get("model", "-") if (cfg.get("rerank") or {}).get("enabled") else "-",
        "generator": "-" if no_generate or not gen else (gen.get("model") if gen.get("kind") in ("claude", "ollama") else gen.get("kind", "-")),
    }
    append_table(summary, meta)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()
                      if k not in ("config", "by_type")}, indent=2, default=str))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--questions")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--judge", action="store_true", help="LLM-judge correctness/completeness/faithfulness")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"],
                    help="dev/test halves (stratified by question type) for tuning without overfitting")
    ap.add_argument("--sample", type=int, help="stratified sample of N questions (keeps the type mix)")
    ap.add_argument("--no-faithfulness", action="store_true",
                    help="judge correctness only (halves judging time with a slow local judge)")
    ap.add_argument("--no-generate", action="store_true", help="retrieval metrics only (fast, free)")
    a = ap.parse_args()
    run(a.config, a.questions, a.limit, a.judge, a.no_generate, a.split, a.sample, not a.no_faithfulness)


if __name__ == "__main__":
    main()
