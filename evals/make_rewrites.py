"""Precompute query expansions (rewrites + HyDE passage) for every eval question with a local LLM.

    python -m evals.make_rewrites --model qwen3.5:9b --out data/processed/query_expansions.jsonl

Resumable: questions already in the output file are skipped. One JSON line per question:
{question_id, question, rewrites, hyde, ms, model}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from entsearch.ingest import load_questions
from entsearch.retrieval.expand import generate_expansions, load_expansions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--questions", default="data/eval/eval_set.jsonl")
    ap.add_argument("--out", default="data/processed/query_expansions.jsonl")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(a.out)
    done = load_expansions(out)
    qs = [q for q in load_questions(a.questions, None, None, limit=a.limit) if q.question not in done]
    print(f"{len(done)} cached, {len(qs)} to generate")
    errors = 0
    with out.open("a", encoding="utf-8") as f:
        for i, q in enumerate(qs):
            try:
                e = generate_expansions(q.question, a.model, a.base_url, a.n)
            except Exception as ex:  # retry once, then skip (the retriever falls back to the original)
                try:
                    e = generate_expansions(q.question, a.model, a.base_url, a.n)
                except Exception:
                    errors += 1
                    print(f"  failed {q.question_id}: {ex!r}"[:160])
                    continue
            f.write(json.dumps({"question_id": q.question_id, "question": q.question, **e, "model": a.model},
                               ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(qs)}", flush=True)
    print(f"done, {errors} errors")


if __name__ == "__main__":
    main()
