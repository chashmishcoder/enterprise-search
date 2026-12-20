"""Measure an LLM judge against the hand-labelled answer key (data/eval/judge_key.jsonl).

    python -m evals.calibrate_judge --kind ollama --model granite4.1:8b
    python -m evals.calibrate_judge --kind anthropic --model claude-opus-5-5

Only non-refused answers are sent to the judge: refusals are scored by rule in the harness, so
they say nothing about judge quality. Reports agreement, false-pass rate (judge says correct, key
says wrong), false-fail rate, Cohen's kappa and seconds per call, and appends one row to
results/judge_calibration.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

KEY = Path("data/eval/judge_key.jsonl")
OUT = Path("results/judge_calibration.md")


def agreement_stats(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs = [(judge_says_correct, key_says_correct), ...]."""
    n = len(pairs)
    if not n:
        return {"n": 0}
    tp = sum(j and k for j, k in pairs)
    tn = sum((not j) and (not k) for j, k in pairs)
    fp = sum(j and not k for j, k in pairs)  # false pass
    fn = sum((not j) and k for j, k in pairs)  # false fail
    po = (tp + tn) / n
    pj, pk = (tp + fp) / n, (tp + fn) / n
    pe = pj * pk + (1 - pj) * (1 - pk)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    n_wrong, n_right = tn + fp, tp + fn
    return {
        "n": n, "agreement": po, "kappa": kappa,
        "false_pass_rate": fp / n_wrong if n_wrong else float("nan"),  # of truly wrong answers, share passed
        "false_fail_rate": fn / n_right if n_right else float("nan"),  # of truly right answers, share failed
        "judge_correct_rate": pj, "key_correct_rate": pk, "fp": fp, "fn": fn,
    }


def main() -> None:
    from evals.judge import build_judge

    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="ollama")
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions", default="data/eval/eval_set.jsonl")
    a = ap.parse_args()
    gold = {json.loads(l)["question_id"]: json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()}
    key = [json.loads(l) for l in KEY.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [k for k in key if not k["refused"]]
    judge = build_judge({"kind": a.kind, "model": a.model})
    pairs, errors, secs, misses = [], 0, [], []
    for i, k in enumerate(items):
        g = gold[k["question_id"]]
        t = time.perf_counter()
        try:
            out = judge.correctness(g["question"], g.get("gold_answer", ""), g.get("answer_facts") or [], k["answer"])
            verdict = bool(out["correct"])
        except Exception as e:  # count, and treat as a non-verdict
            errors += 1
            print(f"  judge error on {k['question_id']}: {e!r}"[:200])
            continue
        finally:
            secs.append(time.perf_counter() - t)
        pairs.append((verdict, k["label"]))
        if verdict != k["label"]:
            misses.append((k["question_id"], verdict, k["reason"]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)
    s = agreement_stats(pairs)
    s.update(model=a.model, kind=a.kind, judge_errors=errors, sec_per_call=sum(secs) / len(secs) if secs else 0.0)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, indent=2))
    for qid, v, reason in misses:
        print(f"  disagree {qid}: judge={v} key={not v} ({reason})")
    if not OUT.exists():
        OUT.write_text(
            "# Judge calibration\n\nAgreement of each judge with the hand-labelled key "
            "(`data/eval/judge_key.jsonl`, non-refused answers only). False-pass = share of truly wrong "
            "answers the judge passed; false-fail = share of truly right answers it failed.\n\n"
            "| judge | n | agreement | kappa | false-pass | false-fail | judge says correct | errors | s/call |\n"
            "|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    with OUT.open("a", encoding="utf-8") as f:
        f.write(f"| {a.kind}:{a.model} | {s['n']} | {s['agreement']:.3f} | {s['kappa']:.3f} | "
                f"{s['false_pass_rate']:.3f} | {s['false_fail_rate']:.3f} | {s['judge_correct_rate']:.3f} | "
                f"{errors} | {s['sec_per_call']:.1f} |\n")


if __name__ == "__main__":
    main()
