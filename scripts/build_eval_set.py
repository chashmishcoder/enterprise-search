"""Build the eval set: a stratified sample of EnterpriseRAG-Bench questions for your sources.

    python scripts/build_eval_set.py --sources slack confluence jira --n 200

Keeps every info_not_found question (they test refusal), then samples the rest proportionally
by question_type. Add your own hand-written questions to data/eval/custom.jsonl (same schema)
and they are appended. Fixed seed so every experiment sees the same questions.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/raw/erb/questions.jsonl")
ap.add_argument("--sources", nargs="+", default=["slack", "confluence", "jira"])
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--out", default="data/eval/eval_set.jsonl")
ap.add_argument("--custom", default="data/eval/custom.jsonl")
a = ap.parse_args()

src = set(a.sources)
rows = [json.loads(line) for line in Path(a.questions).read_text().splitlines() if line.strip()]
keep_all = [r for r in rows if r["question_type"] == "info_not_found"]
pool = [r for r in rows if r["question_type"] != "info_not_found" and r.get("source_types")
        and set(map(str.lower, r["source_types"])) <= src]
by_type = defaultdict(list)
for r in pool:
    by_type[r["question_type"]].append(r)
rng = random.Random(a.seed)
budget = max(0, a.n - len(keep_all))
picked = []
for t, rs in sorted(by_type.items()):
    rng.shuffle(rs)
    picked += rs[: max(1, round(budget * len(rs) / max(1, len(pool))))]
out = sorted(picked[:budget] + keep_all, key=lambda r: r["question_id"])
if Path(a.custom).exists():
    out += [json.loads(line) for line in Path(a.custom).read_text().splitlines() if line.strip()]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
counts = defaultdict(int)
for r in out:
    counts[r["question_type"]] += 1
print(f"wrote {len(out)} questions to {a.out} (from {len(pool)} matching {sorted(src)})")
print(dict(counts))
