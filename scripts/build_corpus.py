"""Normalize raw ERB documents into one JSONL corpus, optionally subsampled.

    python scripts/build_corpus.py --sources slack confluence jira --max-docs 50000

Subsampling keeps every gold document of every question and every doc of --full-sources
(default confluence + jira, ~11K docs), then fills the budget with a seeded random sample of
the rest (Slack), so recall numbers stay honest while indexing stays cheap. Use --max-docs 0 for the full corpus.
"""
import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from entsearch.ingest.loader import _normalize

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw/erb")
ap.add_argument("--sources", nargs="+", default=["slack", "confluence", "jira"])
ap.add_argument("--max-docs", type=int, default=50000)
ap.add_argument("--full-sources", nargs="*", default=["confluence", "jira"],
                help="sources kept whole; the remaining budget is sampled from the others")
ap.add_argument("--ids", help="file of doc ids to keep (exact corpus reproduction); overrides sampling")
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--out", default="data/processed/corpus.jsonl")
a = ap.parse_args()

raw = Path(a.raw)
gold = set()
for qf in ("questions.jsonl", "extra_questions.jsonl"):
    if (raw / qf).exists():
        for line in (raw / qf).read_text().splitlines():
            if line.strip():
                gold.update(json.loads(line).get("expected_doc_ids") or [])

docs, bad = [], Counter()
for src in a.sources:
    files = sorted((raw / "generated_data/sources" / src).rglob("*.json"))
    for f in tqdm(files, desc=src):
        try:
            d = _normalize(json.loads(f.read_text()), src)
        except (json.JSONDecodeError, UnicodeDecodeError):
            d = None
        if d is None:
            bad[src] += 1
            continue
        docs.append(d)

rng = random.Random(a.seed)
if a.ids:
    # "source<TAB>doc_id" per line: a few dataset ids repeat across sources
    want = [tuple(line.split("\t")) for line in Path(a.ids).read_text().splitlines() if line.strip()]
    by_id: dict[tuple, list] = {}
    for d in docs:  # a couple of ids repeat even within a source; keep every copy
        by_id.setdefault((d.source_type, d.doc_id), []).append(d)
    missing = [i for i in want if i not in by_id]
    if missing:
        print(f"WARNING: {len(missing)} ids not found in raw data")
    docs = [by_id[i].pop(0) for i in want if by_id.get(i)]
elif a.max_docs and len(docs) > a.max_docs:
    full = set(a.full_sources or [])
    keep = [d for d in docs if d.doc_id in gold or d.source_type in full]
    rest = [d for d in docs if d.doc_id not in gold and d.source_type not in full]
    rng.shuffle(rest)
    keep += rest[: max(0, a.max_docs - len(keep))]
    docs = keep
if not a.ids:
    rng.shuffle(docs)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    for d in docs:
        f.write(json.dumps(asdict(d)) + "\n")
ids = {d.doc_id for d in docs}
print(f"wrote {len(docs)} docs to {a.out}: {dict(Counter(d.source_type for d in docs))}")
print(f"gold docs included: {len(ids & gold)} | skipped unparseable/empty: {dict(bad)}")
