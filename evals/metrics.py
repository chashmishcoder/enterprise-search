"""Retrieval and generation metrics. Pure functions, unit-tested in tests/test_metrics.py.

Retrieval is scored at the document level (a chunk counts as a hit for its parent doc), because
the gold labels in EnterpriseRAG-Bench are document ids.
"""
from __future__ import annotations

import statistics


def dedupe_docs(doc_ids: list[str]) -> list[str]:
    seen, out = set(), []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def recall_at_k(retrieved_docs: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    top = set(dedupe_docs(retrieved_docs)[:k])
    return len(top & set(gold)) / len(set(gold))


def hit_at_k(retrieved_docs: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    return float(bool(set(dedupe_docs(retrieved_docs)[:k]) & set(gold)))


def mrr(retrieved_docs: list[str], gold: list[str]) -> float:
    if not gold:
        return float("nan")
    g = set(gold)
    for i, d in enumerate(dedupe_docs(retrieved_docs)):
        if d in g:
            return 1.0 / (i + 1)
    return 0.0


def context_precision(context_docs: list[str], gold: list[str]) -> float:
    """Share of chunks passed to the generator that come from a gold doc (rank-weighted, RAGAS style)."""
    if not gold or not context_docs:
        return float("nan")
    g = set(gold)
    rel = [1.0 if d in g else 0.0 for d in context_docs]
    if not any(rel):
        return 0.0
    precs = [sum(rel[: i + 1]) / (i + 1) for i, r in enumerate(rel) if r]
    return sum(precs) / sum(rel)


def ndcg_at_k(retrieved_docs: list[str], gold: list[str], k: int) -> float:
    import math

    if not gold:
        return float("nan")
    g = set(gold)
    docs = dedupe_docs(retrieved_docs)[:k]
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(docs) if d in g)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg


def citation_precision(cited_docs: list[str], gold: list[str]) -> float:
    """Of the docs the answer cites, how many are gold docs."""
    if not cited_docs or not gold:
        return float("nan")
    return len(set(cited_docs) & set(gold)) / len(set(cited_docs))


def citation_recall(cited_docs: list[str], gold: list[str]) -> float:
    if not gold:
        return float("nan")
    return len(set(cited_docs) & set(gold)) / len(set(gold))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    idx = (len(xs) - 1) * p / 100
    lo, hi = int(idx), min(int(idx) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def nanmean(values: list[float]) -> float:
    xs = [v for v in values if v == v]  # drop NaN
    return statistics.fmean(xs) if xs else float("nan")
