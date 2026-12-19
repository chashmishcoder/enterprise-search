import math

from evals import metrics as M


def test_recall_dedupes_chunks_to_docs():
    retrieved = ["a", "a", "b", "c"]
    assert M.recall_at_k(retrieved, ["b", "c"], 2) == 0.5
    assert M.recall_at_k(retrieved, ["b", "c"], 3) == 1.0


def test_mrr():
    assert M.mrr(["x", "y", "g"], ["g"]) == 1 / 3
    assert M.mrr(["x"], ["g"]) == 0.0
    assert math.isnan(M.mrr(["x"], []))


def test_context_precision_rewards_gold_first():
    assert M.context_precision(["g", "x", "x"], ["g"]) == 1.0
    assert M.context_precision(["x", "x", "g"], ["g"]) == 1 / 3


def test_ndcg_perfect():
    assert M.ndcg_at_k(["a", "b"], ["a", "b"], 10) == 1.0


def test_percentile():
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3
    assert M.percentile([10], 99) == 10
