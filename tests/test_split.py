"""dev/test split: deterministic, disjoint, covers everything, every type in both halves."""
from collections import Counter
from types import SimpleNamespace

from evals.harness import split_questions


def _qs():
    types = ["basic"] * 9 + ["semantic"] * 6 + ["info_not_found"] * 4
    return [SimpleNamespace(question_id=f"q{i}", question_type=t) for i, t in enumerate(types)]


def test_split_disjoint_complete_stratified():
    qs = _qs()
    dev, test = split_questions(qs, "dev"), split_questions(qs, "test")
    ids = lambda xs: {q.question_id for q in xs}
    assert not ids(dev) & ids(test) and ids(dev) | ids(test) == ids(qs)
    cd, ct = Counter(q.question_type for q in dev), Counter(q.question_type for q in test)
    for t, n in Counter(q.question_type for q in qs).items():
        assert cd[t] >= 1 and ct[t] >= 1 and abs(cd[t] - ct[t]) <= 1
    assert ids(split_questions(_qs(), "dev")) == ids(dev)  # deterministic
    assert split_questions(qs, "all") == qs
