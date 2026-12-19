"""The whole harness runs offline on the sample corpus."""
from evals.harness import run


def test_sample_run(tmp_path, monkeypatch):
    import evals.harness as H

    monkeypatch.setattr(H, "RESULTS_DIR", tmp_path)
    s = run("configs/sample.yaml")
    assert s["n_q"] == 12
    assert s["recall@10"] > 0.8
    assert s["citation_valid"] == 1.0
    assert (tmp_path / "results.md").exists()
