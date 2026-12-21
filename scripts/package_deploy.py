"""Package what the hosted demo needs from the machine that built the index (the GPU laptop):
the processed corpus and the cached document vectors for the deploy config.

    python scripts/package_deploy.py                      # -> deploy_bundle.tar.gz
    scp deploy_bundle.tar.gz ubuntu@<server-ip>:~/

The server never embeds the corpus (it has no GPU); it refuses to start if the vectors are missing
(ENTSEARCH_REQUIRE_VECTOR_CACHE=1), so this checks that the exact vector file the deploy config will
look for exists before packing it.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

sys.path[:0] = ["src", "."]

from entsearch.chunking import chunk_corpus  # noqa: E402
from entsearch.config import load_config  # noqa: E402
from entsearch.ingest import load_corpus  # noqa: E402
from entsearch.retrieval.factory import _cache_path  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/deploy/cloud_cpu.yaml")
    ap.add_argument("--out", default="deploy_bundle.tar.gz")
    a = ap.parse_args()
    cfg = load_config(a.config)
    corpus = Path(cfg["data"]["corpus"])
    docs = load_corpus(str(corpus), cfg["data"].get("source_types"), cfg["data"].get("max_docs"))
    ch = cfg.get("chunking", {})
    chunks = chunk_corpus(docs, ch.get("strategy", "structure"), size=ch.get("size", 512), overlap=ch.get("overlap", 0))
    vec = _cache_path(chunks, cfg, cfg["embeddings"]["model"])
    print(f"{len(docs):,} docs -> {len(chunks):,} chunks")
    if not vec.exists():
        sys.exit(f"Missing {vec}.\nBuild it first on the GPU, e.g. run the eval or the app once with "
                 f"configs/experiments/17_hybrid_bge_256_rerank_gpu.yaml (same chunking and embedder).")
    manifest = Path("deploy_manifest.txt")
    manifest.write_text("".join(f"{sha256(p)}  {p.as_posix()}\n" for p in (corpus, vec)), encoding="utf-8")
    with tarfile.open(a.out, "w:gz") as tar:
        for p in (corpus, vec, manifest):
            print(f"  + {p.as_posix()}  ({p.stat().st_size / 1e6:,.0f} MB)")
            tar.add(p, arcname=p.as_posix())
    manifest.unlink()
    print(f"Wrote {a.out} ({Path(a.out).stat().st_size / 1e6:,.0f} MB). Unpack it in the repo root on the server; "
          f"check with: sha256sum -c deploy_manifest.txt")


if __name__ == "__main__":
    main()
