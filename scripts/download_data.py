"""Download EnterpriseRAG-Bench. The corpus lives in the repo itself under
generated_data/sources/<source>/ (~3.8 GB for all 9 sources), so we sparse-clone only the
sources you ask for.

    python scripts/download_data.py --sources slack confluence jira

Needs git. Data: https://github.com/onyx-dot-app/EnterpriseRAG-Bench
"""
import argparse
import subprocess
from pathlib import Path

REPO = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"


def git(*args: str, cwd: Path | None = None) -> None:
    print("+ git", " ".join(args))
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/erb")
    ap.add_argument("--sources", nargs="+", default=["slack", "confluence", "jira"])
    a = ap.parse_args()
    out = Path(a.out)
    if not (out / ".git").exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(out))
    paths = ["questions.jsonl", "extra_questions.jsonl"] + [f"generated_data/sources/{s}" for s in a.sources]
    git("sparse-checkout", "set", "--no-cone", *paths, cwd=out)
    for s in a.sources:
        n = sum(1 for _ in (out / "generated_data/sources" / s).rglob("*.json"))
        print(f"{s}: {n} documents")


if __name__ == "__main__":
    main()
