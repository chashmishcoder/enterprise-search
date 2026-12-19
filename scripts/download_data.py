"""Download EnterpriseRAG-Bench questions and per-source document slices.

    python scripts/download_data.py --sources slack confluence jira --max-slices 2

Data: https://github.com/onyx-dot-app/EnterpriseRAG-Bench (release assets). Slices hold up to
5,000 docs each; start with 1-2 slices per source and grow once the pipeline works.
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

REPO = "onyx-dot-app/EnterpriseRAG-Bench"
RAW = f"https://raw.githubusercontent.com/{REPO}/main"


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"skip {dest} (exists)")
        return
    print(f"get  {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/erb")
    ap.add_argument("--sources", nargs="+", default=["slack", "confluence", "jira"])
    ap.add_argument("--max-slices", type=int, default=1, help="per source; 0 = all")
    ap.add_argument("--all", action="store_true", help="download all_documents.zip instead")
    a = ap.parse_args()
    out = Path(a.out)
    fetch(f"{RAW}/questions.jsonl", out / "questions.jsonl")

    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/latest") as r:
        assets = {x["name"]: x["browser_download_url"] for x in json.load(r)["assets"]}
    if "extra_questions.jsonl" in assets:
        fetch(assets["extra_questions.jsonl"], out / "extra_questions.jsonl")
    if a.all:
        fetch(assets["all_documents.zip"], out / "all_documents.zip")
        return
    for src in a.sources:
        slices = sorted(
            (n for n in assets if re.fullmatch(rf"{src}_slice_\d+\.zip", n)),
            key=lambda n: int(re.search(r"(\d+)\.zip$", n).group(1)),
        )
        if not slices:
            print(f"no slices found for source '{src}'. Available: {sorted({n.split('_slice_')[0] for n in assets if '_slice_' in n})}")
        for n in slices[: a.max_slices or None]:
            fetch(assets[n], out / n)


if __name__ == "__main__":
    main()
