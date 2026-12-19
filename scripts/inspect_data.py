"""Print raw field names per source and how the loader normalizes a sample doc.
Run this once after downloading and adjust the key lists in src/entsearch/ingest/loader.py."""
import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from entsearch.ingest.loader import _normalize, _records_from_bytes, _source_from_name

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default="data/raw/erb")
ap.add_argument("--per-file", type=int, default=200)
a = ap.parse_args()

for z in sorted(Path(a.path).glob("*.zip")):
    keys, n, example = Counter(), 0, None
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist()[: a.per_file]:
            if info.is_dir():
                continue
            for rec in _records_from_bytes(info.filename, zf.read(info)):
                keys.update(rec.keys())
                n += 1
                example = example or rec
    print(f"\n=== {z.name}: {n} records sampled")
    print("fields:", dict(keys.most_common()))
    if example:
        print("raw example:", json.dumps(example, default=str)[:800])
        doc = _normalize(example, _source_from_name(z.name))
        print("normalized:", doc and {"doc_id": doc.doc_id, "source": doc.source_type, "title": doc.title,
                                      "meta": doc.metadata, "text": doc.text[:300]})
