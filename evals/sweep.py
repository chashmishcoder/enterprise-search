"""Run several configs back to back: python -m evals.sweep configs/experiments/*.yaml --no-generate"""
import argparse

from evals.harness import run

ap = argparse.ArgumentParser()
ap.add_argument("configs", nargs="+")
ap.add_argument("--limit", type=int)
ap.add_argument("--judge", action="store_true")
ap.add_argument("--no-generate", action="store_true")
a = ap.parse_args()
for c in a.configs:
    run(c, limit=a.limit, judge=a.judge, no_generate=a.no_generate)
