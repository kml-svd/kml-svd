#!/usr/bin/env python3
"""List runs with their headline scores (percent), for monitoring a campaign.

    python3 scripts/summarize_runs.py [out/runs] [--match SUBSTRING]

A run is listed when it has config.json and metrics.json (complete) or
metrics.partial.json (some benchmarks done; marked with *).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlmcurv.scores import load_run  # noqa: E402

SHORT = {"ScienceQA_TEST": "SQA", "SEEDBench_IMG": "SEED", "POPE": "POPE", "TextVQA_VAL": "TextVQA"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", nargs="?", type=Path, default=Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs")))
    ap.add_argument("--match", default="")
    args = ap.parse_args()
    runs = [load_run(p) for p in sorted(args.root.iterdir()) if p.is_dir() and args.match in p.name]
    runs = [r for r in runs if r]
    for r in runs:
        scores = "  ".join(f"{SHORT.get(k, k)} {v:6.2f}" if v is not None else f"{SHORT.get(k, k)} ?"
                           for k, v in r["scores"].items())
        mark = "" if r["complete"] else "*"
        comp = r["metrics"].get("compress_seconds")
        comp = f"{comp / 60:5.1f} min" if comp else "      -  "
        print(f"{r['run'] + mark:52s} {r['variant']:38s} {str(r['ratio']):5s} s{r['seed']}  {comp}  {scores}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
