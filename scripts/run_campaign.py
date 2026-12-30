#!/usr/bin/env python3
"""Run the runs of a campaign file one after another, skipping those already done.

    python scripts/run_campaign.py campaigns/<file>.txt [--runs-dir out/runs] [--only NAME ...] [--print]

Each non-comment line of a campaign file is `NAME <arguments of python -m vlmcurv.run>`;
the run writes <runs-dir>/NAME (config.json, env.json, metrics.json, per_question/,
predictions/). A run whose metrics.json exists is skipped, so an interrupted campaign
resumes where it stopped.

Runs of one model and configuration share their calibration factors through LSVD's
output directory (out/lsvd, or the campaign's --experiments-dir): the first run
computes them and the others reuse them, so keep the campaign's order, or chain the
jobs of one configuration on a scheduler. --print prints one command per run instead
of running it, to hand to a scheduler; on Slurm, for instance:

    python scripts/run_campaign.py campaigns/comparison.txt --print |
        while read -r cmd; do sbatch --gres=gpu:1 --cpus-per-task=2 --mem=48G --wrap "$cmd"; done
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_campaign(path: Path) -> list[tuple[str, list[str]]]:
    runs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, *args = shlex.split(line)
        runs.append((name, args))
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "out" / "runs")
    ap.add_argument("--only", nargs="+", default=None, help="run only these names")
    ap.add_argument("--print", action="store_true", help="print the commands instead of running them")
    a = ap.parse_args()
    todo = [(n, args) for n, args in read_campaign(a.campaign) if a.only is None or n in a.only]
    failed = []
    for name, args in todo:
        run_dir = a.runs_dir / name
        if (run_dir / "metrics.json").exists():
            print(f"done:    {name}", file=sys.stderr)
            continue
        cmd = [sys.executable, "-m", "vlmcurv.run", *args, "--run-dir", str(run_dir)]
        if a.print:
            print(shlex.join(cmd))
            continue
        print(f"running: {name}", file=sys.stderr, flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(name)
    if failed:
        print(f"{len(failed)} run(s) failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
