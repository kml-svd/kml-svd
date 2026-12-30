#!/usr/bin/env python3
"""Accuracy of compressed models on groups of questions defined by the uncompressed model.

    python3 scripts/image_dependence.py --fp16 RUN [--blind RUN] [--ref RUN] RUN [RUN ...] \
        [--benchmark ScienceQA_TEST] [--root out/runs]

With --blind (FP16 with every image replaced by gray, scripts/make_blind_images.py),
each question is `needs image` when FP16 answers it with the image and not
without, `text-solvable` when the blind model answers it, `unsolved` otherwise:
a compression that harms the visual pathway loses on `needs image` and not on
`text-solvable`. Without --blind, the groups are
`FP16 right` (accuracy there is what compression preserved) and `FP16 wrong`
(accuracy there is what calibration added: adaptation to the task, not
preservation). For each RUN: its accuracy on each group and, with --ref, the
paired difference from the reference on each group (exact McNemar test on the
discordant questions).
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paired_tests import binom_two_sided  # noqa: E402


def hits(root: Path, run: str, bench: str) -> dict:
    path = root / run / "per_question" / f"{bench}.json"
    if not path.exists():
        raise SystemExit(f"no {path}")
    return {k: int(v) for k, v in json.loads(path.read_text()).items()}


def groups(fp16: dict, blind: dict | None) -> dict:
    if blind is None:
        return {"FP16 right": {q for q in fp16 if fp16[q]}, "FP16 wrong": {q for q in fp16 if not fp16[q]}}
    common = set(fp16) & set(blind)
    return {
        "needs image": {q for q in common if fp16[q] and not blind[q]},
        "text-solvable": {q for q in common if blind[q]},
        "unsolved": {q for q in common if not fp16[q] and not blind[q]},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--blind", default=None)
    ap.add_argument("--ref", default=None, help="run the others are paired against")
    ap.add_argument("--benchmark", default="ScienceQA_TEST")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs")))
    ap.add_argument("--json", type=Path, default=None, help="write the table here as well")
    a = ap.parse_args()
    g = groups(hits(a.root, a.fp16, a.benchmark), hits(a.root, a.blind, a.benchmark) if a.blind else None)
    sizes = {k: len(v) for k, v in g.items()}
    print(f"{a.benchmark}: " + ", ".join(f"{k} {n}" for k, n in sizes.items()))
    ref = hits(a.root, a.ref, a.benchmark) if a.ref else None
    table = {"groups": sizes, "runs": {}}
    for run in ([a.ref] if a.ref else []) + [r for r in a.runs if r != a.ref]:
        h = hits(a.root, run, a.benchmark)
        row = {}
        cells = []
        for name, qs in g.items():
            qs = [q for q in qs if q in h]
            acc = 100 * sum(h[q] for q in qs) / len(qs) if qs else float("nan")
            row[name] = {"acc": acc, "n": len(qs)}
            cell = f"{name} {acc:6.2f}"
            if ref is not None and run != a.ref:
                qs = [q for q in qs if q in ref]
                b = sum(1 for q in qs if h[q] and not ref[q])
                c = sum(1 for q in qs if ref[q] and not h[q])
                diff = 100 * (b - c) / len(qs) if qs else float("nan")
                p = binom_two_sided(min(b, c), b + c)
                row[name].update({"diff": diff, "gain": b, "loss": c, "p": p})
                cell += f" ({diff:+.2f}, {b}/{c}, p={p:.3g})"
            cells.append(cell)
        table["runs"][run] = row
        print(f"  {run:44s} " + " | ".join(cells))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
