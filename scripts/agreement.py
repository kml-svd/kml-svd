#!/usr/bin/env python3
"""How many of the uncompressed model's answers a compressed model keeps.

    python3 scripts/agreement.py --fp16 RUN [--ref RUN] RUN [RUN ...] \
        [--benchmark ScienceQA_TEST] [--root out/runs]

Reads predictions/<benchmark>.json (question index -> answer as written,
normalized by vlmcurv.run.normalize_answer) and per_question/<benchmark>.json
(hit 0/1). For each RUN, on the questions FP16 also answered: its accuracy, its
agreement with FP16 (the same answer), and the answers it changed, split into
right to wrong (FP16 right, RUN wrong), wrong to right, and wrong to another
wrong answer. With --ref, the paired difference of agreement from the reference
(exact McNemar test on the questions where one of the two agrees with FP16 and
the other does not).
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


def load(root: Path, run: str, bench: str) -> tuple[dict, dict]:
    pred = json.loads((root / run / "predictions" / f"{bench}.json").read_text())
    hit = {k: int(v) for k, v in json.loads((root / run / "per_question" / f"{bench}.json").read_text()).items()}
    return pred, hit


def summary(fp_pred: dict, fp_hit: dict, pred: dict, hit: dict) -> dict:
    keys = sorted(set(fp_pred) & set(pred) & set(hit))
    n = len(keys)
    agree = {k: int(pred[k] == fp_pred[k]) for k in keys}
    r2w = sum(1 for k in keys if fp_hit[k] and not hit[k])
    w2r = sum(1 for k in keys if not fp_hit[k] and hit[k])
    w2w = sum(1 for k in keys if not fp_hit[k] and not hit[k] and not agree[k])
    return {"n": n, "acc": 100 * sum(hit[k] for k in keys) / n, "agree": agree,
            "agreement": 100 * sum(agree.values()) / n,
            "r2w": 100 * r2w / n, "w2r": 100 * w2r / n, "w2w": 100 * w2w / n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--ref")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--benchmark", default="ScienceQA_TEST")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs")))
    args = ap.parse_args()
    fp_pred, fp_hit = load(args.root, args.fp16, args.benchmark)
    ref = summary(fp_pred, fp_hit, *load(args.root, args.ref, args.benchmark)) if args.ref else None
    print(f"{args.benchmark}: {len(fp_pred)} questions; FP16 accuracy {100 * sum(fp_hit.values()) / len(fp_hit):.2f}")
    print(f"  {'run':44s} {'acc':>6s} {'agree':>6s} {'R->W':>5s} {'W->R':>5s} {'W->W':>5s}")
    for run in ([args.ref] if args.ref else []) + [r for r in args.runs if r != args.ref]:
        s = summary(fp_pred, fp_hit, *load(args.root, run, args.benchmark))
        line = (f"  {run:44s} {s['acc']:6.2f} {s['agreement']:6.2f} "
                f"{s['r2w']:5.2f} {s['w2r']:5.2f} {s['w2w']:5.2f}")
        if ref is not None and run != args.ref:
            keys = set(s["agree"]) & set(ref["agree"])
            a = sum(1 for k in keys if s["agree"][k] and not ref["agree"][k])
            b = sum(1 for k in keys if ref["agree"][k] and not s["agree"][k])
            diff = 100 * (a - b) / len(keys)
            line += f"  agreement {diff:+.2f} vs ref ({a}/{b}, p={binom_two_sided(a, a + b):.3g})"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
