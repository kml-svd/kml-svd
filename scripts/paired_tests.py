#!/usr/bin/env python3
"""Paired comparison of two runs on the same questions.

    python3 scripts/paired_tests.py RUN_A RUN_B [RUN_A2 RUN_B2 ...] [--root out/runs]

For every benchmark both runs have in per_question/: the two accuracies, the
discordant counts (A right and B wrong, and the reverse), the exact McNemar test
(two-sided binomial test on the discordant pairs) and a 95% confidence interval
for the paired difference of accuracies (normal approximation on the
per-question differences).
"""

from __future__ import annotations

import argparse
import os
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided p-value of k successes in n trials at p = 1/2: both tails, from min(k, n - k) outwards."""
    tail, c = 0, 1                                                                 # c: the binomial coefficient (n, i)
    for i in range(min(k, n - k) + 1):
        tail += c
        c = c * (n - i) // (i + 1)
    return min(1.0, 2 * tail / 2 ** n)


def compare(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    n = len(keys)
    d = [a[k] - b[k] for k in keys]
    n10, n01 = sum(1 for x in d if x == 1), sum(1 for x in d if x == -1)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    half = 1.96 * math.sqrt(var / n)
    return {"n": n, "acc_a": 100 * sum(a[k] for k in keys) / n, "acc_b": 100 * sum(b[k] for k in keys) / n,
            "diff": 100 * mean, "ci95": (100 * (mean - half), 100 * (mean + half)),
            "a_only": n10, "b_only": n01, "p_mcnemar": binom_two_sided(n10, n10 + n01)}


def load(root: Path, run: str) -> dict:
    d = root / run / "per_question"
    return {p.stem: {k: int(v) for k, v in json.loads(p.read_text()).items()} for p in d.glob("*.json")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs")))
    args = ap.parse_args()
    if len(args.runs) % 2:
        ap.error("give runs in pairs")
    for ra, rb in zip(args.runs[::2], args.runs[1::2]):
        A, B = load(args.root, ra), load(args.root, rb)
        for bench in sorted(set(A) & set(B)):
            c = compare(A[bench], B[bench])
            print(f"{bench:16s} {ra} vs {rb}: {c['acc_a']:.2f} vs {c['acc_b']:.2f}, "
                  f"diff {c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}], "
                  f"discordant {c['a_only']}/{c['b_only']}, McNemar p = {c['p_mcnemar']:.4f} (n = {c['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
