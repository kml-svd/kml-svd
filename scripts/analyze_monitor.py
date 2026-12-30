#!/usr/bin/env python3
"""The KL objective across calibration passes, and how many samples each weighting rests on.

    python3 scripts/analyze_monitor.py out/runs/<run> [...] [--out results/monitor.json]

Reads monitor.json (vlmcurv.run --monitor). For the factors X, G_b of one pass, with the
heads b of a layer's Q, K and V projections sharing X, the KL divergence between the
Gaussians N(0, F_b / T) and N(0, c_b X (x) G_b), at the best scale c_b of each head, is
up to a constant that depends on the data alone

    KL_b = (md / 2) [ log(S_b / (T m d)) + logdet(X) / m + logdet(G_b) / d ],
    S_b  = sum_t (x_t^T X^-1 x_t) (g_tb^T G_b^-1 g_tb),

with unit-trace X and G_b. For the curvature of whole sequences (--factors skl), the sum is over the N
sequences, S_b = sum_n Tr(X^-1 Gamma_n^T G_b^-1 Gamma_n), and N takes the place of T. The layer's objective is the mean of KL_b / (md) over its heads,
weighted by the traces of the first pass's gradient factors (K-FAC's), which are fixed: one
objective for every pass. The run's objective is the mean over layers, reported as the
difference from the first pass, in nats per entry of the m x d weight gradient. The
unweighted mean over heads (the plain likelihood) is given beside it.

The effective number of samples is (sum_n W_n)^2 / sum_n W_n^2, with W_n the total weight of
sample n's tokens in the input factor, per layer; the effective number of tokens is the same
with the tokens' own weights.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

PROJ = ("q_proj", "k_proj", "v_proj")


def layer_objectives(rec: dict, m: int, d: int, omega: list[dict]) -> list[tuple[float, float]]:
    """Per layer, the objective of a pass's reference factors: (weighted, unweighted) mean over heads."""
    out = []
    for lay, ld, w in zip(rec["layers"], rec["logdets_of_references"], omega):
        T, num, den, plain = lay.get("sequences") or lay["tokens"], 0.0, 0.0, []
        for p in PROJ:
            for s, g, o in zip(lay[f"S.{p}"], ld[f"G.{p}"], w[p]):
                kl = 0.5 * (math.log(s / (T * m * d)) + ld["X"] / m + g / d)
                num, den = num + o * kl, den + o
                plain.append(kl)
        out.append((num / den, statistics.mean(plain)))
    return out


def effective_samples(rec: dict) -> list[float]:
    """Per layer, (sum W_n)^2 / sum W_n^2 over the samples' total input weights."""
    return [sum(lay["w"]) ** 2 / sum(x * x for x in lay["w"]) for lay in rec["layers"] if lay["w"]]


def effective_tokens(rec: dict) -> list[float]:
    """Per layer, the effective number of tokens per sample under the pass's weights."""
    return [sum(lay["w"]) ** 2 / lay["w2"] / len(lay["w"]) for lay in rec["layers"] if lay["w"]]


def analyze(mon: dict, base: dict | None = None) -> dict:
    """base: the monitor of a KL run on the same samples, whose first pass is the K-FAC reference."""
    m, d, passes = mon["m"], mon["d"], mon["passes"]
    omega = passes[0]["traces"]
    out = {"factors": mon["factors"], "steps": mon["steps"], "seed": mon["seed"], "m": m, "d": d,
           "samples": max((len(lay["w"]) for r in passes for lay in r["layers"]), default=0)}
    ref = mon if base is None else base
    first = next(r for r in ref["passes"] if "logdets_of_references" in r)
    zero = layer_objectives(first, m, d, ref["passes"][0]["traces"])
    series = {}
    for r in passes:
        if "logdets_of_references" not in r:
            continue
        k = r["pass"] - 1                                    # the factors evaluated come from the pass before
        obj = layer_objectives(r, m, d, omega)
        series[k] = {"objective": statistics.mean(a - z for (a, _), (z, _) in zip(obj, zero)),
                     "objective_unweighted": statistics.mean(a - z for (_, a), (_, z) in zip(obj, zero)),
                     "per_layer": [a - z for (a, _), (z, _) in zip(obj, zero)]}
    out["objective"] = series
    if mon["factors"] in ("kl", "skl") and len(series) > 1:
        ks = sorted(series)
        steps = [[b - a for a, b in zip(series[i]["per_layer"], series[j]["per_layer"])] for i, j in zip(ks, ks[1:])]
        out["layers"] = len(zero)
        out["layers_decreasing"] = [sum(x < 0 for x in s) for s in steps]
        last = series[ks[-1]]["objective"]
        out["share_of_decrease"] = {k: series[k]["objective"] / last for k in ks} if last else None
    out["weights"] = {}
    for r in passes:
        if r["pass"] == 0 or r.get("evaluation_only") or not r["layers"][0]["w"]:
            continue
        es, et = effective_samples(r), effective_tokens(r)
        top = [max(lay["w"]) / sum(lay["w"]) for lay in r["layers"]]
        out["weights"][r["pass"]] = {
            "effective_samples": {"mean": statistics.mean(es), "min": min(es), "max": max(es)},
            "effective_tokens_per_sample": {"mean": statistics.mean(et), "min": min(et), "max": max(et)},
            "heaviest_sample_share": {"mean": statistics.mean(top), "min": min(top), "max": max(top)}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--base", type=Path, default=None, help="a KL run on the same samples (for a Frobenius run)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    base = json.loads((args.base / "monitor.json").read_text()) if args.base else None
    res = {run.name: analyze(json.loads((run / "monitor.json").read_text()), base) for run in args.runs}
    text = json.dumps(res, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text if not args.out else f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
