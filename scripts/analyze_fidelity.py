#!/usr/bin/env python3
"""Measured against predicted loss, from the --fidelity full runs (vlmcurv.fidelity).

    python3 scripts/analyze_fidelity.py ada-loss-<factors>-<model>-r0.5 [...]

For a head h of layer i, the factors X, G_h and their natural scale c_i (vlmcurv.fidelity.natural_scale) predict
the loss (1/2) c_i sum sigma^2 over the components that the truncation discards; the measured loss is
(1/2) sum_t (g_t^T dW x_t)^2 (token level) or (1/2) sum_n (sum_{t in n} g_t^T dW x_t)^2 (sequence level), on the
calibration sequences or on as many held-out ones, with dW the error of the truncation alone. The weights as deployed
also carry the rounding of the two thin factors to the model's 16 bits; their loss is kept apart ("deployed").
For a pair of directions a, b, orthonormal for the factors, the calibration ratio is the measured curvature over the
predicted one, c_i. Averaged over a basis of the outputs, it is the ratio of the input direction a (Theorem 1 and
Eq. kfacbias), here for the direction a of every singular component; averaged over the inputs, that of b.
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs"))
TYPES = ("image", "prompt", "response", "first")


def natural_scale(factors: str, tr_x: float, fro_x2: float, m: int, tokens: int) -> float:
    """As vlmcurv.fidelity.natural_scale, without its dependence on torch."""
    if factors in ("kl", "skl"):
        return 1.0 / (m * tr_x)
    if factors in ("nkp", "snkp"):
        return tr_x / fro_x2
    return 1.0 / tokens


def load(run: str) -> tuple[dict, dict] | None:
    d = RUNS / run
    if not (d / "fidelity.json").exists():
        return None
    info = json.loads((d / "fidelity.json").read_text())
    if "shape" not in info or not (d / "fidelity.npz").exists():      # the arrays come last: absent from a run under way
        return info, {}
    a = dict(np.load(d / "fidelity.npz"))
    if "kept" in a:                                                   # sum of sigma^2 over the discarded components
        a["pred_exact"] = (np.square(a["sigma"], dtype=np.float64) * ~a["kept"]).sum(-1)
    return info, a if "pred_exact" in a else {}


def scales(info: dict, a: dict) -> np.ndarray:
    """c_i per layer. LSVD's released code averages X over the prompt alone, so T counts the prompt's tokens."""
    f, n = info["method"]["factors"], a["cal_n"]
    tokens = int(n.sum() - (n[2] if f == "lsvd" else 0))
    return np.array([natural_scale(f, t, q, info["shape"]["m"], tokens) for t, q in zip(a["trX"], a["froX2"])])


def heads(info: dict, a: dict, where: str = "held", level: str = "tok", deployed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(predicted, measured) loss per layer and head: of the truncation alone, or of the weights as deployed."""
    c, name = scales(info, a)[:, None], where if deployed else f"{where}_exact"
    pred = 0.5 * c * (a["pred"] if deployed else a["pred_exact"])
    meas = 0.5 * (a[f"{name}_tok"].sum(1) if level == "tok" else a[f"{name}_seq"])
    return pred, meas * per_sample(info, where)


def per_sample(info: dict, where: str) -> float:
    """The held-out sums on the scale of the calibration's, from which the factors were summed."""
    return 1.0 if where == "cal" else info["samples"]["cal"] / info["samples"]["held"]


def directions(info: dict, a: dict, side: str = "in", where: str = "held") -> np.ndarray:
    """The calibration ratio of each singular component's input (or output) direction, averaged over a basis of the
    other side: (layers, heads, d). side "in_seq": of its input direction, for the gradients of whole sequences."""
    other = info["shape"]["m" if side == "out" else "d"]
    return a[f"{where}_dir_{side}"] / (other * scales(info, a)[:, None, None]) * per_sample(info, where)


def ratios(info: dict, a: dict, where: str = "held", level: str = "tok") -> np.ndarray:
    """The calibration ratio of every singular component: (layers, heads, d)."""
    return a[f"{where}_comp_{level}"] / scales(info, a)[:, None, None] * per_sample(info, where)


def quantiles(x: np.ndarray, q=(5, 25, 50, 75, 95)) -> list[float]:
    x = x[np.isfinite(x) & (x > 0)]
    return [float(v) for v in np.percentile(x, q)]


def allocation(info: dict, a: dict, keep: float = 0.5) -> dict[str, float]:
    """The held-out loss (sequence level, (1/2) sum sigma^2 kappa) of the components discarded at a parameter ratio, for
    four ways to rank them: LSVD's importance score, the surrogate's own (1/2) c sigma^2, the same rank for every head,
    and the held-out loss itself (the best possible). The budget is LSVD's: rho L d m / (d + m) components per head of
    Q, K and V on average, shared out within each of the three."""
    shape, c = info["shape"], scales(info, a)[:, None, None]
    s2, m, d, layers = a["sigma"] ** 2, shape["m"], shape["d"], shape["layers"]
    loss = 0.5 * s2 * a["held_comp_seq"] * info["samples"]["cal"] / info["samples"]["held"]
    rank = -np.broadcast_to(np.arange(d), s2.shape) + 1e-6 * np.random.default_rng(0).random(s2.shape)
    rules = {"score": s2 * a["cal_comp_seq"], "own": s2 * c, "uniform": rank, "best": loss}
    out = dict.fromkeys(rules, 0.0)
    start = 0
    for p in ("q_proj", "k_proj", "v_proj"):
        h = shape["heads"][p]
        part = slice(start, start + h)
        start += h
        kept = int(keep * layers * m * d / (m + d)) * h
        v = loss[:, part].ravel()
        for name, r in rules.items():
            drop = np.ones(v.size, bool)
            drop[np.argpartition(-r[:, part].ravel(), kept - 1)[:kept]] = False
            out[name] += float(v[drop].sum())
    return out


def leverage(info: dict, a: dict, where: str = "cal") -> dict[str, float] | None:
    """The mean of g_t^T G^-1 g_t / d over the tokens of each type, averaged over heads and layers (one over all
    tokens, for the factors of K-FAC): by Eq. kfacbias, the factor by which K-FAC misjudges a direction's loss."""
    if f"{where}_lev" not in a:
        return None
    n, lev = a[f"{where}_n"], a[f"{where}_lev"]                                    # (4,), (layers, 4, heads)
    T, d = a["cal_n"].sum(), info["shape"]["d"]
    per = lev.mean((0, 2)) / np.maximum(n, 1) * T / d
    text = lev[:, 1:3].sum(1).mean() / n[1:3].sum() * T / d
    return {**dict(zip(TYPES, per.tolist())), "text": float(text)}


def summary(run: str) -> dict | None:
    got = load(run)
    if got is None:
        return None
    info, a = got
    out = {"outputs": {k: v["summary"] for k, v in info["outputs"].items()}}
    if not a:
        return out
    for where in ("cal", "held", "own") if "own_exact_seq" in a else ("cal", "held"):       # own: see run_fidelity()
        for level in ("tok", "seq"):
            p, m = heads(info, a, where, level)
            _, dep = heads(info, a, where, level, deployed=True)
            ok = (p > 0) & (m > 0)                                        # a head may keep all of its components
            out[f"{where}_{level}"] = {"predicted": float(p.sum()), "measured": float(m.sum()), "deployed": float(dep.sum()),
                                       "head_ratio_quantiles": quantiles(m[ok] / p[ok]),
                                       "log10_spread": float(np.std(np.log10(m[ok] / p[ok]))),
                                       # the heads that the factors take for the most important, and those overestimated
                                       "top_head_ratio": float(np.median((m / np.where(ok, p, 1))[p >= np.quantile(p[ok], 0.95)])),
                                       "overestimated": float((m[ok] < 0.9 * p[ok]).mean())}
            if f"{where}_comp_{level}" in a:                          # the public repository leaves these arrays out
                r = ratios(info, a, where, level)
                out[f"{where}_{level}"] |= {"component_mean_per_head": quantiles(r.mean(-1)),
                                            "component_quantiles": quantiles(r)}
        for side in ("in", "out", "in_seq"):
            if f"{where}_dir_{side}" in a:                            # and those of the directions on the calibration data
                out[f"{where}_dir_{side}"] = quantiles(directions(info, a, side, where))
    out["leverage"] = leverage(info, a)
    if "held_comp_seq" in a:
        out["allocation"] = allocation(info, a)
    t = a["held_exact_tok"].sum((0, 2))
    out["held_loss_by_type"] = dict(zip(TYPES, (t / t.sum()).tolist()))
    err, ref = a["held_exact_err"].sum(2), a["held_ref"].sum(2)                 # per layer and token type
    out["relative_output_error"] = dict(zip(TYPES, (err / np.maximum(ref, 1e-30)).mean(0).tolist()))
    text = [TYPES.index("prompt"), TYPES.index("response")]
    out["relative_output_error"]["text"] = float((err[:, text].sum(1) / ref[:, text].sum(1)).mean())
    return out


def main() -> int:
    for r in sys.argv[1:]:
        print(Path(r).name, json.dumps(summary(Path(r).name), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
