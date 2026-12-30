#!/usr/bin/env python3
"""Curvature diagnostics of a calibration pass, per layer, projection and modality.

    python3 scripts/analyze_diagnostics.py out/runs/<run>/ [...] [--out results/diagnostics.csv]

Reads diagnostics_pass0.pt, written by a run with --diagnostics: per layer, the
token counts and the sums of ||x||^2, ||g||^2 and ||x||^2 ||g||^2 for each token
type (0 image, 1 prompt text, 2 response) and each of q/k/v. Since
Tr[(g g^T) (x) (x x^T)] = ||g||^2 ||x||^2, the last sum is each type's share of
the trace of the token-level Fisher. The diagnostics also hold the
per-sample (sequence-level) trace ||sum_t x_t^T g_t||_F^2 split into blocks of
token types; the token-level trace is its diagonal, and a type's coherence is
its block over its token-level trace (1 for tokens whose contributions are
uncorrelated within a sample, up to the number of such tokens when they agree).

Trace mismatch of a Kronecker factorization with factors built as sums over
token sets A (input) and B (gradient), normalized as a product of means:
    eta = N * Tr F / ( Tr G_B * Tr X_A * N / |A| )      (Tr G_B = sum_B ||g||^2)
K-FAC on the same tokens has A = B = all tokens, so eta - 1 is the normalized
covariance of ||x||^2 and ||g||^2 across tokens; LSVD's factors have A = image
and prompt tokens. A constant eta is harmless (a common scale); its spread
across layers is what makes singular values incomparable between them.

They hold too, for every pass, the sampling variance of each
unit-trace factor (`X.var`, against its squared norm `X.fro2hat`), and in the
reweighted passes (diagnostics_pass1.pt, ...) the image tokens' share of the
reweighted input factor's trace, the effective number of tokens under the
weights, and the Ledoit-Wolf intensity toward pass 0's K-FAC factor (`X.alpha`).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

TYPES = {0: "image", 1: "prompt", 2: "response"}
PROJ = ("q_proj", "k_proj", "v_proj")


def layer_rows(run: Path, diag: list) -> list[dict]:
    rows = []
    for i, d in enumerate(diag):
        if not d:
            continue
        n = {m: d.get(f"n.{m}", 0) for m in TYPES}
        x2 = {m: d.get(f"x2.{m}", 0.0) for m in TYPES}
        N, X2 = sum(n.values()), sum(x2.values())
        for p in PROJ:
            g2 = {m: d.get(f"{p}.g2.{m}", 0.0) for m in TYPES}
            f = {m: d.get(f"{p}.x2g2.{m}", 0.0) for m in TYPES}
            G2, F = sum(g2.values()), sum(f.values())
            row = {"run": run.name, "layer": i, "proj": p, "tokens": N}
            for m, name in TYPES.items():
                row[f"share_tokens_{name}"] = n[m] / N if N else float("nan")
                row[f"share_x2_{name}"] = x2[m] / X2 if X2 else float("nan")
                row[f"share_g2_{name}"] = g2[m] / G2 if G2 else float("nan")
                row[f"share_fisher_{name}"] = f[m] / F if F else float("nan")
            seq = {k: d.get(f"{p}.seq.{k}") for k in ("00", "01", "02", "11", "12", "22")}
            if all(v is not None for v in seq.values()):
                S = sum(seq.values())
                for k, v in seq.items():
                    names = TYPES[int(k[0])] + ("" if k[0] == k[1] else "_" + TYPES[int(k[1])])
                    row[f"seq_share_{names}"] = v / S if S else float("nan")
                for m, name in TYPES.items():
                    row[f"coherence_{name}"] = seq[f"{m}{m}"] / f[m] if f[m] else float("nan")
                row["seq_over_token_total"] = S / F if F else float("nan")
            a = n[0] + n[1]
            row["eta_kfac_same_tokens"] = N * F / (G2 * X2) if G2 and X2 else float("nan")
            row["eta_prompt_only_x"] = N * F / (G2 * (x2[0] + x2[1]) * N / a) if G2 and a else float("nan")
            rows.append(row)
    return rows


def pass_rows(run: Path, k: int, diag: list) -> list[dict]:
    """Per layer, one pass: the factors' relative sampling noise and, for a
    reweighted pass, the reweighting's image share, effective tokens and shrinkage."""
    rows = []
    for i, d in enumerate(diag):
        if not d:
            continue
        row = {"run": run.name, "pass": k, "layer": i}
        if "X.var" in d:
            row["x_rel_noise"] = d["X.var"] / d["X.fro2hat"]
        if "X.alpha" in d:
            row["x_alpha"] = d["X.alpha"]
            row["x_dist2_over_norm2"] = d["X.dist2_kfac"] / d["X.fro2hat"]
        for p in PROJ:
            if f"G.{p}.var" in d:
                v, f = d[f"G.{p}.var"], d[f"G.{p}.fro2hat"]
                row[f"g_rel_noise_{p}"] = statistics.mean(a / b for a, b in zip(v, f) if b)
            if f"G.{p}.alpha" in d:
                row[f"g_alpha_{p}"] = statistics.mean(d[f"G.{p}.alpha"])
        if "w.sum" in d:                                   # token-level weights
            e = {m: d.get(f"wx2.{m}", 0.0) for m in TYPES}
            E = sum(e.values())
            for m, name in TYPES.items():
                row[f"rw_share_{name}"] = e[m] / E if E else float("nan")
            n_samples = d.get("X.n") or 1
            row["w_eff_tokens_per_sample"] = d["w.sum"] ** 2 / d["w.sq"] / n_samples if d["w.sq"] else float("nan")
            row["tokens_per_sample"] = sum(d.get(f"n.{m}", 0) for m in TYPES) / n_samples
            if "w.pos0" in d and d["w.sum"]:               # the first token (attention sink), each sample's heaviest
                row["w_pos0_share"] = d["w.pos0"] / d["w.sum"]
                row["w_top1_share"] = d["w.top1"] / d["w.sum"]
        elif any(k2.startswith("wx2.") for k2 in d):       # sequence-level kernel
            blocks = {k2[4:]: v for k2, v in d.items() if k2.startswith("wx2.")}
            E = sum(blocks.values())
            row["rw_share_image"] = blocks.get("00", 0.0) / E if E else float("nan")
            row["rw_share_image_cross"] = (blocks.get("01", 0.0) + blocks.get("02", 0.0)) / E if E else float("nan")
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for key in ("eta_kfac_same_tokens", "eta_prompt_only_x"):
        vals = [r[key] for r in rows if r[key] == r[key]]
        if vals:
            med = statistics.median(vals)
            out[key] = {"median": med, "min_over_median": min(vals) / med, "max_over_median": max(vals) / med,
                        "cv": statistics.pstdev(vals) / statistics.mean(vals)}
    for key in sorted({k for r in rows for k in r if k.startswith(("seq_share_", "coherence_", "seq_over"))}):
        vals = [r[key] for r in rows if key in r and r[key] == r[key]]
        if vals:
            out[key] = {"mean": statistics.mean(vals), "min": min(vals), "max": max(vals)}
    for name in TYPES.values():
        for kind in ("tokens", "x2", "g2", "fisher"):
            vals = [r[f"share_{kind}_{name}"] for r in rows if r[f"share_{kind}_{name}"] == r[f"share_{kind}_{name}"]]
            if vals:
                out[f"share_{kind}_{name}"] = {"mean": statistics.mean(vals), "min": min(vals), "max": max(vals)}
    return out


def summarize_passes(rows: list[dict]) -> dict:
    out = {}
    for k in sorted({r["pass"] for r in rows}):
        sel = [r for r in rows if r["pass"] == k]
        keys = sorted({key for r in sel for key in r if key not in ("run", "pass", "layer")})
        out[f"pass{k}"] = {}
        for key in keys:
            vals = [r[key] for r in sel if key in r and r[key] == r[key]]
            if vals:
                out[f"pass{k}"][key] = {"mean": statistics.mean(vals), "min": min(vals), "max": max(vals)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="per-layer CSV")
    args = ap.parse_args()
    all_rows, summary = [], {}
    for run in args.runs:
        path = run / "diagnostics_pass0.pt"
        if not path.exists():
            print(f"skip {run}: no {path.name}", file=sys.stderr)
            continue
        diag0 = torch.load(path, map_location="cpu")
        rows = layer_rows(run, diag0)
        all_rows += rows
        summary[run.name] = summarize(rows)
        prow = []
        for k in range(0, 10):
            pk = run / f"diagnostics_pass{k}.pt"
            if not pk.exists():
                break
            dk = diag0 if k == 0 else torch.load(pk, map_location="cpu")
            if k > 0:                                      # token counts live in pass 0's records
                for d, d0 in zip(dk, diag0):
                    if d and d0:
                        for m in TYPES:
                            d.setdefault(f"n.{m}", d0.get(f"n.{m}", 0))
            prow += pass_rows(run, k, dk)
        if prow and any(len(r) > 3 for r in prow):
            summary[run.name]["passes"] = summarize_passes(prow)
    if args.out and all_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
