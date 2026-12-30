#!/usr/bin/env python3
"""The paper's figures, from the outputs of the runs.

    python3 scripts/make_paper_figures.py [--dir paper/figures]

tokens.pdf: the weight of every token of one calibration problem in the input factor under the three criteria, and the
image tokens' share of the tokens, of the curvature and of the input factor for every model.

predicted.pdf: the loss that a head's truncation causes against the loss that its factors predicted, on held-out
sequences at 50%, for the averages of K-FAC, the Frobenius-nearest and the KL-nearest product of single tokens, and for
KML-SVD, whose factors stand for whole responses: every head of one model, and the spread of the ratio over the input
directions and over the heads of every model.

ratios.pdf: over the parameter ratio, the answers that compression changes on ScienceQA-IMG and the KL divergence
per token on held-out answers and image descriptions, one column per model.

supp_curvature.pdf (supplement): per layer, the image tokens' share of the calibration tokens and of the Fisher
information of the Q, K and V projections, one panel per model.

A point whose run has not finished is left out.

Colors: four categorical colors and a dark violet (OKLab distance between the colors of a
figure 10 or more, also with simulated color-vision deficiencies); one color per method over all figures. Aqua and yellow
are below 3:1 on white, so line style, marker or a direct label always repeats what the color says, also for grayscale
print. The figures are drawn at the width of the text, 345 pt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_runs as P  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#4a3aa7"
# kl: the KL-nearest factors of single tokens, the token-level fit among the compressed models
STYLE = {P.METHOD: dict(color=BLUE, ls="-", marker="o", label="KML-SVD"),
         "kl": dict(color=VIOLET, ls=(0, (1.2, 1.2)), marker="v", label="KL-nearest"),
         "lsvd": dict(color=ORANGE, ls="--", marker="s", label="LSVD"),
         "kfac": dict(color=AQUA, ls="-.", marker="^", label="K-FAC"),
         "nkp": dict(color=YELLOW, ls=":", marker="D", label="Frobenius-nearest")}
WIDTH = 345 / 72.27                                      # inches: the text width of the manuscript
RC = {"font.size": 7.5, "font.family": "serif", "font.serif": ["STIXGeneral"],
      "mathtext.fontset": "stix", "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
      "ytick.color": "#52514e", "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
      "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42}
INK, MUTED = "#0b0b0b", "#52514e"


PROJ = {"q_proj": dict(color=BLUE, label="Q", ls="-"), "k_proj": dict(color=ORANGE, label="K", ls="--"),
        "v_proj": dict(color=AQUA, label="V", ls="-.")}


def tokens_figure(out: Path, model: str = "llava15_7b") -> int:
    """Left: the weight of every token of the first calibration problem in the input factor X, over the mean weight, in
    the last pass of the two weighted fits (--token-weights, mean over the layers); the averages of K-FAC weigh every
    token the same. Right: the image tokens' share of the tokens, of the curvature, and of X for the three fits, for
    every model (means over the layers), as in Table s-diagnostics."""
    import json
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update(RC)
    w, types = None, None
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 1.95), width_ratios=[1.45, 1], layout="constrained")
    n = 0
    for k in ("nkp", "kl"):
        path = P.RUNS / f"ada-tok-{k}-{model}" / "token_weights.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text())["passes"][-1]
        w, types = np.mean(rec["weights"], axis=0), np.array(rec["types"])
        ax.plot(np.arange(1, w.size), w[1:], ls="", marker=STYLE[k]["marker"], ms=1.5, mew=0, color=STYLE[k]["color"],
                alpha=0.75, zorder=3)
        ax.plot([0], w[:1], ls="", marker=STYLE[k]["marker"], ms=4.2, mew=0.6, mec=INK, color=STYLE[k]["color"],
                zorder=4, clip_on=False)
        n += w.size
    ax.axhline(1, color=AQUA, ls="-.", lw=1.1, zorder=2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(numticks=8))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
    if types is not None:
        image = types == 0
        edges = [0] + [i for i in range(1, types.size) if image[i] != image[i - 1]] + [types.size]
        for a, b in zip(edges, edges[1:]):
            if image[a]:
                ax.axvspan(a, b, color="#efeeea", lw=0, zorder=0)
            if b - a > 0.1 * types.size:
                ax.annotate("image tokens" if image[a] else "text", ((a + b) / 2, 1.02), ha="center", va="bottom",
                            xycoords=("data", "axes fraction"), fontsize=7, color=MUTED)
        ax.annotate("first token", (0, w[0]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7,
                    color=MUTED)
        ax.set_xlim(-0.012 * types.size, types.size)
    ax.set_xlabel("Token of the sequence")
    ax.set_ylabel("Weight in $X$ / mean weight")
    ax.spines[["top", "right"]].set_visible(False)
    # the shares, one row per model
    marks = [("tokens", dict(marker="o", mfc="white", mec=MUTED, color=MUTED), "tokens"),
             ("fisher", dict(marker="|", mec=INK, color=INK, mew=1.4, ms=6.5), "curvature"),
             ("kfac", dict(marker="^", color=AQUA, mec=AQUA), "K-FAC"),
             ("nkp", dict(marker="D", color=YELLOW, mec=YELLOW, ms=3), "Frobenius-nearest"),
             ("kl", dict(marker="v", color=VIOLET, mec=VIOLET), "KL-nearest")]
    for j, m in enumerate(P.ALL_MODELS):
        got = {"tokens": P.diag_value(P.PASS0_DIAG[m], "share_tokens_image"),
               "fisher": P.diag_value(P.PASS0_DIAG[m], "share_fisher_image"),
               "kfac": P.diag_value(P.PASS0_DIAG[m], "share_x2_image"),
               "nkp": P.diag_value(P.NKP_DIAG[m], "rw_share_image", 2), "kl": P.diag_value(P.KL_DIAG[m], "rw_share_image", 2)}
        bx.axhline(j, color="#e4e3df", lw=0.5, zorder=0)
        for key, st, _ in marks:
            if got[key] is not None:
                bx.plot([100 * got[key]], [j], ls="", **({"ms": 3.6, "mew": 0.8} | st), zorder=3)
                n += 1
    bx.set_xscale("log")
    bx.set_xlim(0.3, 130)
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bx.minorticks_off()
    bx.set_ylim(len(P.ALL_MODELS) - 0.5, -0.5)
    bx.set_yticks(range(len(P.ALL_MODELS)), [P.LABEL[m] for m in P.ALL_MODELS], color=INK)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Share of the image tokens (%)")
    bx.spines[["top", "right", "left"]].set_visible(False)
    keys = [Line2D([], [], color=AQUA, ls="-.", lw=1.1, marker="^", ms=3.6, label="K-FAC")]
    keys += [Line2D([], [], ls="", **({"ms": 3.6, "mew": 0.8} | st), label=label)
             for key, st, label in [marks[3], marks[4], marks[0], marks[1]]]
    fig.legend(handles=keys, loc="outside lower center", ncol=5, frameon=False, handletextpad=0.4, columnspacing=1.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    return n


def curvature_figure(out: Path) -> int:
    """Per layer, at the first calibration pass: the image tokens' share of the tokens (gray, dotted) and of
    the trace of the token-level Fisher of the Q, K and V projections, one panel per model, log scale."""
    import csv
    from matplotlib.ticker import FuncFormatter
    # Per-layer shares from results/curvature_layers.csv (scripts/export_layer_diagnostics.py)
    table: dict = {}
    with open(P.ROOT / "results" / "curvature_layers.csv", newline="") as f:
        for r in csv.DictReader(f):
            row = {k: float(v) for k, v in r.items() if k.startswith("share_") and v != "nan"}
            table.setdefault(r["model"], {})[(int(r["layer"]), r["proj"])] = row
    models = [m for m in P.ALL_MODELS if m in table]
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH, 1.6), sharey=True, layout="constrained")
    n = 0
    for ax, m in zip(axes, models):
        by = table[m]
        layers = sorted({layer for layer, _ in by})
        pct = lambda key, p="q_proj": [max(100 * by[(l, p)][key], 1e-2) for l in layers]  # noqa: E731
        ax.plot(layers, pct("share_tokens_image"), color=MUTED, lw=1.0, ls=":", label="of the tokens")
        for p, st in PROJ.items():
            ax.plot(layers, pct("share_fisher_image", p), color=st["color"], ls=st["ls"], lw=1.0,
                    label=f"of the curvature, {st['label']}")
        n += 1
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 100)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(layers[0], layers[-1])
        ax.set_xticks([0, 15, 30][: 1 + layers[-1] // 15])
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(P.LABEL[m].replace(" ", "\n"), fontsize=7.5, color=INK, pad=3)
        ax.set_xlabel("Layer")
        ax.tick_params(axis="both", pad=1.5)
    axes[0].set_ylabel("Image tokens' share (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, handletextpad=0.5, columnspacing=1.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})   # no timestamp: a rebuild is byte-identical
    plt.close(fig)
    return n


def predicted_figure(out: Path, model: str = "llava15_7b") -> int:
    """Top: every head of one model, measured against predicted loss, one panel per criterion for the curvature of single
    tokens, and one for KML-SVD and the curvature of whole responses. Below, for the heads of every model, the ratio of the
    two, averaged over the outputs for the input direction of each singular component (Theorem 1 and Eq. kfacbias), and for the
    truncation of each head: 5th to 95th percentile (line), quartiles (bar) and median (marker)."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator
    import analyze_fidelity as F
    plt.rcParams.update(RC)
    methods = [("kfac", "K-FAC"), ("nkp", "Frobenius-nearest"), ("kl", "KL-nearest"), (P.METHOD, "KML-SVD")]
    got = {(k, m): F.load(P.loss_run(k, m)) for k, _ in methods for m in P.ALL_MODELS}
    got = {(k, m): v for (k, m), v in got.items() if v is not None and ("own_exact_seq" if k == P.METHOD else "held_exact_tok") in v[1]}
    losses = lambda k, m: F.heads(*got[(k, m)], *(("own", "seq") if k == P.METHOD else ()))  # noqa: E731
    directions = lambda k, m: F.directions(*got[(k, m)], *(("in_seq", "own") if k == P.METHOD else ()))  # noqa: E731
    fig = plt.figure(figsize=(WIDTH, 3.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 2.2])
    points = {k: losses(k, model) for k, _ in methods if (k, model) in got}
    n = 0
    axes = top.subplots(1, len(methods), sharex=True, sharey=True)
    if points:
        every = np.concatenate([np.concatenate([p.ravel(), m.ravel()]) for p, m in points.values()])
        lo, hi = np.percentile(every[every > 0], [0.2, 100])
        lo, hi = 10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi))
        for ax, (k, title) in zip(axes, methods):
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, zorder=1)
            if k in points:
                p, m = points[k]
                ax.scatter(p, m, s=1.6, color=STYLE[k]["color"], alpha=0.35, lw=0, rasterized=True, zorder=2)
                n += p.size
            ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
            ax.set_title(title, fontsize=8, color=INK, pad=3)
            ax.xaxis.set_major_locator(LogLocator(numticks=4))
            ax.yaxis.set_major_locator(LogLocator(numticks=4))
            ax.minorticks_off()
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Predicted loss")
        axes[0].set_ylabel("Measured loss")
        axes[0].annotate("underestimated", (0.05, 0.95), xycoords="axes fraction", fontsize=6.5, color=MUTED, va="top")
        axes[0].annotate("overestimated", (0.98, 0.05), xycoords="axes fraction", fontsize=6.5, color=MUTED, ha="right")

    def heads(k, m):
        p, q = losses(k, m)
        return q[p > 0] / p[p > 0]
    rows = bottom.subplots(2, 1, sharex=True)
    for ax, what, label in zip(rows, (directions, heads), ("Input directions", "Heads")):
        for i, m in enumerate(P.ALL_MODELS):
            for j, (k, _) in enumerate(methods):
                if (k, m) not in got:
                    continue
                q, x, st = F.quantiles(what(k, m)), i + 0.2 * (j - 1.5), STYLE[k]
                ax.plot([x, x], [q[0], q[4]], color=st["color"], lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([x, x], [q[1], q[3]], color=st["color"], lw=5, solid_capstyle="butt", zorder=2)
                ax.plot([x], [q[2]], marker=st["marker"], ms=3.4, color="white", mec=INK, mew=0.7, zorder=3)
        ax.axhline(1, color=MUTED, lw=0.7, zorder=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(axis="y", color="#e4e3df", lw=0.5, zorder=0)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(range(len(P.ALL_MODELS)), [P.LABEL[m].replace(" ", "\n") for m in P.ALL_MODELS], color=INK)
    ax.set_xlim(-0.5, len(P.ALL_MODELS) - 0.5)
    bottom.supylabel("Measured / predicted", fontsize=7.5, color=INK)
    keys = [Line2D([], [], color=STYLE[k]["color"], lw=5, marker=STYLE[k]["marker"], ms=3.4, mfc="white", mec=INK, mew=0.7,
                   label=STYLE[k]["label"]) for k, _ in methods]
    bottom.legend(handles=keys, loc="outside upper center", ncol=len(keys), frameon=False, handlelength=1.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, metadata={"CreationDate": None})
    plt.close(fig)
    return n


RATIO_METHODS = ("lsvd", "kfac", "kl", P.METHOD)


def ratios_figure(out: Path) -> int:
    """Over the parameter ratio, one column per model: the answers changed on ScienceQA-IMG, and the KL divergence per
    token from the uncompressed to the compressed model on held-out explanations and on long image descriptions."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plt.rcParams.update(RC)
    ratios = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    rows = [("Changed answers (%)\nScienceQA-IMG", "answers"), ("KL per token\nexplanations", "sqa"),
            ("KL per token\nimage descriptions", "coco")]
    fig, axes = plt.subplots(3, len(P.MODELS), figsize=(WIDTH, 3.3), sharex=True, sharey="row", layout="constrained")
    n = 0
    for j, m in enumerate(P.MODELS):
        fp = P.grid_run("fp16", m)
        for meth in RATIO_METHODS:
            st = STYLE[meth] | (dict(mfc="white", label="Token-level fit") if meth == "kl" else {})
            series = {"answers": [], "sqa": [], "coco": []}
            for r in ratios:
                run = P.grid_run(meth, m, 0, r)
                ag = P.agreement(fp, run, "sqa") if P.has(run, "sqa") else None
                if ag is not None:
                    series["answers"].append((100 * r, 100 - ag["agreement"]))
                o = P.outputs(meth, m, 0, r)
                if o is not None:
                    for dom in ("sqa", "coco"):
                        series[dom].append((100 * r, o[dom]["kl_per_token"]))
            for i, (_, key) in enumerate(rows):
                if series[key]:
                    xs, ys = zip(*series[key])
                    axes[i, j].plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.6, lw=1.0,
                                    mfc=st.get("mfc", st["color"]), mew=0.7, label=st["label"], clip_on=False)
                    n += len(xs)
        axes[0, j].set_title(P.LABEL[m].replace(" ", "\n"), fontsize=7.5, color=INK, pad=3)
        axes[2, j].set_xlabel(r"$\rho$ (%)")
    for i, (label, key) in enumerate(rows):
        axes[i, 0].set_ylabel(label)
        for ax in axes[i]:
            if key != "answers":
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(93, 27)
            ax.set_xticks([90, 70, 50, 30])
            ax.grid(axis="y", color="#e4e3df", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="both", pad=1.5)
    axes[0, 0].set_ylim(0, None)
    handles = {h.get_label(): h for h in axes[0, 0].get_lines()}
    order = [x for x in ("KML-SVD", "Token-level fit", "K-FAC", "LSVD") if x in handles]
    fig.legend([handles[x] for x in order], order, loc="outside upper center", ncol=len(order), frameon=False,
               handlelength=2.4, columnspacing=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "paper" / "figures")
    args = ap.parse_args()
    print(f"predicted.pdf: {predicted_figure(args.dir / 'predicted.pdf')} heads")
    print(f"tokens.pdf: {tokens_figure(args.dir / 'tokens.pdf')} points")
    n = curvature_figure(args.dir / "supp_curvature.pdf")
    print(f"supp_curvature.pdf: {n} of {len(P.ALL_MODELS)} models")
    print(f"ratios.pdf: {ratios_figure(args.dir / 'ratios.pdf')} points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
