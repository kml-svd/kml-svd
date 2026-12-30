#!/usr/bin/env python3
"""The paper's tables, from the outputs of the runs.

    python3 scripts/make_paper_tables.py [--dir paper/tables]

Writes one .tex file per table (a tabular, \\input by the paper inside its
table environment, which holds the caption and label). Published numbers come
from data/published/lsvd_fp16.csv (LSVD's Table 5); ours from out/runs through
scripts/paper_runs.py. A value whose runs have not finished is a bold "??".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_runs as P  # noqa: E402

MISSING = r"\textbf{??}"
PUB_METHODS = [("svd-llm", "SVD-LLM~\\cite{wang2025svdllm}"), ("qsvd-noq", "QSVD~\\cite{wang2025qsvd}"),
               ("wsvd-noq", "WSVD~\\cite{wang2026wsvd}"), ("iosvd", "IO-SVD~\\cite{abbasi2026iosvd}"),
               ("lsvd-noq", "LSVD~\\cite{wang2026lsvd}")]
PUB_BENCH = {"sqa": "sqa-img", "seed": "seed-img"}


def f2(v, digits: int = 2) -> str:
    return MISSING if v is None else f"{v:.{digits}f}"


def main_table() -> str:
    """Accuracy at rho = 90 to 50% on ScienceQA-IMG and SEED-Bench-IMG: published baselines (dagger) and our
    runs, those of LSVD's released code and of K-FAC included (one GPU type, calibration seed 0)."""
    pub = P.published()
    dag = r"$^\dagger$"
    lines = [r"\begin{tabular}{ll" + "r" * 10 + "}", r"\toprule",
             r" & & \multicolumn{5}{c}{ScienceQA-IMG, $\rho$ (\%)} & \multicolumn{5}{c}{SEED-Bench-IMG, $\rho$ (\%)} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
             r"Model & Method & " + " & ".join(["90", "80", "70", "60", "50"] * 2) + r" \\", r"\midrule"]
    for i, m in enumerate(P.MODELS):
        key = P.PUBLISHED_KEY[m]
        fp = [P.score(P.find(m, "fp16", None, b), b) for b in ("sqa", "seed")]
        rows = [("Uncompressed", [rf"\multicolumn{{5}}{{c}}{{{f2(v)}}}" for v in fp])]
        values = {}
        for meth, label in PUB_METHODS:
            v = [pub.get((key, meth, PUB_BENCH[b], str(int(round(100 * r))))) for b in ("sqa", "seed")
                 for r in P.RATIOS]
            if meth == "iosvd" and None in v:
                continue                       # IO-SVD reports every ratio for LLaVA-1.5 7B only (text)
            values[label.replace("~", dag + "~", 1)] = v
        for meth, label in P.GRID_METHODS:
            label += ", our runs" if meth == "lsvd" else ""               # LSVD has a published row as well
            values[label] = [P.score(P.find(m, meth, r, b), b) for b in ("sqa", "seed") for r in P.RATIOS]
        best = [max((v[j] for v in values.values() if v[j] is not None), default=None) for j in range(10)]
        rows += [(label, [(r"\textbf{" + f2(x) + "}" if x is not None and best[j] is not None
                           and abs(x - best[j]) < 5e-3 else f2(x)) for j, x in enumerate(v)])
                 for label, v in values.items()]
        for j, (label, cells) in enumerate(rows):
            head = rf"\multirow{{{len(rows)}}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            lines.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(P.MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def pval(p: float | None) -> str:
    """An exact p-value as text: two significant digits, or a power of ten below 1e-3."""
    if p is None:
        return MISSING
    if p >= 1e-3:
        return f"{p:#.2g}" if p < 0.1 else f"{p:.2f}"
    e = 0
    while p < 1:
        p *= 10
        e -= 1
    return rf"${p:.0f}{{\times}}10^{{{e}}}$"


BENCH_NAMES = {"sqa": "ScienceQA", "seed": "SEED-Bench", "pope": "POPE", "tvqa": "TextVQA"}


def pm(v: list[float] | None, bold: bool = False) -> str:
    """Mean and standard deviation over the calibration seeds, one decimal."""
    import statistics
    if v is None:
        return MISSING
    m = f"{statistics.mean(v):.1f}"
    return (r"\textbf{" + m + "}" if bold else m) + rf" $\pm$ {statistics.stdev(v):.1f}"


def best_of(vals: dict) -> set:
    """The methods with the highest mean, as the table prints it (one decimal)."""
    import statistics
    if any(v is None for v in vals.values()):
        return set()
    means = {k: round(statistics.mean(v), 1) for k, v in vals.items()}
    return {k for k, x in means.items() if x == max(means.values())}


def sub(v: list[float] | None, bold: bool = False) -> str:
    """Mean over the calibration seeds with the standard deviation as a small index, one decimal."""
    import statistics
    if v is None:
        return MISSING
    m = f"{statistics.mean(v):.1f}"
    dev = rf"$_{{\pm{statistics.stdev(v):.1f}}}$" if len(v) > 1 else ""
    return (r"\textbf{" + m + "}" if bold else m) + dev


# The tables of the main text keep the class's type size and column spacing: the models are their columns, named on two lines.
HEADS = {"smolvlm": ("Smol-", "VLM 2B"), "llava15_7b": ("LLaVA-", "1.5 7B"), "llavanext_7b": ("NeXT", "7B"),
         "llavanext_13b": ("NeXT", "13B"), "qwen2vl_7b": ("Qwen2-", "VL 7B"), "qwen25vl_7b": ("Qwen2.5-", "VL 7B")}
FULL_NAMES = {"sqa": "ScienceQA-IMG", "seed": "SEED-Bench-IMG", "pope": "POPE", "tvqa": "TextVQA"}


def model_heads(models: list[str], first: str = "") -> list[str]:
    """The head of a table with one column per model."""
    return [" & " + " & ".join(HEADS[m][0] for m in models) + r" \\", f"{first} & " + " & ".join(HEADS[m][1] for m in models) + r" \\",
            r"\midrule"]


def blocks(title_rows: list[tuple[str, list[str]]], n: int) -> list[str]:
    """Groups of rows, each under its title in italics; n columns."""
    lines = []
    for i, (title, rows) in enumerate(title_rows):
        lines += [rf"\multicolumn{{{n}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"] + rows
        lines.append(r"\addlinespace" if i < len(title_rows) - 1 else r"\bottomrule")
    return lines


def by_benchmark(key: str, uncompressed: bool = False) -> str:
    """A quantity of the main comparison (rho = 50%), means over the seeds with the deviation: benchmarks in blocks, one
    column per model."""
    models, groups = P.ALL_MODELS, []
    for b in P.GRID_BENCHES:
        got = {m: {k: P.grid_values(k, m, b, key) for k, _ in P.GRID_METHODS} for m in models}
        top = {m: best_of(got[m]) for m in models}
        rows = [f"{'Token-level' if k == 'kl' else label} & " + " & ".join(sub(got[m][k], k in top[m]) for m in models) + r" \\"
                for k, label in P.GRID_METHODS]
        if uncompressed:
            rows.insert(0, "Uncompressed & " + " & ".join(f2(P.accuracy(P.grid_run("fp16", m, bench=b), b), 1) for m in models)
                        + r" \\")
        groups.append((FULL_NAMES[b], rows))
    return "\n".join([r"\begin{tabular}{@{}l" + "r" * len(models) + "@{}}", r"\toprule", *model_heads(models, "Method"),
                      *blocks(groups, 1 + len(models)), r"\end{tabular}"]) + "\n"


def agreement_table() -> str:
    """The agreement with the uncompressed model of LSVD's released code, of K-FAC, of the token-level fit, which sees the same
    tokens and labels as K-FAC, and of KML-SVD."""
    return by_benchmark("agreement")


def supp_accuracy_table() -> str:
    """The accuracy of the same runs, under that of the uncompressed models."""
    return by_benchmark("acc", uncompressed=True)


# ---------------------------------------------------------------- predicted and measured loss, divergence of the outputs

LOSS_METHODS = [("kfac", "K-FAC"), ("nkp", "Frobenius"), ("kl", "KL-nearest"), (P.METHOD, "KML-SVD")]


def ratio_quantiles(method: str, s: dict) -> tuple[list[float], list[float]]:
    """From analyze_fidelity.summary(): the quantiles of the measured over the predicted loss on held-out problems, for the input
    directions and for the heads. The factors of KML-SVD stand for the curvature of whole responses under their own targets."""
    if method == P.METHOD:
        return s["own_dir_in_seq"], s["own_seq"]["head_ratio_quantiles"]
    return s["held_dir_in"], s["held_tok"]["head_ratio_quantiles"]


def supp_loss_table() -> str:
    """Per model and criterion, on held-out sequences at rho = 50%: the measured over the predicted loss (5th percentile,
    median, 95th) of the input directions and of the heads, the summed measured loss over K-FAC's, that of the deployed
    16-bit weights over that of the truncation alone, and the relative output error by token type."""
    from analyze_fidelity import summary
    three = lambda q: [f"{v:.0f}" if v >= 99.5 else f"{v:.1f}" if v >= 9.95 else f"{v:.2f}" for v in (q[0], q[2], q[4])]  # noqa: E731
    lines = [r"\begin{tabular}{@{}llrrrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{Input directions} & \multicolumn{3}{c}{Heads} & Loss, & 16 & \multicolumn{3}{c}{Output error (\%)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){11-13}",
             r"Model & Factors & 5\% & median & 95\% & 5\% & median & 95\% & K-FAC $=1$ & bits & image & text & first \\", r"\midrule"]
    for i, m in enumerate(P.ALL_MODELS):
        rows = {k: summary(P.loss_run(k, m)) for k, _ in LOSS_METHODS}
        ref = rows["kfac"]
        for j, (k, label) in enumerate(LOSS_METHODS):
            r = rows[k]
            head = rf"\multirow{{{len(LOSS_METHODS)}}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            if r is None or "held_tok" not in r or ref is None or "held_tok" not in ref:
                cells = [MISSING] * 11
            else:
                t, e = r["held_tok"], r["relative_output_error"]
                directions, heads = ratio_quantiles(k, r)
                cells = three(directions) + three(heads)
                cells += [f"{t['measured'] / ref['held_tok']['measured']:.2f}", f"{t['deployed'] / t['measured']:.2f}",
                          f2(100 * e["image"], 1), f2(100 * e["text"], 1), f2(100 * e["first"], 1)]
            lines.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if i < len(P.ALL_MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_outputs_table() -> str:
    """The KL divergence per token from the uncompressed to the compressed model, and the share of tokens on which both
    would write the same one, on held-out ScienceQA answers and on long descriptions of COCO images, at 50%: means over the
    calibration seeds."""
    import statistics
    n = len(P.GRID_METHODS)
    names = " & ".join("Token" if k == "kl" else label for k, label in P.GRID_METHODS)
    lines = [r"\begin{tabular}{@{}l" + "r" * (2 * n) + "@{}}", r"\toprule",
             rf" & \multicolumn{{{n}}}{{c}}{{KL divergence (nats per token)}} & \multicolumn{{{n}}}{{c}}{{Same next token (\%)}} \\",
             rf"\cmidrule(lr){{2-{1 + n}}}\cmidrule(l){{{2 + n}-{1 + 2 * n}}}", rf"Model & {names} & {names} \\", r"\midrule"]

    def cells(m: str, dom: str, key: str, scale: float, digits: int, pick) -> list[str]:
        got = [P.outputs_by_seed(k, m, dom, key) for k, _ in P.GRID_METHODS]
        means = [None if v is None else round(scale * statistics.mean(v), digits) for v in got]
        best = None if None in means else pick(means)
        out = []
        for v, mean in zip(got, means):
            if v is None:
                out.append(MISSING)
                continue
            text = f"{mean:.{digits}f}"
            dev = f"{scale * statistics.stdev(v):.{digits}f}"
            out.append((r"\textbf{" + text + "}" if mean == best else text) + rf"$_{{\pm{dev}}}$")
        return out

    for i, (dom, title) in enumerate((("sqa", "Explanations of ScienceQA (domain of the calibration)"),
                                      ("coco", "Descriptions of COCO images (another domain)"))):
        lines.append(rf"\multicolumn{{{1 + 2 * n}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for m in P.ALL_MODELS:
            row = cells(m, dom, "kl_per_token", 1, 3, min) + cells(m, dom, "same_token", 100, 1, max)
            lines.append(f"{P.LABEL[m]} & " + " & ".join(row) + r" \\")
        lines.append(r"\addlinespace" if i == 0 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_changes_table() -> str:
    """The answers changed at rho = 50%, split by correctness (means over the three seeds), and the agreement of
    KML-SVD minus that of each baseline, seed by seed."""
    import statistics
    methods = [x for x in P.GRID_METHODS if x[0] != "kl"]
    n = len(methods)
    names = " & ".join(label for _, label in methods)
    first = 3 + 2 * n                                     # the column of the first seed-by-seed difference
    group = r">{\hspace{6pt}}rrr"                          # a gap before each group of seeds
    lines = [r"\begin{tabular}{ll" + "r" * (2 * n) + 2 * group + "}", r"\toprule",
             rf" & & \multicolumn{{{n}}}{{c}}{{Right to wrong (\%)}} & \multicolumn{{{n}}}{{c}}{{Wrong to right (\%)}} & "
             r"\multicolumn{3}{c}{Over LSVD} & \multicolumn{3}{c}{Over K-FAC} \\",
             rf"\cmidrule(lr){{3-{2 + n}}}\cmidrule(lr){{{3 + n}-{2 + 2 * n}}}"
             rf"\cmidrule(lr){{{first}-{first + 2}}}\cmidrule(lr){{{first + 3}-{first + 5}}}",
             rf"Model & Benchmark & {names} & {names} & " + " & ".join(str(x) for x in P.SEEDS * 2) + r" \\", r"\midrule"]
    for i, m in enumerate(P.ALL_MODELS):
        benches = [b for b in P.GRID_BENCHES if b != "tvqa"]                 # its answers score between 0 and 1
        for j, b in enumerate(benches):
            cells = []
            for key in ("r2w", "w2r"):
                for k, _ in methods:
                    v = P.grid_values(k, m, b, key)
                    cells.append(f2(None if v is None else statistics.mean(v), 1))
            for base in ("lsvd", "kfac"):
                d = grid_differences(base, m, b)
                cells += [MISSING] * len(P.SEEDS) if d is None else [signed(x) for x in d]
            head = rf"\multirow{{{len(benches)}}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            lines.append(f"{head} & {BENCH_NAMES[b]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(P.ALL_MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def signed(x: float) -> str:
    """A difference with its sign, one decimal; no sign on a zero."""
    return "$0.0$" if round(x, 1) == 0 else f"${x:+.1f}$"


def grid_differences(base: str, m: str, b: str, key: str = "agreement") -> list[float] | None:
    """KML-SVD minus a baseline, seed by seed (the seeds draw the same calibration samples for every method)."""
    x, y = P.grid_values(P.METHOD, m, b, key), P.grid_values(base, m, b, key)
    return None if x is None or y is None else [p - q for p, q in zip(x, y)]


def monitor_summary(method: str, model: str) -> dict | None:
    """scripts/analyze_monitor.py on a --monitor run. The first pass, K-FAC, is the reference; for "nkp", that of "kl"."""
    from analyze_monitor import analyze
    mon, ref = P.monitor(P.monitor_run(method, model)), P.monitor(P.monitor_run("kl", model))
    return None if mon is None or ref is None else analyze(mon, ref if method == "nkp" else None)


def weight_spread(method: str, model: str, key: str, pass_k: int = 2) -> dict | None:
    """Mean, min and max over layers of a spread measure of the input factor's weights in one pass."""
    s = monitor_summary(method, model)
    return None if s is None else s["weights"][pass_k][key]


def diagnostics_table() -> str:
    """Image tokens: their share of the tokens, of K-FAC's input factor and of the curvature, then of the two weighted
    input factors, and the effective number of samples behind these."""
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Image share (\%) of} & \multicolumn{2}{c}{Same, of $X$} & \multicolumn{2}{c}{Problems} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Model & tokens & $\tr X$ & $\tr F$ & Frob. & KL & Frob. & KL \\", r"\midrule"]
    for m in P.ALL_MODELS:
        p0, nk, kl = P.PASS0_DIAG[m], P.NKP_DIAG[m], P.KL_DIAG[m]
        pct = lambda v: f2(None if v is None else 100 * v, 1)  # noqa: E731
        spread = lambda k: (lambda x: f2(None if x is None else x["mean"], 0))(weight_spread(k, m, "effective_samples"))  # noqa: E731
        cells = [pct(P.diag_value(p0, "share_tokens_image")), pct(P.diag_value(p0, "share_x2_image")),
                 pct(P.diag_value(p0, "share_fisher_image")),
                 pct(P.diag_value(nk, "rw_share_image", 2)), pct(P.diag_value(kl, "rw_share_image", 2)),
                 spread("nkp"), spread("kl")]
        lines.append(f"{P.LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# Ablations at rho = 50%, calibration seed 0, five models: (group, [(row, variant)]). A variant names two runs,
# ada-<variant>-... on ScienceQA-IMG and ada-fid-<variant>-... on the held-out sequences.
KL, BOTH = "KL-nearest", P.METHOD
ABLATION = [
    ("Single tokens, reference answers: the curvature of K-FAC", [
        ("K-FAC (averages)", "kfac"), ("FACTS (one Frobenius step)", "facts"), ("Frobenius-nearest", "nkp"),
        (f"{KL} (token-level fit)", "kl"), (r"\quad first token at mean weight", "klf0"), (r"\quad one weight per token type", "gkl")]),
    ("Whole responses, both kinds of targets", [
        ("K-FAC (token averages)", "kfac_both"), ("Frobenius-nearest", "snkp_both"), (rf"\textbf{{{KL} (KML-SVD)}}", BOTH)]),
    (f"{KL} factors of other curvatures", [
        ("Single tokens, drawn targets", "kl_sampled"), ("Responses, reference answers", "skl"),
        ("Responses, drawn targets", "skl_sampled")]),
    ("KML-SVD, passes and factors", [
        ("One pass", BOTH + "1"), ("Three passes", BOTH + "3"), ("Eight passes", BOTH + "8"),
        ("$X$ only, $G$ of K-FAC", BOTH + "mixx"), ("$G$ only, $X$ of K-FAC", BOTH + "mixg")]),
    ("Token-level fit, passes and factors", [
        ("One pass", "kl1"), ("Three passes", "kl3"), ("Eight passes", "kl8"), ("$X$ only, $G$ of K-FAC", "klmixx"),
        ("$G$ only, $X$ of K-FAC", "klmixg")]),
    (r"Ranks by $\sigma_i^2$ alone", [("K-FAC", "kfac_sv"), ("Frobenius-nearest", "nkp_sv"), ("Token-level fit", "kl_sv"),
                                     ("KML-SVD", BOTH + "_sv")]),
    ("The same rank for every head", [("K-FAC", "kfac_uniform"), ("Token-level fit", "kl_uniform"), ("KML-SVD", BOTH + "_uniform")]),
]


SHORT = {"smolvlm": "SmolVLM", "llava15_7b": "1.5 7B", "llavanext_7b": "NeXT 7B", "llavanext_13b": "NeXT 13B",
         "qwen2vl_7b": "Qwen2-VL"}


# The variants that the main text shows, under the same titles and names
MAIN_ABLATION = {"kfac", "facts", "nkp", "kl", "kfac_both", "snkp_both", BOTH, "kl_sampled", "skl", "skl_sampled",
                 BOTH + "8", BOTH + "mixx", BOTH + "mixg", "kfac_sv", BOTH + "_sv"}


def ablation_table() -> str:
    """Variants at rho = 50%, seed 0: KL divergence per token on held-out explanations, one column per model."""
    groups = []
    for title, rows in ABLATION:
        kept = [(label, v) for label, v in rows if v in MAIN_ABLATION]
        if kept:
            got = [(label, [P.outputs(v, m) for m in P.MODELS]) for label, v in kept]
            groups.append((title, [f"{label} & " + " & ".join(f2(o["sqa"]["kl_per_token"] if o else None, 3) for o in v) + r" \\"
                                   for label, v in got]))
    return "\n".join([r"\begin{tabular}{@{}l" + "r" * len(P.MODELS) + "@{}}", r"\toprule", *model_heads(P.MODELS, "Factors"),
                      *blocks(groups, 1 + len(P.MODELS)), r"\end{tabular}"]) + "\n"


def supp_ablation_answers_table() -> str:
    """Every variant at rho = 50%, seed 0: agreement on ScienceQA-IMG (percent) and KL per token on held-out explanations."""
    n = len(P.MODELS)
    heads = SHORT | {"llava15_7b": "LLaVA-1.5"}
    lines = [r"\begin{tabular}{@{}l" + "rr" * n + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{heads[m]}}}" for m in P.MODELS) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(n)),
             " & " + " & ".join(["Agr.", "KL"] * n) + r" \\", r"\midrule"]
    for g, (title, rows) in enumerate(ABLATION):
        lines.append(rf"\multicolumn{{{1 + 2 * n}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for label, v in rows:
            cells = []
            for m in P.MODELS:
                a, o = P.grid_agreement(v, m, "sqa"), P.outputs(v, m)
                cells += [f2(a["agreement"] if a else None, 1), f2(o["sqa"]["kl_per_token"] if o else None, 3)]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if g < len(ABLATION) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_ablation_table() -> str:
    """The variants of the ablation beyond ScienceQA: KL per token on descriptions of COCO images, and, on the held-out
    explanations, the share of tokens on which the compressed and the uncompressed model would write the same next one."""
    n = len(P.MODELS)
    heads = " & ".join(SHORT[m] for m in P.MODELS)
    lines = [r"\begin{tabular}{@{}l" + "r" * (2 * n) + "@{}}", r"\toprule",
             rf" & \multicolumn{{{n}}}{{c}}{{KL per token, descriptions}} & \multicolumn{{{n}}}{{c}}{{Same next token (\%), explanations}} \\",
             rf"\cmidrule(lr){{2-{1 + n}}}\cmidrule(l){{{2 + n}-{1 + 2 * n}}}", rf" & {heads} & {heads} \\", r"\midrule"]
    for g, (title, rows) in enumerate(ABLATION):
        lines.append(rf"\multicolumn{{{1 + 2 * n}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for label, v in rows:
            got = [P.outputs(v, m) for m in P.MODELS]
            cells = [f2(o["coco"]["kl_per_token"] if o else None, 3) for o in got]
            cells += [f2(100 * o["sqa"]["same_token"] if o else None, 1) for o in got]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if g < len(ABLATION) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


TARGETS = [("Single tokens, reference answers (token-level fit)", "kl"), ("Whole responses, reference answers", "skl"),
           ("Whole responses, drawn targets", "skl_sampled"), (r"\textbf{Whole responses, both (KML-SVD)}", P.METHOD)]


def supp_targets_table() -> str:
    """The agreement on three benchmarks by the curvature that the KL-nearest factors are fitted to, calibration seed 0."""
    lines = [r"\begin{tabular}{@{}l" + "r" * len(P.MODELS) + "@{}}", r"\toprule",
             " & " + " & ".join(P.LABEL[m] for m in P.MODELS) + r" \\", r"\midrule"]
    benches = (("sqa", "ScienceQA-IMG"), ("pope", "POPE"), ("tvqa", "TextVQA"))
    for g, (b, title) in enumerate(benches):
        lines.append(rf"\multicolumn{{{1 + len(P.MODELS)}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for label, v in TARGETS:
            got = [P.grid_agreement(v, m, b) for m in P.MODELS]
            lines.append(f"{label} & " + " & ".join(f2(x["agreement"] if x else None, 1) for x in got) + r" \\")
        lines.append(r"\addlinespace" if g < len(benches) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


DOMAINS = [("256 problems of ScienceQA", ("kfac_sampled", "kl_sampled", P.METHOD)),
           ("256 images of COCO", ("coco_kfac", "coco_kl", "coco_both")),
           ("128 of each", ("mixed_kfac", "mixed_kl", "mixed_both"))]


def supp_domain_table() -> str:
    """The divergence on both kinds of held-out text by what the factors are calibrated on; K-FAC and the token-level fit with
    drawn targets alone."""
    n = len(P.MODELS)
    heads = " & ".join(SHORT[m] for m in P.MODELS)
    lines = [r"\begin{tabular}{@{}l" + "r" * (2 * n) + "@{}}", r"\toprule",
             rf" & \multicolumn{{{n}}}{{c}}{{Explanations of ScienceQA}} & \multicolumn{{{n}}}{{c}}{{Descriptions of COCO images}} \\",
             rf"\cmidrule(lr){{2-{1 + n}}}\cmidrule(l){{{2 + n}-{1 + 2 * n}}}", rf" & {heads} & {heads} \\", r"\midrule"]
    for g, (title, variants) in enumerate(DOMAINS):
        lines.append(rf"\multicolumn{{{1 + 2 * n}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for label, v in zip(("K-FAC", "Token-level fit", "KML-SVD"), variants):
            got = [P.outputs(v, m) for m in P.MODELS]
            cells = [f2(o[dom]["kl_per_token"] if o else None, 3) for dom in ("sqa", "coco") for o in got]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if g < len(DOMAINS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


SIZE_MODELS = ("smolvlm", "llava15_7b", "qwen2vl_7b")
SIZES = (32, 64, 128, 256, 512)


def supp_sizes_table() -> str:
    """The divergence on both kinds of held-out text by the number of calibration problems, on three models."""
    n = len(SIZES)
    heads = " & ".join(str(k) for k in SIZES)
    lines = [r"\begin{tabular}{@{}ll" + "r" * (2 * n) + "@{}}", r"\toprule",
             rf" & & \multicolumn{{{n}}}{{c}}{{Explanations of ScienceQA}} & \multicolumn{{{n}}}{{c}}{{Descriptions of COCO images}} \\",
             rf"\cmidrule(lr){{3-{2 + n}}}\cmidrule(l){{{3 + n}-{2 + 2 * n}}}", rf"Model & Method & {heads} & {heads} \\", r"\midrule"]
    methods = (("K-FAC", "kfac"), ("Token-level fit", "kl"), ("KML-SVD", P.METHOD))
    for i, m in enumerate(SIZE_MODELS):
        for j, (label, k) in enumerate(methods):
            got = [P.outputs(k if size == 256 else f"{k}_n{size}", m) for size in SIZES]
            cells = [f2(o[dom]["kl_per_token"] if o else None, 3) for dom in ("sqa", "coco") for o in got]
            head = rf"\multirow{{{len(methods)}}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            lines.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if i < len(SIZE_MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_trace_table() -> str:
    """Qwen2-VL, 90 to 50%: the divergence of K-FAC, and of the token-level fit and KML-SVD as compressed and with the original
    weights of the two heads that vlmcurv.trace finds."""
    m, ratios = "qwen2vl_7b", (0.9, 0.8, 0.7, 0.6, 0.5)
    n = len(ratios)
    heads = " & ".join(f"{100 * r:.0f}\\%" for r in ratios)
    lines = [r"\begin{tabular}{@{}l" + "r" * (2 * n) + "@{}}", r"\toprule",
             rf" & \multicolumn{{{n}}}{{c}}{{Explanations of ScienceQA}} & \multicolumn{{{n}}}{{c}}{{Descriptions of COCO images}} \\",
             rf"\cmidrule(lr){{2-{1 + n}}}\cmidrule(l){{{2 + n}-{1 + 2 * n}}}", rf"$\rho$ & {heads} & {heads} \\", r"\midrule"]
    for label, k, restored in (("K-FAC", "kfac", False), ("Token-level fit", "kl", False),
                               ("Token-level fit, two heads restored", "kl", True), ("KML-SVD", P.METHOD, False),
                               ("KML-SVD, two heads restored", P.METHOD, True)):
        got = [P.trace(k, r) if restored else P.outputs(k, m, 0, r) for r in ratios]
        cells = [f2(o[dom]["kl_per_token"] if o else None, 3) for dom in ("sqa", "coco") for o in got]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def published_table() -> str:
    """Accuracy of KML-SVD at rho = 50%, means over the calibration seeds, beside the published results (dagger), one column per
    model."""
    import statistics
    pub, dag, groups = P.published(), r"$^\dagger$", []
    for b in ("sqa", "seed"):
        rows = [("Uncompressed", [P.accuracy(P.grid_run("fp16", m, bench=b), b) for m in P.MODELS])]
        for meth, label in (("svd-llm", "SVD-LLM"), ("qsvd-noq", "QSVD"), ("wsvd-noq", "WSVD"), ("lsvd-noq", "LSVD")):
            rows.append((label + dag, [pub[(P.PUBLISHED_KEY[m], meth, PUB_BENCH[b], "50")] for m in P.MODELS]))
        v = [P.grid_values(P.METHOD, m, b, "acc") for m in P.MODELS]
        rows.append(("KML-SVD", [None if x is None else statistics.mean(x) for x in v]))
        best = [max((round(r[1][j], 1) for r in rows[1:] if r[1][j] is not None), default=None) for j in range(len(P.MODELS))]
        lines = []
        for i, (label, v) in enumerate(rows):
            cells = [f2(x, 1) if x is None or i == 0 or round(x, 1) != y else r"\textbf{" + f2(x, 1) + "}" for x, y in zip(v, best)]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        groups.append((FULL_NAMES[b], lines))
    return "\n".join([r"\begin{tabular}{@{}l" + "r" * len(P.MODELS) + "@{}}", r"\toprule", *model_heads(P.MODELS, "Method"),
                      *blocks(groups, 1 + len(P.MODELS)), r"\end{tabular}"]) + "\n"


def supp_objective_table() -> str:
    """The KL objective of KML-SVD after each pass, relative to K-FAC's factors (nats per entry of the weight gradient)."""
    ks = [1, 2, 3, 4, 6, 8]
    lines = [r"\begin{tabular}{l" + "r" * (len(ks) + 1) + "}", r"\toprule",
             rf" & \multicolumn{{{len(ks)}}}{{c}}{{After pass}} & Two passes \\", rf"\cmidrule(lr){{2-{1 + len(ks)}}}",
             "Model & " + " & ".join(str(k) for k in ks) + r" & (\%) \\", r"\midrule"]
    for m in P.MODELS:
        s = monitor_summary(P.METHOD, m)
        cells = [MISSING if s is None or k not in s["objective"] else rf"${s['objective'][k]['objective']:+.3f}$" for k in ks]
        cells.append(MISSING if s is None else f2(100 * s["share_of_decrease"][2], 0))
        lines.append(f"{P.LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- cost

def inference(m: str, ratio: float | None) -> dict | None:
    """What a deployment sees at a ratio (None: the uncompressed model): parameters, weights, cache, peak memory and
    latency, means over the repeats. The compressed model keeps the low-rank activations in its key-value cache."""
    import statistics
    runs, ref = P.bench(m, ratio), P.bench(m, None)
    if runs is None or ref is None:
        return None
    e = [b["uncompressed" if ratio is None else "latent"] for b in runs]
    total = runs[0]["parameters"]["total"]
    kv = e[0]["batch1"]["kv_bytes_per_token"]

    def mean(batch: str, key: str) -> float | None:
        v = [x[batch].get(key) for x in e]
        return None if None in v else statistics.mean(v)

    return {"removed": 100 * (1 - total / ref[0]["parameters"]["total"]), "weights_gb": e[0]["weight_bytes"] / 2**30,
            "kv_kb": kv / 1024, "kv_mb": kv * e[0]["batch1"]["prompt_tokens"] / 2**20,            # the prompt alone
            "peak8": mean("batch8", "peak_gb"),
            "prefill": mean("batch1", "prefill_ms"), "decode": mean("batch1", "decode_ms"),
            "prefill8": mean("batch8", "prefill_ms"), "decode8": mean("batch8", "decode_ms")}


def cost_table(ratio: float = 0.5) -> str:
    """Compression time of LSVD and of KML-SVD, also without LSVD's importance score, and the latency of the uncompressed and
    the compressed model at 50%, on an RTX 6000 Ada."""
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Compression (min)} & \multicolumn{2}{c}{Prompt (ms)} & \multicolumn{2}{c}{Token (ms)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Model & LSVD & KML & $\sigma_i^2$ & full & 50\% & full & 50\% \\", r"\midrule"]
    for m in P.MODELS:
        times = [P.cost_of(k, m) for k in ("lsvd", P.METHOD, P.METHOD + "_sv")]
        x, y = inference(m, None), inference(m, ratio)
        g = lambda d, k, n=1: f2(d[k] if d else None, n)  # noqa: E731
        cells = [f2(t, 1) for t in times] + [g(x, "prefill", 0), g(y, "prefill", 0), g(x, "decode"), g(y, "decode")]
        lines.append(f"{P.LABEL[m].replace('LLaVA-NeXT', 'NeXT')} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def supp_inference_table() -> str:
    """Size, key-value cache, peak memory and latency of the uncompressed and of the compressed models at every ratio."""
    lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r" & & Parameters & Weights & \multicolumn{2}{c}{KV cache} & Peak & \multicolumn{2}{c}{Batch of 1 (ms)} & "
             r"\multicolumn{2}{c}{Batch of 8 (ms)} \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Model & $\rho$ (\%) & removed (\%) & (GB) & KB/token & MB/prompt & (GB) & prefill & token & prefill & "
             r"token \\", r"\midrule"]
    for i, m in enumerate(P.MODELS):
        for j, r in enumerate([None] + P.RATIOS):
            d = inference(m, r)
            g = lambda k, n=1: f2(d[k] if d else None, n)  # noqa: E731
            cells = ["100" if r is None else f"{100 * r:.0f}", g("removed"), g("weights_gb"), g("kv_kb", 0),
                     g("kv_mb", 0), g("peak8"), g("prefill", 0), g("decode"), g("prefill8", 0), g("decode8")]
            head = rf"\multirow{{6}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            lines.append(f"{head} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(P.MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_agreement_table() -> str:
    """Agreement with the uncompressed model at every ratio, calibration seed 0."""
    methods = P.GRID_METHODS
    lines = [r"\begin{tabular}{ll" + "r" * 10 + "}", r"\toprule",
             r" & & \multicolumn{5}{c}{ScienceQA-IMG, $\rho$ (\%)} & "
             r"\multicolumn{5}{c}{SEED-Bench-IMG, $\rho$ (\%)} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
             r"Model & Method & " + " & ".join(["90", "80", "70", "60", "50"] * 2) + r" \\", r"\midrule"]
    for i, m in enumerate(P.MODELS):
        values = {}
        for meth, _ in methods:
            values[meth] = []
            for b in ("sqa", "seed"):
                fp = P.find(m, "fp16", None, b)
                for r in P.RATIOS:
                    a = P.agreement(fp, P.find(m, meth, r, b), b)
                    values[meth].append(round(a["agreement"], 1) if a else None)
        top = [max((v[j] for v in values.values() if v[j] is not None), default=None) for j in range(10)]
        for j, (meth, label) in enumerate(methods):
            cells = [r"\textbf{" + f2(x, 1) + "}" if x is not None and x == t else f2(x, 1)
                     for x, t in zip(values[meth], top)]
            head = rf"\multirow{{{len(methods)}}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            lines.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(P.MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_tvqa_table() -> str:
    """TextVQA over the parameter ratio, calibration seed 0, on four models."""
    ratios, n = (0.9, 0.7, 0.5), len(P.GRID_METHODS)
    models = [m for m in P.MODELS if m != "llavanext_13b"]
    heads = " & ".join(f"{100 * r:.0f}" for r in ratios)
    k = len(ratios)
    lines = [r"\begin{tabular}{@{}ll" + "r" * (2 * k) + "@{}}", r"\toprule",
             rf" & & \multicolumn{{{k}}}{{c}}{{Agreement, $\rho$ (\%)}} & \multicolumn{{{k}}}{{c}}{{Accuracy, $\rho$ (\%)}} \\",
             rf"\cmidrule(lr){{3-{2 + k}}}\cmidrule(l){{{3 + k}-{2 + 2 * k}}}", rf"Model & Method & {heads} & {heads} \\", r"\midrule"]
    for i, m in enumerate(models):
        got = {f: [P.grid_agreement(f, m, "tvqa", 0, r) for r in ratios] for f, _ in P.GRID_METHODS}
        cols = {f: [round(x[key], 1) if x else None for key in ("agreement", "acc") for x in v] for f, v in got.items()}
        top = [None if None in c else max(c) for c in zip(*cols.values())]
        fp = P.accuracy(P.grid_run("fp16", m, bench="tvqa"), "tvqa")
        lines.append(rf"\multirow{{{n + 1}}}{{*}}{{{P.LABEL[m]}}} & Uncompressed & \multicolumn{{{k}}}{{c}}{{100}} & "
                     rf"\multicolumn{{{k}}}{{c}}{{{f2(fp, 1)}}} \\")
        for f, label in P.GRID_METHODS:
            cells = [r"\textbf{" + f2(x, 1) + "}" if x is not None and x == t else f2(x, 1) for x, t in zip(cols[f], top)]
            lines.append(f" & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace" if i < len(models) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def image_groups(m: str) -> dict | None:
    """The questions of ScienceQA-IMG by what the uncompressed model needs to answer them (scripts/image_dependence.py), and
    whether LSVD and KML-SVD answer each right at 50%, seed 0."""
    from image_dependence import groups
    blind = f"ada-blind-fp16-{m}"
    if not P.done(blind, "sqa"):
        return None
    fp, lsvd, ours = (P.hits(P.grid_run(k, m), "sqa") for k in ("fp16", "lsvd", P.METHOD))
    return {"groups": groups(fp, P.hits(blind, "sqa")), "lsvd": lsvd, "ours": ours}


def supp_image_table() -> str:
    """ScienceQA-IMG at 50% by what the uncompressed model needs (its answers when every image is replaced by gray: the
    ada-blind runs). Accuracy of LSVD and KML-SVD on each group, and the exact McNemar test of their difference."""
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Questions & $n$ & LSVD & KML-SVD & Difference & $p$ \\", r"\midrule"]
    names = {"needs image": "need the image", "text-solvable": "text-solvable", "unsolved": "unsolved"}
    for i, m in enumerate(P.ALL_MODELS):
        got = image_groups(m)
        for j, key in enumerate(names):
            head = rf"\multirow{{3}}{{*}}{{{P.LABEL[m]}}}" if j == 0 else ""
            if got is None:
                cells = [MISSING] * 5
            else:
                qs, hl, hk = sorted(got["groups"][key]), got["lsvd"], got["ours"]
                al, ak = 100 * sum(hl[q] for q in qs) / len(qs), 100 * sum(hk[q] for q in qs) / len(qs)
                _, _, pv = P.mcnemar({q: hk[q] for q in qs}, {q: hl[q] for q in qs})
                cells = [f"{len(qs):,}".replace(",", "{,}"), f2(al), f2(ak), rf"${ak - al:+.2f}$", pval(pv)]
            lines.append(f"{head} & {names[key]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(P.ALL_MODELS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def supp_variants_table(registry: list | None = None, bench: str = "sqa") -> str:
    """The further factorizations and calibrations at 50% on ScienceQA-IMG (A40; SmolVLM's COCO calibrations on the V100).
    With SUPP_SEED and "seed", those on SEED-Bench-IMG."""
    registry = P.SUPP_VARIANTS if registry is None else registry
    lines = [r"\begin{tabular}{lllrrrr}", r"\toprule",
             r"Model & Factors & Calibration & Acc. & Agr. & R$\to$W & W$\to$R \\", r"\midrule"]
    blocks = list(dict.fromkeys(v[0] for v in registry))              # in registry order
    for i, block in enumerate(blocks):
        m, _, gpu = block.partition("@")
        rows = [r for r in registry if r[0] == block]
        fp = "v100-fp16-smolvlm" if gpu == "v100" else f"a40-fp16-{m}"
        label = P.LABEL[m] + (", V100" if gpu == "v100" else "")
        for j, (_, factors, calib, run) in enumerate(rows):
            a = P.agreement(fp, run if run and P.done(run, bench) else None, bench)
            head = rf"\multirow{{{len(rows)}}}{{*}}{{{label}}}" if j == 0 else ""
            calib = calib.replace("1,024", "1{,}024")
            cells = [f2(P.accuracy(run, bench) if a else None), f2(a["agreement"] if a else None),
                     f2(a["r2w"] if a else None), f2(a["w2r"] if a else None)]
            lines.append(f"{head} & {factors} & {calib} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if i < len(blocks) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


TABLES = {"agreement": agreement_table, "supp_accuracy": supp_accuracy_table, "published": published_table, "diagnostics": diagnostics_table,
          "ablation": ablation_table, "cost": cost_table, "main": main_table, "supp_loss": supp_loss_table,
          "supp_outputs": supp_outputs_table, "supp_ablation_answers": supp_ablation_answers_table,
          "supp_ablation": supp_ablation_table, "supp_targets": supp_targets_table,
          "supp_sizes": supp_sizes_table, "supp_domain": supp_domain_table, "supp_trace": supp_trace_table,
          "supp_agreement": supp_agreement_table, "supp_tvqa": supp_tvqa_table,
          "supp_changes": supp_changes_table, "supp_objective": supp_objective_table, "supp_inference": supp_inference_table,
          "supp_image": supp_image_table, "supp_variants": supp_variants_table,
          "supp_seed": lambda: supp_variants_table(P.SUPP_SEED, "seed")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "paper" / "tables")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    for name, fn in TABLES.items():
        tex = fn()
        (args.dir / f"{name}.tex").write_text("% Generated by scripts/make_paper_tables.py; do not edit.\n" + tex)
        print(f"{name}: {tex.count('??')} missing value(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
