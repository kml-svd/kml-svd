#!/usr/bin/env python3
"""Every number quoted in the text, as LaTeX macros.

    python3 scripts/make_paper_numbers.py [--out paper/tables/numbers.tex]

Reads out/runs/<run>/{metrics.json, per_question/, predictions/, monitor.json, bench.json, fidelity.json,
fidelity.npz} and the curvature diagnostics summarized by scripts/analyze_diagnostics.py into results/diagnostics/<run>.json.
A number whose runs have not finished is written as a bold "??".

Where the text states more than a number (a sign, an order, a list that is not empty), the function that
computes it prints a WARNING once the runs no longer support the sentence.

In the names, Kml is KML-SVD (paper_runs.METHOD), Tok the token-level fit, Kl the KL-nearest product of single tokens where
it stands beside the two other criteria (the same factors), Nkp the Frobenius-nearest product.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSING = r"\textbf{??}"
WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen"]

sys.path.insert(0, str(ROOT / "scripts"))
import analyze_fidelity as F  # noqa: E402
import make_paper_tables as T  # noqa: E402
import paper_runs as P  # noqa: E402

PAIRS = [(m, b) for m in P.ALL_MODELS for b in P.GRID_BENCHES]
PUB_BENCH = {"sqa": "sqa-img", "seed": "seed-img"}
PUB_METHODS = ("svd-llm", "qsvd-noq", "wsvd-noq", "lsvd-noq", "iosvd")
ODD = ("llava15_7b", "pope")                       # the pair on which the form of the answers matters most


def warn(claim: str) -> None:
    print(f"WARNING: {claim}; revise the text", file=sys.stderr)


def fmt(v, digits: int = 1) -> str:
    """A number as LaTeX: thousands grouped, a minus sign (not a hyphen) in text and in math."""
    if v is None:
        return MISSING
    s = f"{v:,}".replace(",", "{,}") if isinstance(v, int) else f"{v:.{digits}f}"
    return r"\ensuremath{-}" + s[1:] if s.startswith("-") else s


def span(tag: str, values: list, digits: int = 1, scale: float = 1.0) -> dict[str, str]:
    """{tagLo, tagHi}: the smallest and the largest value, or MISSING if any is missing."""
    if not values or any(v is None for v in values):
        return {tag + "Lo": MISSING, tag + "Hi": MISSING}
    lo, hi = scale * min(values), scale * max(values)
    if digits == 0:
        lo, hi = int(round(lo)), int(round(hi))
    return {tag + "Lo": fmt(lo, digits), tag + "Hi": fmt(hi, digits)}


def sig(tag: str, values: list) -> dict[str, str]:
    """span() with two significant digits, for values over orders of magnitude."""
    if not values or any(v is None for v in values):
        return span(tag, [None])
    one = lambda v: fmt(round(v, 1 - math.floor(math.log10(v))), max(0, 1 - math.floor(math.log10(v))))  # noqa: E731
    return {tag + "Lo": one(min(values)), tag + "Hi": one(max(values))}


def listing(names: list[str]) -> str:
    """'A, B and C'; 'none' when empty."""
    return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def label_list(models: list[str]) -> str:
    return listing([P.LABEL[m] for m in models])


def label_pairs(pairs: list[tuple[str, str]]) -> str:
    """Pairs of a model and a benchmark in words, the models with the same benchmarks together: 'A and B on TextVQA'."""
    bench = dict(sqa="ScienceQA-IMG", seed="SEED-Bench-IMG", pope="POPE", tvqa="TextVQA")
    groups: dict[tuple, list] = {}
    for m in dict.fromkeys(m for m, _ in pairs):
        groups.setdefault(tuple(b for n, b in pairs if n == m), []).append(P.LABEL[m])
    return listing([f"{listing(models)} on {listing([bench[b] for b in bs])}" for bs, models in groups.items()])


def questions() -> dict[str, str]:
    count = lambda b: len(P.load_answers(P.grid_run("fp16", "llava15_7b", bench=b), b)[0])  # noqa: E731
    return {"nSQA": fmt(count("sqa")), "nSEED": fmt(count("seed")), "nPOPE": fmt(count("pope")), "nTVQA": fmt(count("tvqa")),
            "nHeld": fmt(256)}


# ---------------------------------------------------------------- where the curvature sits

def curvature() -> dict[str, str]:
    """Fig. tokens and Table diagnostics: the image tokens' shares at the first pass, and after two weighted passes; the leverage
    of the gradients under K-FAC's factors, by token type, relative to its mean over all tokens; and the effective number of
    calibration problems behind the two weighted input factors."""
    out: dict[str, str] = {}
    first = lambda key: [P.diag_value(P.PASS0_DIAG[m], key) for m in P.ALL_MODELS]  # noqa: E731
    out |= span("imgTok", first("share_tokens_image"), 0, 100)
    out |= span("imgX", first("share_x2_image"), 0, 100)
    out |= span("imgFish", first("share_fisher_image"), 1, 100)
    out |= span("nkpImgX", [P.diag_value(P.NKP_DIAG[m], "rw_share_image", 2) for m in P.ALL_MODELS], 1, 100)
    out |= span("klImgX", [P.diag_value(P.KL_DIAG[m], "rw_share_image", 2) for m in P.ALL_MODELS], 1, 100)
    lev = [(F.summary(P.loss_run("kfac", m)) or {}).get("leverage") for m in P.ALL_MODELS]
    for kind, tag, digits in (("image", "Img", 2), ("text", "Text", 1), ("first", "First", 0)):
        out |= span("lev" + tag, [None if x is None else x[kind] for x in lev], digits)
    import csv
    with open(ROOT / "results" / "curvature_layers.csv", newline="") as f:
        if any(float(r["share_fisher_image"]) >= float(r["share_tokens_image"]) for r in csv.DictReader(f)
               if r["share_fisher_image"] != "nan"):
            warn("in some layer, the image tokens' share of the curvature is not below their share of the tokens")
    spread = {k: [T.weight_spread(k, m, "effective_samples") for m in P.ALL_MODELS] for k in ("nkp", "kl")}
    for k, v in spread.items():
        out |= span(k + "Samp", [None if x is None else x["mean"] for x in v], 0)
    n = max(T.monitor_summary("kl", m)["samples"] for m in P.MODELS)
    if max(x["mean"] for x in spread["nkp"]) >= n / 3:
        warn("the Frobenius-nearest factors rest on more than a third of the calibration sequences")
    return out | {"nCalib": fmt(n)}


# ---------------------------------------------------------------- predicted and measured loss

def predicted_loss() -> dict[str, str]:
    """Fig. predicted and Table loss: how far the measured loss strays from the predicted one, over the input directions of the
    components and over the heads, for the curvature that the factors stand for; how much loss (Eq. fisher) each truncation
    causes; and the output errors by token type."""
    got = {k: {m: F.summary(P.loss_run(k, m)) for m in P.ALL_MODELS} for k in ("kfac", "nkp", "kl", P.METHOD)}
    done = lambda k, s: s is not None and ("own_seq" if k == P.METHOD else "held_tok") in s  # noqa: E731
    got = {k: {m: s if done(k, s) else None for m, s in row.items()} for k, row in got.items()}
    out: dict[str, str] = {}
    pick = lambda k, f: [None if s is None else f(s) for s in got[k].values()]  # noqa: E731
    for k, tag in (("kfac", "Kfac"), ("nkp", "Nkp"), ("kl", "Kl"), (P.METHOD, "Kml")):
        directions, heads = (pick(k, lambda s, i=i: T.ratio_quantiles(k, s)[i]) for i in (0, 1))      # percentiles 5, 25, 50, 75, 95
        if k in ("kfac", "kl", P.METHOD):
            out |= sig("dirLow" + tag, [None if q is None else q[0] for q in directions])
        if k in ("nkp", P.METHOD):
            out |= sig("dirMed" + tag, [None if q is None else q[2] for q in directions])
        out |= span("headSpread" + tag, [None if q is None else q[4] / q[0] for q in heads], 0)
        if k in ("kl", P.METHOD):
            out |= sig("headMed" + tag, [None if q is None else q[2] for q in heads])
        if k in ("kfac", "kl"):
            out |= sig("top" + tag, pick(k, lambda s: s["held_tok"]["top_head_ratio"]))
        if k in ("kfac", P.METHOD):
            out |= span("first" + tag, pick(k, lambda s: 100 * s["relative_output_error"]["first"]), 0 if k == "kfac" else 1)
    low = [T.ratio_quantiles("kfac", s)[0][0] for s in got["kfac"].values() if s]
    if 2 * sum(v < 0.15 for v in low) <= len(low):
        warn("K-FAC does not overestimate many directions by an order of magnitude on most models")
    top = {k: [s["held_tok"]["top_head_ratio"] for s in got[k].values() if s] for k in ("kfac", "kl")}
    if max(top["kfac"]) >= 0.75 or min(top["kl"]) < 1:
        warn("K-FAC does not overestimate the heads that it takes for the most important, or the KL fit does")
    whole = [T.ratio_quantiles(P.METHOD, s)[0] for s in got[P.METHOD].values() if s]
    if whole and (min(q[0] for q in whole) < 0.5 or max(q[2] for q in whole) > 2):
        warn("the predictions of KML-SVD for whole responses are not as reliable as those of the KL fit for single tokens")

    def less(m: str, *types: str) -> float | None:
        """By how many percent the truncation of KML-SVD causes less loss than K-FAC's, on all tokens or on some types."""
        a, b = got[P.METHOD][m], got["kfac"][m]
        part = lambda s: s["held_tok"]["measured"] * (sum(s["held_loss_by_type"][t] for t in types) if types else 1)  # noqa: E731
        return None if None in (a, b) else 100 * (1 - part(a) / part(b))

    out |= span("lossKml", [less(m) for m in P.ALL_MODELS], 0)
    out |= span("textLossKml", [less(m, "prompt", "response") for m in P.ALL_MODELS], 0)
    out |= span("imgLossKml", pick(P.METHOD, lambda s: 100 * s["held_loss_by_type"]["image"]), 0)
    err = lambda k, m, t: got[k][m]["relative_output_error"][t]  # noqa: E731
    for m in P.ALL_MODELS:
        if None in (got[P.METHOD][m], got["kfac"][m]):
            continue
        if less(m) <= 0:
            warn(f"the truncation of KML-SVD does not cause less loss than K-FAC's on {m}")
        if not (err("kfac", m, "image") < err(P.METHOD, m, "image") and err(P.METHOD, m, "first") < err("kfac", m, "first")
                and abs(err(P.METHOD, m, "text") / err("kfac", m, "text") - 1) < 0.2):
            warn(f"the output errors by token type on {m} do not follow the text")
    return out


# ---------------------------------------------------------------- accuracy and agreement

def published_at_half() -> dict[str, str]:
    """Table published, rho = 50%: in how many of its ten columns KML-SVD (mean over the seeds) is more accurate than every
    published result, and in how many LSVD's published accuracy is higher, both as the table prints them."""
    pub, best, above = P.published(), 0, 0
    of = lambda m, meth, b: pub.get((P.PUBLISHED_KEY[m], meth, PUB_BENCH[b], "50"))  # noqa: E731
    for b in ("sqa", "seed"):
        for m in P.MODELS:
            ours = round(statistics.mean(P.grid_values(P.METHOD, m, b, "acc")), 1)
            best += ours > max(round(v, 1) for meth in PUB_METHODS if (v := of(m, meth, b)) is not None)
            above += round(of(m, "lsvd-noq", b), 1) > ours
    return {"kmlBestN": WORDS[best], "lsvdAboveN": WORDS[above]}


def comparison() -> dict[str, str]:
    """Table agreement (rho = 50%, three calibration seeds): KML-SVD against LSVD's released code and K-FAC, and the token-level
    fit against K-FAC, on every pair of a model and a benchmark."""
    vals = {(k, q): P.grid_values(k, *q, "agreement") for k, _ in P.GRID_METHODS for q in PAIRS}
    if None in vals.values():
        raise SystemExit("runs of the main comparison (Table agreement) are missing")
    mean = {kq: statistics.mean(v) for kq, v in vals.items()}
    gain = lambda a, b: {q: mean[a, q] - mean[b, q] for q in PAIRS}  # noqa: E731

    def significant(a: str, b: str) -> tuple[list, list]:
        """The pairs on which a agrees more, or less, than b with every seed (exact McNemar test on the questions, p < 0.05)."""
        tests = {q: [P.mcnemar(*(P.grid_agreement(k, *q, s)["agree"] for k in (a, b))) for s in P.SEEDS] for q in PAIRS}
        return ([q for q, v in tests.items() if all(x > y and p < 0.05 for x, y, p in v)],
                [q for q, v in tests.items() if all(x < y and p < 0.05 for x, y, p in v)])

    out = {"pairsN": fmt(len(PAIRS))}
    for a, b, tag in ((P.METHOD, "lsvd", "Lsvd"), (P.METHOD, "kfac", "Kfac"), ("kl", "kfac", "Kfac")):
        who, (better, worse) = "kml" if a == P.METHOD else "tok", significant(a, b)
        out[f"{who}Over{tag}"], out[f"{who}Sig{tag}"] = fmt(sum(v > 0 for v in gain(a, b).values())), fmt(len(better))
        if a == P.METHOD and worse:
            warn(f"KML-SVD agrees significantly less than {b} with every seed on {label_pairs(worse)}")
        if a == "kl":
            out["tokLowerKfac"] = label_pairs(worse)
            if not worse:
                warn("the token-level fit is significantly behind K-FAC nowhere, and the text names pairs")
    ours, token = gain(P.METHOD, "kfac"), gain("kl", "kfac")
    on = lambda g, b: [g[q] for q in PAIRS if q[1] == b]  # noqa: E731
    out |= span("kmlGainSqa", on(ours, "sqa")) | span("tokGainSqa", on(token, "sqa")) | span("kmlGainTvqa", on(ours, "tvqa"))
    if min(on(ours, "sqa") + on(ours, "tvqa") + on(token, "sqa")) <= 0:
        warn("KML-SVD on ScienceQA-IMG or TextVQA, or the token-level fit on ScienceQA-IMG, does not gain on every model")
    # SEED-Bench-IMG, outside the domain of the calibration: the models on which KML-SVD gains on K-FAC, and the others
    up, down = ({q: abs(v) for q, v in ours.items() if q[1] == "seed" and (v > 0) == s} for s in (True, False))
    out |= span("kmlGainSeedUp", list(up.values())) | {
        "kmlGainSeedUpN": WORDS[len(up)], "kmlGainSeedDown": fmt(max(down.values(), default=0.0)),
        "kmlGainSeedDownModels": label_list([m for m, _ in down])}
    out |= span("kmlTvqa", [mean[P.METHOD, q] for q in PAIRS if q[1] == "tvqa"], 0)
    if any(max(mean[k, q] for k in ("lsvd", "kfac", "kl")) >= mean[P.METHOD, q] for q in PAIRS if q[1] == "tvqa"):
        warn("KML-SVD does not keep the most answers of TextVQA on every model")
    text = on(token, "tvqa")
    out |= {"tokTvqaUpN": WORDS[sum(v > 0 for v in text)], "tokTvqaUpMax": fmt(max(text)), "tokTvqaDownMax": fmt(-min(text))}
    over = gain(P.METHOD, "kl").values()
    better, worse = significant(P.METHOD, "kl")
    out |= {"overTokN": fmt(sum(v > 0 for v in over)), "overTokMean": fmt(statistics.mean(over)), "overTokMax": fmt(max(over)),
            "overTokMin": fmt(min(over)), "overTokSig": fmt(len(better)), "underTokSig": fmt(len(worse))}
    # The share of the changed answers over that of a baseline, geometric mean over the pairs
    for b, tag in (("lsvd", "Lsvd"), ("kfac", "Kfac")):
        ratio = statistics.geometric_mean((100 - mean[P.METHOD, q]) / (100 - mean[b, q]) for q in PAIRS)
        out["chgKml" + tag] = fmt(100 * (1 - ratio), 0)
    # Accuracy, as the table prints it (one decimal), so that a tie in the table is a tie in the text
    acc = {q: [round(statistics.mean(P.grid_values(k, *q, "acc")), 1) for k in (P.METHOD, "lsvd")] for q in PAIRS}
    behind = [y - x for x, y in acc.values() if x < y]
    return out | {"accOverLsvd": fmt(sum(x > y for x, y in acc.values())), "accUnderLsvd": fmt(len(behind)),
                  "accUnderLsvdMax": fmt(max(behind, default=0.0))}


def answer_format() -> dict[str, str]:
    """POPE at 50%, where LLaVA-1.5 can write 1 or 0 for yes or no; means over the seeds, from the answers as written (ada-praw-*):
    how often it does, and the agreement with 1 read as yes and 0 as no."""
    m, b = ODD
    read = {"1": "YES", "0": "NO"}

    def one(grid: str) -> tuple[float, dict] | None:
        """The share of answers written as a digit, and every answer with the digits read."""
        run = grid.replace("ada-", "ada-praw-", 1)
        p = P.RUNS / run / "predictions" / "POPE_raw.json"
        if not p.exists():
            return None
        raw, seen = json.loads(p.read_text()), P.load_answers(run, b)[0]
        if seen != P.load_answers(grid, b)[0]:
            warn(f"{run} does not repeat the answers of {grid}")
        return 100 * sum(v in read for v in raw.values()) / len(raw), {q: read.get(raw[q], seen[q]) for q in raw}

    out, same, fp = {}, {}, one(P.grid_run("fp16", m))
    out["popeDigFp"] = fmt(None if fp is None else fp[0], 0)
    for k, tag in (("lsvd", "Lsvd"), ("kfac", "Kfac"), (P.METHOD, "Kml")):
        got = [one(P.grid_run(k, m, s)) for s in P.SEEDS]
        ok = fp is not None and None not in got
        same[k] = statistics.mean(100 * sum(a[q] == fp[1][q] for q in a) / len(a) for _, a in got) if ok else None
        out |= {f"popeDig{tag}": fmt(statistics.mean(x for x, _ in got) if ok else None, 0), f"popeRead{tag}": fmt(same[k])}
    if None not in same.values() and max(same.values()) - min(same.values()) > 5:
        warn("with 1 and 0 read as yes and no, more than 5 points are left between the methods on POPE")
    return out


def image_questions() -> dict[str, str]:
    """Table s-image: on how many models KML-SVD is significantly more accurate than LSVD on the questions that the
    uncompressed model answers right only when it sees the image."""
    better, worse = [], []
    for m in P.ALL_MODELS:
        if (got := T.image_groups(m)) is None:
            return {"imgNeedKmlN": MISSING}
        a, b, p = P.mcnemar(*({q: got[k][q] for q in got["groups"]["needs image"]} for k in ("ours", "lsvd")))
        if p < 0.05:
            (better if a > b else worse).append(m)
    if worse or not better:
        warn("a model loses significantly on the questions that need the image, or none gains")
    return {"imgNeedKmlN": WORDS[len(better)]}


# ---------------------------------------------------------------- the outputs on longer texts

def divergence() -> dict[str, str]:
    """Table outputs: by how many percent the KL divergence per token of KML-SVD is below the baselines' at 50%, means over the
    three calibration seeds; and that of the token-level fit against K-FAC."""
    def less(k: str, base: str, dom: str) -> list[float]:
        v = [[statistics.mean(P.outputs_by_seed(x, m, dom, "kl_per_token")) for x in (k, base)] for m in P.ALL_MODELS]
        return [100 * (1 - a / b) for a, b in v]

    out: dict[str, str] = {}
    for dom, d in (("sqa", "Sqa"), ("coco", "Coco")):
        for base, tag in (("kfac", "Kfac"), ("lsvd", "Lsvd")):
            v = less(P.METHOD, base, dom)
            out |= span(f"kml{d}{tag}", v, 0)
            if min(v) <= 0:
                warn(f"on {dom}, the outputs of KML-SVD diverge more than those of {base} on some model")
    v = less("kl", "kfac", "sqa")
    out |= span("tokSqaKfac", v, 0)
    if min(v) <= 0:
        warn("the token-level fit does not diverge less than K-FAC on every model on the explanations")
    v = dict(zip(P.ALL_MODELS, less("kl", "kfac", "coco")))                # another domain: a gain on most models only
    more = [m for m, x in v.items() if x <= 0]
    if len(more) != 1:
        warn(f"on COCO, the token-level fit diverges more than K-FAC on {len(more)} models, not on one")
    return out | span("tokCocoLess", [x for x in v.values() if x > 0], 0) | {
        "tokCocoLessN": WORDS[len(v) - len(more)], "tokCocoMore": fmt(-min(v.values()), 0), "tokCocoMoreModels": label_list(more)}


def ratio_sweep() -> dict[str, str]:
    """Fig. ratios, seed 0, five models, 90 to 30%: on how many combinations KML-SVD diverges less, or changes fewer answers, than
    the baselines; the same for the answers of SEED-Bench-IMG against K-FAC, 90 to 50% (Table s-agreement); and the parameter ratio at which K-FAC diverges as little as KML-SVD does at 50%, interpolated in the
    logarithm of the divergence on the explanations."""
    ratios = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    get = lambda k, m, r, dom: P.outputs(k, m, 0, r)[dom]["kl_per_token"]  # noqa: E731
    ans = lambda k, m, r: P.agreement(P.grid_run("fp16", m), P.grid_run(k, m, 0, r), "sqa")["agreement"]  # noqa: E731
    keys = [(m, r, dom) for m in P.MODELS for r in ratios for dom in ("sqa", "coco")]
    out = {"ratDivN": fmt(len(keys))}
    # by how much the order changes where it does, rounded up; the explanations of Qwen2-VL at 90 and 80% are told apart in the text
    apart, over = [("qwen2vl_7b", r, "sqa") for r in (0.9, 0.8)], []
    for base, tag in (("kfac", "Kfac"), ("lsvd", "Lsvd")):
        v = {q: get(P.METHOD, *q) / get(base, *q) for q in keys}
        out["ratDiv" + tag] = fmt(sum(x < 1 for x in v.values()))
        over += [100 * (x - 1) for q, x in v.items() if x > 1 and q not in apart]
        if base == "kfac" and any(v[q] <= 1 or get("kl", *q) <= get("kfac", *q) for q in apart):
            warn("KML-SVD or the token-level fit does not diverge more than K-FAC on the explanations of Qwen2-VL at 90 and 80%")
    out["ratOver"] = fmt(math.ceil(max(over)))
    v = [ans(P.METHOD, m, r) > ans("kfac", m, r) for m in P.MODELS for r in ratios]
    out |= {"ratAnsN": fmt(len(v)), "ratAnsKfac": fmt(sum(v))}
    # SEED-Bench-IMG, down to 50%: close at the mild ratios, KML-SVD ahead below
    seed = lambda k, m, r: P.agreement(P.grid_run("fp16", m, bench="seed"), P.find(m, k, r, "seed"), "seed")["agreement"]  # noqa: E731
    lead = {(m, r): seed(P.METHOD, m, r) - seed("kfac", m, r) for m in P.MODELS for r in P.RATIOS}
    mild, rest = ([v for (_, r), v in lead.items() if (r >= 0.8) == s] for s in (True, False))
    out |= {"ratSeedMild": fmt(max(abs(v) for v in mild)), "ratSeedN": fmt(len(rest)), "ratSeedKfac": fmt(sum(v > 0 for v in rest))}
    if max(abs(v) for v in mild) > 1 or 3 * sum(v > 0 for v in rest) <= 2 * len(rest):
        warn("on SEED-Bench-IMG, KML-SVD and K-FAC are not close at 90 and 80%, or KML-SVD does not lead at 70 to 50%")
    same = []
    for m in P.MODELS:
        goal, y, at = get(P.METHOD, m, 0.5, "sqa"), [get("kfac", m, r, "sqa") for r in ratios], None
        for (r0, a), (r1, b) in zip(zip(ratios, y), zip(ratios[1:], y[1:])):
            if a <= goal <= b:
                at = 100 * (r0 + (r1 - r0) * (math.log(goal) - math.log(a)) / (math.log(b) - math.log(a)))
        same.append(at)
    return out | span("ratEquiv", same, 0)


def saturated_heads() -> dict[str, str]:
    """Table trace: what is behind the divergence of KML-SVD and of the token-level fit on the explanations of Qwen2-VL at 90 and
    80%. The tokens that diverge by more than a nat, the attention that the two heads give to the first token there, and the
    divergence with their original weights."""
    m, two, both = "qwen2vl_7b", ["27.q_proj.10", "27.q_proj.13"], (P.METHOD, "kl")
    got = {(k, r): P.trace(k, r) for k in both for r in (0.9, 0.8)}
    if any(sorted(t["heads"]) != two for t in got.values()):
        warn(f"the traces do not all lead to {two}")
    high, texts = got[(P.METHOD, 0.9)], [r for k in both for r in got[(k, 0.9)]["texts"]]
    if any(len(r["without_layer"]) != 28 or r["layer"] != 27 for r in texts):
        warn("not every text leads to the last layer")
    at = lambda model, key: [v for r in texts for v in r[model][key]]  # noqa: E731
    kl = lambda k, model, r: (lambda o: None if o is None else o["sqa"]["kl_per_token"])(P.outputs(k, model, 0, r))  # noqa: E731
    out = {"trcTokens": fmt(100 * high["diverging"] / high["tokens"], 1), "trcShare": fmt(100 * high["their_share"], 0),
           "trcFirst": rf"\ensuremath{{10^{{{math.ceil(math.log10(max(at('original', 'diverging'))))}}}}}",
           "trcThen": fmt(math.floor(100 * min(at("compressed", "diverging"))), 0), "trcTexts": WORDS[len(high["texts"])],
           "trcKml": fmt(100 * (1 - high["sqa"]["kl_per_token"] / kl("kfac", m, 0.9)), 0)} | span("trcValue", at("original", "value"), 1)
    out |= span("trcLayer", [100 * (1 - r["without_layer"][27] / r["divergence"]) for r in texts], 0)
    out |= span("trcHead", [100 * (1 - r["without_head"][h] / r["divergence"]) for r in texts for h in (10, 13)], 0)
    for (k, r), t in got.items():
        if not t["sqa"]["kl_per_token"] < kl("kfac", m, r) < kl(k, m, r):
            warn(f"{k} at {r:g} does not diverge more than K-FAC before, and less after, its two heads are restored")
        ans = [P.agreement(P.grid_run("fp16", m), P.grid_run(x, m, 0, r), "sqa")["agreement"] for x in (k, "kfac")]
        if ans[0] < ans[1]:
            warn(f"{k} changes more answers of Qwen2-VL than K-FAC at {r:g}")
    new, base = kl(P.METHOD, "qwen25vl_7b", 0.9), kl("kfac", "qwen25vl_7b", 0.9)
    if new is not None and new >= base:
        warn("KML-SVD does not diverge less than K-FAC on Qwen2.5-VL at 90%")
    return out | {"trcNewKml": fmt(new, 3), "trcNewKfac": fmt(base, 3)}


# ---------------------------------------------------------------- what makes the gain

def ablations() -> dict[str, str]:
    """Table ablation: differences between rows at 50%, seed 0, in the divergence on held-out explanations or on descriptions of
    COCO images (percent), and in the agreement on ScienceQA-IMG (points)."""
    ours = P.METHOD

    def agr(a: str, b: str, m: str) -> float | None:
        x, y = P.grid_agreement(a, m, "sqa"), P.grid_agreement(b, m, "sqa")
        return None if None in (x, y) else x["agreement"] - y["agreement"]

    def div(a: str, b: str, dom: str = "sqa") -> list[float | None]:
        pairs = [(P.outputs(a, m), P.outputs(b, m)) for m in P.MODELS]
        return [None if None in q else 100 * (q[0][dom]["kl_per_token"] / q[1][dom]["kl_per_token"] - 1) for q in pairs]

    out: dict[str, str] = {}
    for a, b, tag in (("nkp", "kfac", "Nkp"), ("kfac_both", "kfac", "KfacBoth"), (ours + "8", ours, "KmlEight"), (ours + "mixx", ours, "KmlMixx"),
                      (ours + "mixg", ours, "KmlMixg"), ("klf0", "kl", "TokFirst"), ("gkl", "kl", "TokType"), ("kfac_sv", "kfac", "KfacSv"),
                      (ours + "_sv", ours, "KmlSv"), ("mixed_both", ours, "MixedSqa")):
        out |= span(f"div{tag}", div(a, b), 0)
    del out["divTokFirstLo"]                                                           # the text gives the largest alone
    # Reductions, as positive numbers
    for a, b, dom, tag in (("facts", "kfac", "sqa", "Facts"), ("skl", "kl", "sqa", "Skl"), (ours, "skl", "sqa", "KmlSkl"),
                           (ours, "kl", "sqa", "KmlTok"), (ours, "kl", "coco", "KmlTokCoco"), (ours, "kfac_both", "sqa", "KmlKfacBoth"),
                           (ours, "snkp_both", "sqa", "KmlSnkpBoth"), ("coco_both", ours, "coco", "CocoNear"),
                           ("mixed_both", ours, "coco", "MixedCoco")):
        v = div(a, b, dom)
        out |= span(f"div{tag}Less", [None if x is None else -x for x in v], 0)
        if None not in v and max(v) >= 0:
            warn(f"{a} does not lower the divergence of {b} on every model ({dom})")
    out |= span("divCocoFar", [1 + x / 100 for x in div("coco_both", ours)], 1)        # calibrated on COCO, on the explanations
    for title, (kfac, token, _) in T.DOMAINS:                                          # the token-level fit and K-FAC, same targets
        if any(x >= 0 for dom in ("sqa", "coco") for x in div(token, kfac, dom)):
            warn(f"calibrated on {title}, {token} does not diverge less than {kfac} on every model and text")

    known = lambda v: None not in v  # noqa: E731
    for v, what in ((div(ours + "mixx", ours), "the KL-nearest X with K-FAC's G"), (div(ours + "mixg", ours), "the KL-nearest G with K-FAC's X")):
        if known(v) and min(v) <= 0:
            warn(f"{what} does not raise the divergence of KML-SVD on every model")
    for v, what in ((div(ours + "8", ours), "eight passes with KML-SVD"), (div("kfac_both", "kfac"), "both kinds of targets with K-FAC")):
        if known(v) and (min(v) < -10 or max(v) > 10):
            warn(f"{what}: the divergence changes by more than 10%")
    single, whole = div("kl", "nkp"), div(ours, "snkp_both")                           # the criterion alone, on two curvatures
    if known(whole) and any(w > s for s, w in zip(single, whole)):
        warn("the criterion lowers the divergence less for whole responses than for single tokens on some model")
    llava = [m.startswith("llava") for m in P.MODELS]
    uniform = div(ours + "_uniform", ours)
    out |= span("divKmlUniLlava", [x for x, is_llava in zip(uniform, llava) if is_llava], 0)
    out |= span("agrKmlUniLess", [None if (v := agr(ours + "_uniform", ours, m)) is None else -v for m in P.MODELS])
    if known(uniform) and (min(x for x, y in zip(uniform, llava) if y) < 50 or max(abs(x) for x, y in zip(uniform, llava) if not y) > 10):
        warn("equal ranks do not raise the divergence on the LLaVA models alone")
    if min(div("nkp", "facts")) <= 0:
        warn("the Frobenius-nearest product does not diverge more than FACTS on every model")
    below = div(ours + "_sv", "kfac")
    out["svBelowN"] = "all" if max(below) < 0 else WORDS[sum(v < 0 for v in below)]
    for k in ("kfac", "nkp", "facts"):
        if min(div(k, "kl")) <= 0 or max(agr(k, "kl", m) for m in P.MODELS) >= 0:
            warn(f"for the curvature of K-FAC, the KL-nearest factors do not have a lower divergence and a higher agreement than {k}")
    # Whole responses with drawn targets alone, against KML-SVD, which adds them to the reference answers
    q = "qwen2vl_7b"
    out |= {"agrSklSamQwen": fmt(P.grid_agreement("skl_sampled", q, "sqa")["agreement"]),
            "agrKmlQwen": fmt(P.grid_agreement(ours, q, "sqa")["agreement"])}
    if sum(v < 0 for v in div("skl_sampled", ours)) < 4:
        warn("drawn targets alone do not lower the divergence of KML-SVD on most models")
    if any(P.grid_agreement("skl_sampled", m, "tvqa")["agreement"] <= P.grid_agreement(ours, m, "tvqa")["agreement"] for m in P.MODELS):
        warn("drawn targets alone do not keep more answers on TextVQA than KML-SVD on every model")
    return out


def sample_sizes() -> dict[str, str]:
    """The divergence on held-out explanations with KML-SVD calibrated on 512 problems relative to 256, and with 32 against
    K-FAC with 256, on three models."""
    models = T.SIZE_MODELS
    kl = lambda k, m: (lambda o: None if o is None else o["sqa"]["kl_per_token"])(P.outputs(k, m))  # noqa: E731
    many = [None if (v := kl(P.METHOD + "_n512", m)) is None else 100 * (1 - v / kl(P.METHOD, m)) for m in models]
    few = [(kl(P.METHOD + "_n32", m), kl("kfac", m)) for m in models]
    if any(a is not None and a >= b for a, b in few):
        warn("KML-SVD on 32 problems does not diverge less than K-FAC on 256 on all three models")
    if None not in many and min(many) <= 0:
        warn("512 problems do not lower the divergence of KML-SVD on all three models")
    return span("sampManyKmlLess", many, 0)


def objective() -> dict[str, str]:
    """The KL objective of KML-SVD across passes (its --monitor runs)."""
    got = [T.monitor_summary(P.METHOD, m) for m in P.MODELS]
    if None in got:
        return {"objSteps": WORDS[8], "objLayers": MISSING} | span("objTwo", [None])
    if any(s["layers_decreasing"][k] != s["layers"] for s in got for k in range(2)):
        warn("the KL objective of KML-SVD does not fall at both passes in every layer")
    return {"objSteps": WORDS[max(max(s["objective"]) for s in got)], "objLayers": fmt(sum(s["layers"] for s in got))} | span(
        "objTwo", [s["share_of_decrease"][2] for s in got], 0, 100)


def precision() -> dict[str, str]:
    """Rounding in the sums of the factors, which are in float32: the largest diagonal shift that a Cholesky factorization
    needed (kron.cholesky_lower), and what sums in float64 change (--precise)."""
    big = "llavanext_13b"
    shift = lambda runs: max(json.loads((P.RUNS / r / "metrics.json").read_text())["factors"]["max_diag_shift"] for r in runs)  # noqa: E731
    power = lambda v: "0" if v == 0 else rf"\ensuremath{{10^{{{round(math.log10(v))}}}}}"  # noqa: E731
    at_half = lambda f, models: shift([P.fidelity_run(f, m, s) for m in models for s in P.SEEDS])  # noqa: E731
    ours, token = at_half(P.METHOD, P.ALL_MODELS), at_half("kl", [m for m in P.ALL_MODELS if m != big])
    if ours != token:
        warn("the diagonal shift of KML-SVD and, but for the 13B model, of the token-level fit is not the same")
    if shift([P.fidelity_run(f, big) for f in ("klf64", "kfacf64")]) != 0:
        warn("sums in float64 do not remove the diagonal shift on the 13B model")
    change = lambda f, models: [abs(100 * (P.outputs(f + "f64", m)[d]["kl_per_token"] / P.outputs(f, m)[d]["kl_per_token"] - 1))  # noqa: E731
                                for m in models for d in ("sqa", "coco")]
    more = [P.fidelity_run(P.METHOD + k, m) for k in ("3", "8") for m in P.MODELS] + [P.monitor_run(P.METHOD, m) for m in P.MODELS]
    return {"shiftKml": power(ours), "shiftKmlPasses": power(shift(more)), "shiftTokBig": power(at_half("kl", [big])),
            "shiftMore": power(shift([f"ada-mon-{big}"])),
            "precTok": fmt(max(change("kl", P.MODELS))), "precKfac": fmt(max(change("kfac", [big])))}


# ---------------------------------------------------------------- cost

def cost() -> dict[str, str]:
    """Compression time over LSVD's, and, at rho = 50%, what a deployment sees (vlmcurv.bench): changes in percent from the
    uncompressed model, for one prompt."""
    times = lambda k: [None if (t := P.cost_of(k, m)) is None else t / P.cost_of("lsvd", m) for m in P.MODELS]  # noqa: E731
    out = span("costKml", times(P.METHOD), 2) | span("costKmlSv", times(P.METHOD + "_sv"), 2)
    full, half = ({m: T.inference(m, r) for m in P.MODELS} for r in (None, 0.5))
    out |= span("infRemoved", [h["removed"] for h in half.values()])
    for key, tag, sign in (("kv_kb", "Kv", -1), ("prefill", "Prefill", 1), ("decode", "Decode", 1)):         # the cache: a saving
        out |= span("inf" + tag, [sign * 100 * (half[m][key] / full[m][key] - 1) for m in P.MODELS], 0)
    return out


SECTIONS = (questions, curvature, predicted_loss, published_at_half, comparison, answer_format, image_questions, divergence, ratio_sweep,
            saturated_heads, ablations, sample_sizes, objective, precision, cost)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "tables" / "numbers.tex")
    args = ap.parse_args()
    nums: dict[str, str] = {}
    for section in SECTIONS:
        nums |= section()
    lines = ["% Generated by scripts/make_paper_numbers.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(nums.items())]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    missing = sorted(k for k, v in nums.items() if v == MISSING)
    print(f"{len(nums)} macros -> {args.out}" + (f"; missing: {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
