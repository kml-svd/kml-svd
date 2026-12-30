"""Which run holds which result of the paper, and the quantities computed from runs.

Shared by the scripts that build the tables, the numbers and the figures. The runs of the main text come from the RTX
6000 Ada (ada-*). The supplement's further factorizations and calibrations come from the A40 (a40-*) and, for SmolVLM's
calibrations on COCO, from the V100 (v100-*). Every comparison stays within one type of GPU.

The paper proposes one method, KML-SVD: the KL-nearest factors of the curvature of whole
responses, for the reference answers and for drawn targets (METHOD). The token-level fit
("kl") is its control: the same criterion on the curvature that K-FAC approximates.
"""

from __future__ import annotations

import csv
import functools
import json
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("KMLSVD_RUNS", ROOT / "results" / "runs"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vlmcurv.scores import load_run  # noqa: E402
from agreement import summary as agreement_summary  # noqa: E402
from paired_tests import binom_two_sided  # noqa: E402

MODELS = ["smolvlm", "llava15_7b", "llavanext_7b", "llavanext_13b", "qwen2vl_7b"]
NEW_MODEL = "qwen25vl_7b"                                            # not in LSVD's evaluation
ALL_MODELS = MODELS + [NEW_MODEL]
LABEL = {"smolvlm": "SmolVLM 2B", "llava15_7b": "LLaVA-1.5 7B", "llavanext_7b": "LLaVA-NeXT 7B",
         "llavanext_13b": "LLaVA-NeXT 13B", "qwen2vl_7b": "Qwen2-VL 7B", "qwen25vl_7b": "Qwen2.5-VL 7B"}
PUBLISHED_KEY = {"smolvlm": "smolvlm-2b", "llava15_7b": "llava15-7b", "llavanext_7b": "llavanext-7b",
                 "llavanext_13b": "llavanext-13b", "qwen2vl_7b": "qwen2vl-7b"}
BENCH = {"sqa": "ScienceQA_TEST", "seed": "SEEDBench_IMG", "pope": "POPE", "tvqa": "TextVQA_VAL"}
RATIOS = [0.9, 0.8, 0.7, 0.6, 0.5]

# Curvature diagnostics (scripts/analyze_diagnostics.py -> results/diagnostics/<run>.json), ScienceQA
# calibration. The first pass is K-FAC over all tokens in both runs.
DIAG_DIR = ROOT / "results" / "diagnostics"
NKP_DIAG = {m: f"ada-diag-nkp-{m}" for m in ALL_MODELS}
KL_DIAG = {m: f"ada-diag-kl-{m}" for m in ALL_MODELS}
PASS0_DIAG = KL_DIAG


def diag(run: str | None) -> dict | None:
    """The summary of one run's diagnostics, or None."""
    if run is None:
        return None
    p = DIAG_DIR / f"{run}.json"
    if not p.exists():
        return None
    (_, s), = json.loads(p.read_text()).items()
    return s


def diag_value(run: str | None, key: str, pass_k: int | None = None) -> float | None:
    """Mean over layers (and projections) of one diagnostic; pass_k selects a reweighted pass."""
    s = diag(run)
    if s is None:
        return None
    if pass_k is not None:
        s = s.get("passes", {}).get(f"pass{pass_k}", {})
    v = s.get(key)
    return v["mean"] if v else None


# The methods of the main comparison: every run against the uncompressed model on the same type of GPU.
METHOD = "skl_both"                                  # --factors skl --targets both
GRID_METHODS = [("lsvd", "LSVD"), ("kfac", "K-FAC"), ("kl", "Token-level fit"), (METHOD, "KML-SVD")]
SEEDS = (0, 1, 2)


GRID_BENCHES = ("sqa", "seed", "pope", "tvqa")


def grid_run(method: str, model: str, seed: int = 0, ratio: float = 0.5, bench: str | None = None) -> str:
    """The run of a method at a ratio with a calibration seed. TextVQA has runs of its own, except where a run covers every
    benchmark; so has SEED-Bench-IMG for KML-SVD and for Qwen2.5-VL."""
    tail = f"{method}-{model}" + ("" if method == "fp16" else f"-r{ratio:g}" + (f"-s{seed}" if seed else ""))
    if bench == "tvqa" and not has(f"ada-{tail}", bench):
        return f"ada-tvqa-{tail}"
    if bench == "seed" and (method == METHOD or model == NEW_MODEL):
        return f"ada-seed-{tail}"
    return f"ada-{tail}"


def fidelity_run(method: str, model: str, seed: int = 0, ratio: float = 0.5) -> str:
    """The held-out measurements of a compressed model (vlmcurv.fidelity)."""
    return f"ada-fid-{method}-{model}-r{ratio:g}" + (f"-s{seed}" if seed else "")


def loss_run(method: str, model: str) -> str:
    """The predicted and the measured loss of a truncation at 50%, seed 0 (--fidelity full)."""
    return f"ada-loss-{method}-{model}-r0.5"


def outputs(method: str, model: str, seed: int = 0, ratio: float = 0.5) -> dict | None:
    """{"sqa" | "coco": {"kl_per_token", "same_token", ...}} on the held-out sequences, or None."""
    p = RUNS / fidelity_run(method, model, seed, ratio) / "fidelity.json"
    return {k: v["summary"] for k, v in json.loads(p.read_text())["outputs"].items()} if p.exists() else None


def trace(method: str, ratio: float, model: str = "qwen2vl_7b") -> dict | None:
    """The record of vlmcurv.trace, or None: the heads behind the largest divergences ("heads"), the
    texts they were found on ("texts"), and the divergence with their original weights ("sqa", "coco")."""
    m = metrics(f"ada-trace-{method}-{model}-r{ratio:g}")
    return m["fidelity"] if m else None


def outputs_by_seed(method: str, model: str, dom: str, key: str) -> list[float] | None:
    """One quantity of the held-out outputs at 50% for the three calibration seeds, or None if a run is missing."""
    v = [outputs(method, model, s) for s in SEEDS]
    return None if None in v else [x[dom][key] for x in v]


def grid_agreement(method: str, model: str, bench: str, seed: int = 0, ratio: float = 0.5) -> dict | None:
    """Agreement with the uncompressed model (and accuracy, changed answers) of one grid run, or None."""
    fp, run = grid_run("fp16", model, bench=bench), grid_run(method, model, seed, ratio, bench=bench)
    return agreement(fp if has(fp, bench) else None, run if has(run, bench) else None, bench)


def grid_values(method: str, model: str, bench: str, key: str) -> list[float] | None:
    """One quantity (acc, agreement, r2w, w2r) for the three calibration seeds, or None if a run is missing."""
    v = [grid_agreement(method, model, bench, s) for s in SEEDS]
    return None if None in v else [x[key] for x in v]


def has(run: str, bench: str) -> bool:
    """Whether a run's answers on a benchmark are in (its later benchmarks may still be running)."""
    b = BENCH.get(bench, bench)
    return all((RUNS / run / d / f"{b}.json").exists() for d in ("per_question", "predictions"))


def monitor_run(method: str, model: str) -> str:
    """The run with the KL objective across passes, over eight of KML-SVD (METHOD) or of the token-level fit ("kl"), or two of
    the Frobenius-nearest fit ("nkp"). On LLaVA-NeXT 13B, the sums of the token-level fit are in float64: in float32, rounding
    asks for a diagonal shift of 1e-2 of the mean diagonal beyond two passes."""
    return f"ada-mon{method if method != 'kl' else 'f64' if model == 'llavanext_13b' else ''}-{model}"


def monitor(run: str) -> dict | None:
    """The record of a --monitor run (vlmcurv.bridge.calibrate), or None."""
    p = RUNS / run / "monitor.json"
    return json.loads(p.read_text()) if p.exists() else None


def bench(model: str, ratio: float | None) -> list[dict] | None:
    """The inference measurements (vlmcurv.bench) of the token-level fit at a ratio, or of the uncompressed model, repeated on
    three GPUs, each of which measured everything."""
    run = f"ada-bench-fp16-{model}" if ratio is None else f"ada-bench-kl-{model}-r{ratio:g}"
    paths = [RUNS / f"{run}-n{k}" / "bench.json" for k in (1, 2, 3)]
    return [json.loads(p.read_text()) for p in paths] if all(p.exists() for p in paths) else None


def done(run: str, bench: str | None = None) -> bool:
    if not (RUNS / run / "metrics.json").exists():
        return False
    return bench is None or (RUNS / run / "per_question" / f"{BENCH.get(bench, bench)}.json").exists()


def find(model: str, method: str, ratio: float | None, bench: str) -> str | None:
    """The run of a method at a ratio, calibration seed 0, if its answers on the benchmark are in."""
    run = grid_run(method, model, 0, ratio or 0.5, bench=bench)
    return run if has(run, bench) else None


def score(run: str | None, bench: str) -> float | None:
    """Headline score in percent (accuracy; POPE: F1, as VLMEvalKit's Overall)."""
    if run is None:
        return None
    r = load_run(RUNS / run)
    return r["scores"].get(BENCH.get(bench, bench)) if r else None


def accuracy(run: str | None, bench: str) -> float | None:
    """Accuracy in percent from the per-question hits (POPE included)."""
    if run is None:
        return None
    p = RUNS / run / "per_question" / f"{BENCH.get(bench, bench)}.json"
    if not p.exists():
        return None
    hits = json.loads(p.read_text())
    return 100.0 * sum(float(v) for v in hits.values()) / len(hits)            # TextVQA scores between 0 and 1


@functools.lru_cache(maxsize=256)
def load_answers(run: str, bench: str) -> tuple[dict, dict] | None:
    b = BENCH.get(bench, bench)
    pp, ph = RUNS / run / "predictions" / f"{b}.json", RUNS / run / "per_question" / f"{b}.json"
    if not (pp.exists() and ph.exists()):
        return None
    return json.loads(pp.read_text()), {k: float(v) if b == "TextVQA_VAL" else int(v)
                                        for k, v in json.loads(ph.read_text()).items()}


@functools.lru_cache(maxsize=None)
def agreement(fp16: str | None, run: str | None, bench: str) -> dict | None:
    """Agreement with FP16 and the changed answers (percent of questions), or None."""
    if fp16 is None or run is None:
        return None
    a, b = load_answers(fp16, bench), load_answers(run, bench)
    if a is None or b is None:
        return None
    return agreement_summary(a[0], a[1], b[0], b[1])


def mcnemar(x: dict, y: dict) -> tuple[int, int, float]:
    """Paired comparison of two 0/1 maps on their common keys: (x only, y only, exact p)."""
    keys = set(x) & set(y)
    a = sum(1 for k in keys if x[k] and not y[k])
    b = sum(1 for k in keys if y[k] and not x[k])
    return a, b, binom_two_sided(a, a + b)


def hits(run: str | None, bench: str) -> dict | None:
    if run is None:
        return None
    p = RUNS / run / "per_question" / f"{BENCH.get(bench, bench)}.json"
    return {k: int(v) for k, v in json.loads(p.read_text()).items()} if p.exists() else None


def published() -> dict:
    """(model key, method, benchmark, rho1 as 'fp16' or an int percent) -> accuracy.

    LSVD's Table 5 (data/published/lsvd_fp16.csv: FP16, SVD-LLM, QSVD, WSVD and LSVD
    without quantization) and IO-SVD's VLM table (data/published/iosvd.csv, method
    "iosvd"; its FP16 rows are kept under "fp16-iosvd").
    """
    out = {}
    with (ROOT / "data" / "published" / "lsvd_fp16.csv").open() as f:
        for row in csv.DictReader(f):
            out[(row["model"], row["method"], row["benchmark"], row["rho1"])] = float(row["accuracy"])
    with (ROOT / "data" / "published" / "iosvd.csv").open() as f:
        for row in csv.DictReader(f):
            method = "fp16-iosvd" if row["method"] == "fp16" else row["method"]
            out[(row["model"], method, row["benchmark"], row["rho1"])] = float(row["accuracy"])
    return out


def metrics(run: str | None) -> dict | None:
    if run is None or not (RUNS / run / "metrics.json").exists():
        return None
    return json.loads((RUNS / run / "metrics.json").read_text())


def cost_of(method: str, model: str) -> float | None:
    """Compression time (min) of a configuration, from scratch and alone on the GPU (the ada-time runs), or None."""
    t = metrics(f"ada-time-{method}-{model}")
    return t["compress_seconds"] / 60.0 if t else None


# The supplement's further factorizations and calibrations at rho1 = 50%, seed 0, on ScienceQA-IMG:
# (model, factors, calibration, run), on the A40, or on the V100 for "<model>@v100". Labeled: the reference
# answers of ScienceQA as targets; sampled: the model's own responses, with targets sampled from its
# predictive distribution; COCO: 256 images of COCO test2017 with generic instructions; 1,024: calibrated on
# 1,024 problems instead of 256.
SUPP_VARIANTS = [
    ("smolvlm", "LSVD (released code)", "ScienceQA, labeled", "a40-lsvd-smolvlm-r0.5"),
    ("smolvlm", "K-FAC, all tokens", "ScienceQA, labeled", "a40-kfac-smolvlm-r0.5"),
    ("smolvlm", "Frobenius-nearest", "ScienceQA, labeled", "a40-nkp-smolvlm-r0.5"),
    ("smolvlm", "Frobenius-nearest, group level", "ScienceQA, labeled", "a40-gnkp-smolvlm-r0.5"),
    ("smolvlm", "KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-kl-smolvlm-r0.5"),
    ("smolvlm", "KL-nearest, first token at mean weight", "ScienceQA, labeled", "a40-klf0-smolvlm-r0.5"),
    ("smolvlm", "K-FAC, all tokens", "ScienceQA, sampled", "a40-self_kfac-smolvlm-r0.5"),
    ("smolvlm", "Frobenius-nearest", "ScienceQA, sampled", "a40-self_nkp-smolvlm-r0.5"),
    ("smolvlm@v100", "KL-nearest (token-level fit)", "ScienceQA, labeled", "v100-kl-smolvlm-r0.5"),
    ("smolvlm@v100", "K-FAC, all tokens", "COCO, sampled", "v100-generic_kfac-smolvlm-r0.5"),
    ("smolvlm@v100", "Frobenius-nearest", "COCO, sampled", "v100-generic_nkp-smolvlm-r0.5"),
    ("llava15_7b", "LSVD (released code)", "ScienceQA, labeled", "a40-lsvd-llava15_7b-r0.5"),
    ("llava15_7b", "K-FAC, all tokens", "ScienceQA, labeled, 1,024", "a40-kfac_n1024-llava15_7b-r0.5"),
    ("llava15_7b", "Frobenius-nearest", "ScienceQA, labeled, 1,024", "a40-nkp_n1024-llava15_7b-r0.5"),
    ("llava15_7b", "Frobenius-nearest, group level", "ScienceQA, labeled", "a40-gnkp-llava15_7b-r0.5"),
    ("llava15_7b", "Frobenius-nearest, shrunk", "ScienceQA, labeled", "a40-shrink-llava15_7b-r0.5"),
    ("llava15_7b", "Frobenius-nearest, sequence level", "ScienceQA, labeled", "a40-snkp-llava15_7b-r0.5"),
    ("llava15_7b", "KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-kl-llava15_7b-r0.5"),
    ("llava15_7b", "KL-nearest, first token at mean weight", "ScienceQA, labeled", "a40-klf0-llava15_7b-r0.5"),
    ("llava15_7b", "K-FAC, all tokens", "COCO, sampled", "a40-generic_kfac-llava15_7b-r0.5"),
    ("llava15_7b", "Frobenius-nearest", "COCO, sampled", "a40-generic_nkp-llava15_7b-r0.5"),
    ("llava15_7b", "KL-nearest (token-level fit)", "COCO, sampled", "a40-generic_kl-llava15_7b-r0.5"),
    ("llavanext_7b", "LSVD (released code)", "ScienceQA, labeled", "a40-lsvd-llavanext_7b-r0.5"),
    ("llavanext_7b", "K-FAC, all tokens", "ScienceQA, labeled", "a40-kfac-llavanext_7b-r0.5"),
    ("llavanext_7b", "Frobenius-nearest", "ScienceQA, labeled", "a40-nkp-llavanext_7b-r0.5"),
    ("llavanext_7b", "Frobenius-nearest, group level", "ScienceQA, labeled", "a40-gnkp-llavanext_7b-r0.5"),
    ("llavanext_7b", "Frobenius-nearest, shrunk", "ScienceQA, labeled", "a40-shrink-llavanext_7b-r0.5"),
    ("llavanext_7b", "Frobenius-nearest, sequence level", "ScienceQA, labeled", "a40-snkp-llavanext_7b-r0.5"),
    ("llavanext_7b", "KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-kl-llavanext_7b-r0.5"),
    ("llavanext_7b", "KL-nearest, first token at mean weight", "ScienceQA, labeled", "a40-klf0-llavanext_7b-r0.5"),
    ("llavanext_13b", "LSVD (released code)", "ScienceQA, labeled", "a40-lsvd-llavanext_13b-r0.5"),
    ("llavanext_13b", "K-FAC, all tokens", "ScienceQA, labeled", "a40-kfac-llavanext_13b-r0.5"),
    ("llavanext_13b", "Frobenius-nearest", "ScienceQA, labeled", "a40-nkp-llavanext_13b-r0.5"),
    ("llavanext_13b", "KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-kl-llavanext_13b-r0.5"),
    ("llavanext_13b", "KL-nearest, first token at mean weight", "ScienceQA, labeled", "a40-klf0-llavanext_13b-r0.5"),
    ("qwen2vl_7b", "LSVD (released code)", "ScienceQA, labeled", "a40-lsvd-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "K-FAC, all tokens", "ScienceQA, labeled", "a40-kfac-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "Frobenius-nearest", "ScienceQA, labeled", "a40-nkp-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "Frobenius-nearest, group level", "ScienceQA, labeled", "a40-gnkp-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "Frobenius-nearest, shrunk", "ScienceQA, labeled", "a40-shrink-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "Frobenius-nearest, sequence level", "ScienceQA, labeled", "a40-snkp-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-kl-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "KL-nearest, first token at mean weight", "ScienceQA, labeled", "a40-klf0-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "K-FAC, all tokens", "COCO, sampled", "a40-generic_kfac-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "Frobenius-nearest", "COCO, sampled", "a40-generic_nkp-qwen2vl_7b-r0.5"),
    ("qwen2vl_7b", "KL-nearest (token-level fit)", "COCO, sampled", "a40-generic_kl-qwen2vl_7b-r0.5"),
]

# The same on SEED-Bench-IMG, by calibration, on the A40.
SUPP_SEED = [
    (m, f, c, r.format(m=m)) for m, lsvd in (("llava15_7b", "a40-seed-lsvd-llava15_7b-r0.5"), ("qwen2vl_7b", "a40-seed-lsvd-qwen2vl_7b-r0.5"))
    for f, c, r in (
        ("LSVD (released code)", "ScienceQA, labeled", lsvd),
        ("K-FAC, all tokens", "ScienceQA, labeled", "a40-seed-kfac-{m}-r0.5"),
        ("Frobenius-nearest", "ScienceQA, labeled", "a40-seed-nkp-{m}-r0.5"),
        ("KL-nearest (token-level fit)", "ScienceQA, labeled", "a40-seed-kl-{m}-r0.5"),
        ("K-FAC, all tokens", "COCO, sampled", "a40-seed-generic_kfac-{m}-r0.5"),
        ("Frobenius-nearest", "COCO, sampled", "a40-seed-generic_nkp-{m}-r0.5"),
        ("KL-nearest (token-level fit)", "COCO, sampled", "a40-seed-generic_kl-{m}-r0.5"))]
