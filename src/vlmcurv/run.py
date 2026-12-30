"""Run one configuration of LSVD's released pipeline and record it.

    python -m vlmcurv.run --model llava15_7b --ratio 0.5 --seed 0 \\
        --eval ScienceQA_TEST SEEDBench_IMG --run-dir out/runs/<NAME> \\
        [--fp16 | --method {kml-svd,token-level,k-fac,lsvd}
                | --factors {lsvd,kfac,nkp,kl,skl,...} --targets {data,model,both}
                  --trajectory {reference,self} --calib-set {sqa,generic,coco,mixed}]

The command line handed to LSVD is the one its scripts/lsvd/fp16.sh builds
(LSVD-noQ: per-head loss-aware SVD of Q/K/V, importance-score allocation,
parameter ratio rho_1), plus `--act_cache_namespace <variant>` so that each
calibration variant keeps its own statistics, shared by every ratio. With the
defaults (`--factors lsvd --targets data --trajectory reference --calib-set
sqa`) nothing is patched and LSVD runs as released; `--fp16` evaluates the
uncompressed model.

Every evaluator of LSVD's (one per model family) is wrapped: its result is
recorded, and the benchmarks after the first in `--eval` are evaluated on the
same compressed model. LSVD's outputs go under $LSVD_EXPERIMENTS_DIR (default
out/lsvd); this run's record is <run-dir>/config.json, env.json, metrics.json.
A benchmark's answers are saved as soon as it finishes, and a run started again
in the same directory skips the benchmarks it already holds.

`--monitor` records, at every calibration pass, the terms of the KL objective
and each calibration sample's total weight (monitor.json; scripts/analyze_monitor.py).
`--token-weights` records the weight of every token of the first calibration sample
in the update of the input factor, at every pass (token_weights.json).
`--bench` replaces the evaluation by timings and memory of the model, with a
key-value cache that stores the low-rank activations (vlmcurv.bench; bench.json).
`--fidelity` replaces it by measurements on held-out sequences: the divergence of
the compressed model's outputs and, with `full`, the second-order loss of its weight
errors against what the factors predicted (vlmcurv.fidelity; fidelity.json, .npz).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import lsvd

TAGS = {"ScienceQA_TEST": "sqa", "SEEDBench_IMG": "seed", "POPE": "pope", "TextVQA_VAL": "textvqa"}


# The methods of the paper: what the factors are, and the targets of the loss they are fitted to
METHODS = {"lsvd": ("lsvd", "data"), "k-fac": ("kfac", "data"), "token-level": ("kl", "data"), "kml-svd": ("skl", "both")}


def jsonable(x):
    try:
        import numpy as np
        import pandas as pd
    except ImportError:  # pragma: no cover
        np = pd = None
    if pd is not None and isinstance(x, pd.DataFrame):
        return {str(c): {str(i): jsonable(v) for i, v in x[c].items()} for c in x.columns}
    if pd is not None and isinstance(x, pd.Series):
        return {str(i): jsonable(v) for i, v in x.items()}
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if np is not None and isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return str(x)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(lsvd.MODELS), required=True)
    ap.add_argument("--ratio", type=float, default=0.5, help="parameter ratio rho_1 of the Q/K/V projections")
    ap.add_argument("--seed", type=int, default=0, help="calibration seed (LSVD's --seed)")
    ap.add_argument("--nsamples", type=int, default=256)
    ap.add_argument("--eval", nargs="+", default=["ScienceQA_TEST"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fp16", action="store_true", help="evaluate the uncompressed model")
    ap.add_argument("--method", choices=sorted(METHODS), default=None,
                    help="a method of the paper, in place of --factors and --targets")
    ap.add_argument("--factors", choices=["lsvd", "kfac", "nkp", "gnkp", "gkl", "snkp", "kl", "skl", "facts"],
                    default="lsvd")
    ap.add_argument("--mix", choices=["both", "x", "g"], default="both",
                    help="which factors come from the reweighted passes (the other from the K-FAC pass)")
    ap.add_argument("--first-token", choices=["leverage", "mean"], default="leverage",
                    help="the first token's weight in the reweighted input factor (nkp, kl): its own, or the "
                         "mean weight of its sample's other tokens")
    ap.add_argument("--nkp-steps", type=int, default=2)
    ap.add_argument("--targets", choices=["data", "model", "both"], default="data")
    ap.add_argument("--trajectory", choices=["reference", "self"], default="reference")
    ap.add_argument("--calib-set", choices=["sqa", "generic", "coco", "mixed"], default="sqa")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--shrink", choices=["none", "lw"], default="none",
                    help="Ledoit-Wolf shrinkage of the reweighted factors toward pass 0's K-FAC factors")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="activation checkpointing in the gradient passes (the 13B model on 48 GB)")
    ap.add_argument("--diagnostics", action="store_true")
    ap.add_argument("--monitor", action="store_true",
                    help="record the KL objective of each pass's factors and each sample's total weight "
                         "(one more calibration pass, which only evaluates the final factors)")
    ap.add_argument("--token-weights", action="store_true",
                    help="with --factors kl or nkp: record every token's weight in the input factor for the first "
                         "calibration sample (token_weights.json)")
    ap.add_argument("--save-variants", action="store_true",
                    help="with --factors kl or skl: also cache the factors of the earlier passes (K-FAC, fewer KL passes) "
                         "and the mixed pairs, for the runs that evaluate them")
    ap.add_argument("--precise", action="store_true",
                    help="sum the statistics of the factors in float64, the first token of each sample apart")
    ap.add_argument("--alloc", choices=["score", "sv", "uniform"], default="score",
                    help="how the ranks are shared out among heads and layers: LSVD's importance score (one more "
                         "gradient pass), the singular values of the factors' own surrogate, or equally")
    ap.add_argument("--fidelity", choices=["outputs", "full", "trace"], default=None,
                    help="instead of a benchmark: divergence of the outputs on held-out sequences; full: also the "
                         "second-order loss of the weight errors, measured and predicted; trace: which weights cause "
                         "the largest divergences (vlmcurv.trace)")
    ap.add_argument("--restore", nargs="+", default=None, metavar="LAYER.PROJECTION.HEAD",
                    help="with --fidelity trace: give these heads their original weights back, not those it finds")
    ap.add_argument("--bench", action="store_true",
                    help="time the model and measure its memory instead of evaluating it (needs the GPU to itself)")
    ap.add_argument("--skip-eval", action="store_true", help="calibrate and compress, then stop")
    ap.add_argument("--data-root", default=os.environ.get("VLMCURV_DATA", os.path.expanduser("~/data/kml-svd")))
    ap.add_argument("--experiments-dir", default=None, help="LSVD's output root (default out/lsvd)")
    ap.add_argument("--bench-check", action="store_true",
                    help="with --bench: only compare the low-rank and the full key-value cache, in float32")
    ap.add_argument("--cache-root", default=None,
                    help="keep the calibration caches here instead of under the experiments directory, which can "
                         "then be node-local: <cache-root>/<model id>/<variant>/cache")
    ap.add_argument("--compress-lock", default=None,
                    help="a file locked while the model is calibrated and compressed, so that runs sharing one GPU "
                         "do not calibrate at the same time")
    ap.add_argument("--lmudata", default=None,
                    help="benchmark root instead of <data-root>/lmudata (e.g. the blind copy of "
                         "scripts/make_blind_images.py); use with its own --experiments-dir, since LSVD's "
                         "prediction cache does not hash the images")
    a = ap.parse_args(argv)
    if a.method:
        if (a.factors, a.targets) != ("lsvd", "data"):
            ap.error("--method stands for --factors and --targets: give either the one or the others")
        a.factors, a.targets = METHODS[a.method]
    return a


def method_config(a):
    from .bridge import MethodConfig
    return MethodConfig(factors=a.factors, nkp_steps=a.nkp_steps, mix=a.mix, first_token=a.first_token,
                        targets=a.targets, trajectory=a.trajectory, calib_set=a.calib_set,
                        max_new_tokens=a.max_new_tokens, shrink=a.shrink, checkpoint=a.grad_checkpoint, alloc=a.alloc,
                        diagnostics=a.diagnostics, monitor=a.monitor, save_variants=a.save_variants,
                        token_weights=a.token_weights, precise=a.precise,
                        seed=a.seed, data_root=a.data_root, run_dir=a.run_dir)


def lsvd_argv(a, variant: str) -> list[str]:
    _, model_id, model_args = lsvd.MODELS[a.model]
    tag = TAGS.get(a.eval[0], a.eval[0].lower())
    argv = ["--model", model_id, "--w_bits", "16", "--a_bits", "16", "--k_bits", "16", "--v_bits", "16",
            "--w_clip", "--cal_dataset", "ScienceQA_Train", "--nsamples", str(a.nsamples), "--bs", str(a.nsamples),
            "--seed", str(a.seed), "--eval_dataset", a.eval[0], "--tasks", "None"]
    if not a.fp16:
        argv += ["--svd_lm", "--svd_modules", "qkv", "--svd_mode", "U", "--is_per_head_svd",
                 "--act_aware", "--act_alpha", "0.5", "--calib_method", "cholesky",
                 "--loss_aware", "--grad_info", "--taylor_order", "2",
                 "--rank_ratio", str(a.ratio), "--use_true_param_ratio"] + list(model_args)
    ratio = "fp16" if a.fp16 else f"ratio{a.ratio}"
    argv += ["--setting", f"/vc/{variant}/{tag}/{ratio}/seed{a.seed}", "--cache_in_log",
             "--act_cache_namespace", variant]
    if a.skip_eval:
        argv += ["--skip_evaluation"]
    return argv


def save_partial(state: dict) -> None:
    """After every benchmark: its scores and answers, so a later failure loses nothing."""
    path = state.get("partial_path")
    if path:
        Path(path).write_text(json.dumps({"scores": state["scores"], "eval_seconds": state["eval_seconds"],
                                          "save_paths": state["save_paths"],
                                          "compress_seconds": state.get("compress_seconds")}, indent=2))
        collect_details(state["save_paths"], Path(path).parent)


def finished_benchmarks(run_dir: Path) -> dict:
    """What an earlier attempt of this run left: the partial metrics of the benchmarks whose answers are saved."""
    path = run_dir / "metrics.partial.json"
    if not path.exists():
        return {"scores": {}, "eval_seconds": {}}
    old = json.loads(path.read_text())
    done = [ds for ds in old["scores"] if (run_dir / "per_question" / f"{ds}.json").exists()
            and (run_dir / "predictions" / f"{ds}.json").exists()]
    return {"scores": {ds: old["scores"][ds] for ds in done},
            "eval_seconds": {ds: old["eval_seconds"][ds] for ds in done},
            "compress_seconds": old.get("compress_seconds")}


def support_text_vqa() -> None:
    """TextVQA (open-ended answers) through LSVD's loaders and evaluators, which know the benchmark's class but
    not its name; every model gets the benchmark's own instruction ("a single word or phrase")."""
    data_utils, llava = lsvd.module("utils.data_utils"), lsvd.module("utils.eval_utilsdistllava")
    inner = data_utils.get_loaders

    def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model="", hf_token=None, eval_mode=False):
        if "textvqa" in name.lower():
            return data_utils.get_vlmdata(name, nsamples, seed, seqlen, model, hf_token)
        return inner(name, nsamples=nsamples, seed=seed, seqlen=seqlen, model=model, hf_token=hf_token,
                     eval_mode=eval_mode)

    data_utils.get_loaders = get_loaders
    if "textvqa" not in llava.NATIVE_PROMPT_DATASETS:
        llava.NATIVE_PROMPT_DATASETS = tuple(llava.NATIVE_PROMPT_DATASETS) + ("textvqa",)

    suite, utils = lsvd.module("utils.vlm_eval_suite"), lsvd.module("utils.utils")
    known = suite.evaluate_one_dataset                                 # refuses TextVQA as a LLaVA run's first benchmark

    def evaluate_one_dataset(model, args, tokenizer, image_processor, *, llava_next):
        if "textvqa" not in args.eval_dataset.lower():
            return known(model, args, tokenizer, image_processor, llava_next=llava_next)
        loader = data_utils.get_loaders(args.eval_dataset, seed=args.seed, model=args.model, seqlen=model.seqlen,
                                        hf_token=args.hf_token, eval_mode=True)
        score = llava.evaluator(model, loader, utils.get_dev(), args, tokenizer, image_processor)
        utils.cleanup_memory()
        return score

    suite.evaluate_one_dataset = evaluate_one_dataset


def save_vision_memory(longest: int = 8192) -> None:
    """The vision encoders of Qwen2-VL and Qwen2.5-VL describe their windows (one for the whole image in some layers) by a
    dense mask, which takes 4 GB for a photo of 65,000 patches, as some of TextVQA's. Beyond `longest` patches, let each
    window attend on its own, without a mask: the same function in little memory."""
    import torch
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as new
    from transformers.models.qwen2_vl import modeling_qwen2_vl as old
    attend = torch.nn.functional.scaled_dot_product_attention

    def lean(dense, rotate):
        def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
            n = hidden_states.shape[0]
            if n <= longest or position_embeddings is None:
                return dense(self, hidden_states, cu_seqlens, rotary_pos_emb, position_embeddings)
            q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = rotate(q, k, *position_embeddings)
            q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))                         # 1 x heads x patches x d
            cuts = cu_seqlens.tolist()
            out = [attend(q[..., a:b, :], k[..., a:b, :], v[..., a:b, :]) for a, b in zip(cuts, cuts[1:])]
            return self.proj(torch.cat(out, dim=-2)[0].transpose(0, 1).reshape(n, -1))
        forward.dense = dense
        return forward

    for cls, module in ((old.VisionSdpaAttention, old), (new.Qwen2_5_VLVisionSdpaAttention, new)):
        cls.forward = lean(getattr(cls.forward, "dense", cls.forward), module.apply_rotary_pos_emb_vision)


@contextlib.contextmanager
def lean_generation(model, longest: int = 4096, spare: int = 2 * 2**30):
    """For the benchmarks of the Qwen models, whose photos can take 16,384 tokens. For a prompt of more than `longest`
    tokens, the output layer reads the last one alone, the only one that generation uses (5 GB less); and cached memory
    beyond `spare` bytes is given back before each image, since another run may share the GPU."""
    import torch

    def last_token(module, args):
        return (args[0][:, -1:],) if args[0].shape[1] > longest else None

    def give_back(module, args):
        if torch.cuda.is_available() and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > spare:
            torch.cuda.empty_cache()

    hooks = [model.lm_head.register_forward_pre_hook(last_token), model.visual.register_forward_pre_hook(give_back)]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def direct_answer(message: list, is_multi_choice: bool) -> list:
    """A question with the usual instruction to answer directly: the letter, yes or no, or (TextVQA's own prompt says
    it already) a word or phrase."""
    text = " ".join(m["value"] for m in message if m["type"] == "text")
    if is_multi_choice or "select the correct answer" in text:
        instruction = "Answer with the option's letter from the given choices directly."
    elif "single word or phrase" in text:
        return list(message)
    else:
        instruction = "Please answer yes or no."
    return list(message) + [{"type": "text", "value": instruction}]


def answer_directly() -> None:
    """For Qwen2.5-VL, which LSVD does not evaluate: LSVD's instruction to the Qwen models, to put the final answer in
    the last line, makes this newer model reason for hundreds of tokens first."""
    for name in ("eval_utilsdistqwen2", "eval_sqa_qwen2"):
        lsvd.module(f"utils.{name}")._append_eval_instruction = direct_answer


def wrap_evaluators(family: str, extra: list[str], state: dict, bench_dir: Path | None = None,
                    skip: bool = False, bench_check: bool = False, fidelity=None) -> None:
    names = ["eval_utilsdistllava", "eval_utilsdistsmovlm", "eval_utilsdistqwen2", "eval_sqa_qwen2"]
    mods = {n: lsvd.module(f"utils.{n}") for n in names}
    original = {n: m.evaluator for n, m in mods.items()}
    data_utils = lsvd.module("utils.data_utils")

    def choose(ds):
        if family in ("llava15", "llavanext"):
            return original["eval_utilsdistllava"]
        if family == "smolvlm":
            return original["eval_utilsdistsmovlm"]
        return original["eval_sqa_qwen2"] if "scienceqa" in ds.lower() else original["eval_utilsdistqwen2"]

    lean = lean_generation if family == "qwen2vl" else contextlib.nullcontext

    def make(name):
        def wrapped(model, testenc, dev, args, *rest):
            if skip:                             # LSVD's --skip_evaluation does not reach every entry point
                return None
            if fidelity is not None:             # measurements on held-out sequences instead of answers
                state["fidelity"] = fidelity(model, args, rest)
                return None
            if bench_dir is not None:            # timings and memory instead of answers
                from .bench import run_bench
                state["bench"] = run_bench(model, family, testenc, args, rest, bench_dir, check=bench_check)
                return None
            t0 = time.time()
            with lean(model):
                res = original[name](model, testenc, dev, args, *rest)
            state["scores"][args.eval_dataset] = jsonable(res)
            state["eval_seconds"][args.eval_dataset] = time.time() - t0
            state["save_paths"][args.eval_dataset] = args.save_path
            save_partial(state)
            if not state.get("extras_started"):
                state["extras_started"] = True
                first, base = args.eval_dataset, args.save_path
                first_tag = f"/{TAGS.get(first, first.lower())}/"
                for ds in extra:
                    args.eval_dataset = ds
                    args.save_path = base.replace(first_tag, f"/{TAGS.get(ds, ds.lower())}/", 1)
                    os.makedirs(args.save_path, exist_ok=True)
                    loader = data_utils.get_loaders(ds, seed=args.seed, model=args.model, seqlen=model.seqlen,
                                                    hf_token=args.hf_token, eval_mode=True)
                    t1 = time.time()
                    with lean(model):
                        r = choose(ds)(model, loader, dev, args, *rest)
                    state["scores"][ds] = jsonable(r)
                    state["eval_seconds"][ds] = time.time() - t1
                    state["save_paths"][ds] = args.save_path
                    save_partial(state)
                args.eval_dataset, args.save_path = first, base
            return res
        return wrapped

    for n, m in mods.items():
        m.evaluator = make(n)


def collect_details(save_paths: dict, run_dir: Path) -> dict:
    """Per-question correctness and the per-head ranks, copied out of LSVD's output tree.

    per_question/<benchmark>.json maps each question index to its hit (0/1), from
    VLMEvalKit's *_result.pkl files (multiple choice) or *_auxmatch.xlsx (yes/no,
    whose extracted Yes/No/Unknown is the answer); predictions/<benchmark>.json
    maps it to the model's answer, the option the evaluator reads or else the
    answer as written (save_predictions), from the *_result.xlsx beside the
    pickle, so that two runs can be compared answer by answer; ranks.json maps
    layer -> projection -> rank per head, parsed from LSVD's log ("Layer i
    starting <proj> SVD", then "Layer uses rank: r on head h").
    """
    import glob
    import pickle
    import re

    found = {"per_question": [], "predictions": [], "ranks": False}
    out = run_dir / "per_question"
    for ds, path in save_paths.items():
        hits = None
        for pkl in sorted(glob.glob(os.path.join(path, "*_result.pkl"))):
            try:
                data = pickle.load(open(pkl, "rb"))
            except Exception:
                continue
            if isinstance(data, dict) and data and all(isinstance(v, dict) and "hit" in v for v in data.values()):
                hits = {str(k): int(v["hit"]) for k, v in data.items()}
                break
        if hits is None:
            # Yes/no benchmarks (POPE): VLMEvalKit's *_auxmatch.xlsx scores each question.
            for aux in sorted(glob.glob(os.path.join(path, "*_auxmatch.xlsx"))):
                try:
                    import pandas as pd
                    df = pd.read_excel(aux, usecols=["index", "score"])
                except Exception:
                    continue
                hits = {str(i): int(bool(v)) for i, v in zip(df["index"], df["score"])}
                break
        if hits is None:
            # Open-ended answers (TextVQA): VLMEvalKit's *_results.xlsx has each question's score and normalized answer.
            for res in sorted(glob.glob(os.path.join(path, "*_results.xlsx"))):
                if save_vqa(res, run_dir, ds):
                    found["per_question"].append(ds)
                    found["predictions"].append(ds)
                    break
            continue
        out.mkdir(exist_ok=True)
        (out / f"{ds}.json").write_text(json.dumps(hits))
        found["per_question"].append(ds)
        if save_benchmark_predictions(path, hits, run_dir / "predictions" / f"{ds}.json"):
            found["predictions"].append(ds)
    ranks: dict = {}
    for path in save_paths.values():
        for log in sorted(glob.glob(os.path.join(path, "*.log"))):
            layer = proj = None
            for line in open(log, errors="replace"):
                m = re.search(r"Layer (\d+) starting (\w+) SVD", line)
                if m:
                    layer, proj = int(m.group(1)), m.group(2)
                    continue
                m = re.search(r"Layer uses rank: (\d+) on head (\d+)", line)
                if m and layer is not None:
                    ranks.setdefault(str(layer), {}).setdefault(proj, {})[m.group(2)] = int(m.group(1))
        if ranks:
            break
    if ranks:
        (run_dir / "ranks.json").write_text(json.dumps(ranks))
        found["ranks"] = True
    return found


def normalize_answer(text) -> str:
    """An answer as written, for comparing two runs: stripped, upper case, no trailing periods."""
    return str(text).strip().upper().rstrip(".").strip()[:200]


def chosen_option(row) -> str | None:
    """The option the evaluator reads in a multiple-choice answer (VLMEvalKit's exact matching), or None.

    The same call as VLMEvalKit's extract_answer_from_item without a judge model:
    can_infer(prediction, choices), which accepts "A", "A. white", or the text of
    exactly one option.
    """
    from vlmeval.dataset.utils.multiple_choice import build_choices
    from vlmeval.utils.matching_util import can_infer
    return can_infer(str(row["prediction"]), build_choices(row)) or None


def save_predictions(xlsx: str, hits: dict, dest: Path) -> bool:
    """Write question index -> answer from a VLMEvalKit result spreadsheet to dest.

    The answer is the option the evaluator reads (chosen_option), so that "A" and
    "A. white" agree; when it reads none, the answer as written (normalize_answer),
    so that two identical unreadable answers still agree. Written only when the
    spreadsheet scores exactly the given hits (question index -> 0/1): runs of one
    configuration, ratio and seed share an output directory, so the spreadsheet
    there may come from another run (e.g. another calibration size).
    """
    try:
        import pandas as pd
        df = pd.read_excel(xlsx)
        if not {"index", "prediction", "hit"} <= set(df.columns):
            return False
    except Exception:
        return False
    if {str(i): int(h) for i, h in zip(df["index"], df["hit"])} != hits:
        return False
    answers = {}
    for _, row in df.iterrows():
        opt = chosen_option(row)
        answers[str(row["index"])] = opt if opt else normalize_answer(row["prediction"])
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(answers))
    return True


def save_yorn_predictions(aux: str, hits: dict, dest: Path) -> bool:
    """Question index -> the Yes/No/Unknown that VLMEvalKit extracted, if the file scores `hits` exactly.

    The answers as written go beside it, to <benchmark>_raw.json: an answer that is neither yes nor no
    (LLaVA-1.5 can write 1 or 0) is Unknown to VLMEvalKit.
    """
    try:
        import pandas as pd
        df = pd.read_excel(aux, usecols=["index", "prediction", "extracted", "score"])
    except Exception:
        return False
    if {str(i): int(bool(v)) for i, v in zip(df["index"], df["score"])} != hits:
        return False
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps({str(i): normalize_answer(a) for i, a in zip(df["index"], df["extracted"])}))
    dest.with_name(f"{dest.stem}_raw.json").write_text(
        json.dumps({str(i): normalize_answer(a) for i, a in zip(df["index"], df["prediction"])}))
    return True


def save_vqa(xlsx: str, run_dir: Path, ds: str) -> bool:
    """An open-ended benchmark's per-question scores (0 to 1) and answers, normalized as its scorer does."""
    try:
        import pandas as pd
        df = pd.read_excel(xlsx, usecols=["index", "eval_pred", "eval_score"], keep_default_na=False)
    except Exception:
        return False
    for sub in ("per_question", "predictions"):
        (run_dir / sub).mkdir(exist_ok=True)
    (run_dir / "per_question" / f"{ds}.json").write_text(
        json.dumps({str(i): round(float(v), 4) for i, v in zip(df["index"], df["eval_score"])}))
    (run_dir / "predictions" / f"{ds}.json").write_text(
        json.dumps({str(i): normalize_answer(v) for i, v in zip(df["index"], df["eval_pred"])}))
    return True


def save_benchmark_predictions(path: str, hits: dict, dest: Path) -> bool:
    """The answers of one benchmark's output directory (multiple choice, else yes/no) that score `hits`."""
    import glob
    for xlsx in sorted(glob.glob(os.path.join(path, "*_result.xlsx"))):
        if save_predictions(xlsx, hits, dest):
            return True
    for aux in sorted(glob.glob(os.path.join(path, "*_auxmatch.xlsx"))):
        if save_yorn_predictions(aux, hits, dest):
            return True
    return False


def environment() -> dict:
    import torch
    import transformers
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
           "threads": torch.get_num_threads(), "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        try:
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        except Exception:  # pragma: no cover
            env["driver"] = None
    return env


@contextlib.contextmanager
def locked(path: str | None):
    """Hold an exclusive lock on a file (nothing when path is None)."""
    if path is None:
        yield
        return
    import fcntl
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def main(argv=None) -> int:
    a = parse(argv)
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    a.run_dir = str(run_dir.resolve())
    if a.bench:                                # as LSVD's timing script: a growing cache does not fragment the memory
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    exp = os.path.abspath(a.experiments_dir) if a.experiments_dir else str(lsvd.ROOT / "out" / "lsvd")
    os.environ.setdefault("LSVD_EXPERIMENTS_DIR", exp)
    os.environ.setdefault("LSVD_DATA_ROOT", a.data_root)
    lmu = os.path.join(a.data_root, "lmudata")
    if a.lmudata:
        if a.experiments_dir is None:
            raise SystemExit("--lmudata needs its own --experiments-dir (LSVD's prediction cache ignores images)")
        lmu = os.path.abspath(os.path.expanduser(a.lmudata))
        os.environ["LMUData"] = lmu
        os.environ["WSVD_LMUDATA_ROOT"] = lmu
    os.environ.setdefault("LMUData", lmu)
    os.environ.setdefault("WSVD_LMUDATA_ROOT", lmu)

    requested = list(a.eval)
    measure = a.bench or a.fidelity is not None             # no benchmark: nothing to resume
    earlier = {"scores": {}, "eval_seconds": {}} if measure else finished_benchmarks(run_dir)
    if earlier["scores"] and not a.skip_eval:
        a.eval = [ds for ds in a.eval if ds not in earlier["scores"]]
        if not a.eval:                         # every benchmark was done; only the closing record is missing
            (run_dir / "metrics.json").write_text(json.dumps({**earlier, "resumed": True}, indent=2))
            return 0

    lsvd.setup_paths()
    utils = lsvd.module("utils.utils")
    if "TextVQA_VAL" not in utils.supported_datasets:
        utils.supported_datasets.append("TextVQA_VAL")
    cfg = method_config(a)
    variant = "fp16" if a.fp16 else cfg.namespace()
    argv_lsvd = lsvd_argv(a, variant)
    entry = lsvd.MODELS[a.model][0]
    family = lsvd.FAMILY[a.model]
    if a.cache_root and not a.fp16:
        keep = Path(os.path.abspath(a.cache_root)) / lsvd.MODELS[a.model][1] / variant / "cache"
        link = Path(os.environ["LSVD_EXPERIMENTS_DIR"]) / lsvd.MODELS[a.model][1] / variant / "cache"
        keep.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(keep)

    record = {"runner": {**vars(a), "eval": requested}, "variant": variant, "lsvd_argv": argv_lsvd, "entry": entry}
    (run_dir / "config.json").write_text(json.dumps(record, indent=2))
    (run_dir / "env.json").write_text(json.dumps(environment(), indent=2))

    sys.argv = [str(lsvd.FAKE_QUANT / f"{entry}.py")] + argv_lsvd
    runtime = lsvd.module("utils.main_runtime_utils")
    args = runtime.load_env()
    main_mod = lsvd.module(entry)
    support_text_vqa()
    if family == "qwen2vl":
        save_vision_memory()
    if a.model == "qwen25vl_7b":
        answer_directly()

    state = {"scores": dict(earlier["scores"]), "eval_seconds": dict(earlier["eval_seconds"]), "save_paths": {},
             "partial_path": None if measure else str(run_dir / "metrics.partial.json")}
    if not a.fp16:
        from .bridge import install
        state["method"] = install(cfg)
        record["method"] = state["method"]["config"]
        (run_dir / "config.json").write_text(json.dumps(record, indent=2))
    data_utils = lsvd.module("utils.data_utils")

    def measure_fidelity(model, args, rest):
        from .fidelity import run_fidelity
        calibration = (state.get("method") or {}).get("messages")            # LSVD as released keeps none
        if calibration is None:
            calibration = data_utils.get_loaders(args.cal_dataset, nsamples=args.nsamples, seed=args.seed,
                                                 model=args.model, seqlen=model.seqlen, eval_mode=False)[0]
        answers = os.path.join(a.cache_root or os.environ["LSVD_EXPERIMENTS_DIR"], lsvd.MODELS[a.model][1], "fidelity")
        if a.fidelity == "trace":
            from .trace import run_trace
            return run_trace(model, family, args, rest, state["dense"], data_utils.get_loaders, a.data_root, answers, a.restore)
        return run_fidelity(model, family, args, rest, run_dir, state["dense"], state["method"]["config"], calibration,
                            data_utils.get_loaders, a.data_root, answers, full=a.fidelity == "full")

    if a.fidelity == "full":
        from .fidelity import remember_components
        remember_components()
    wrap_evaluators(family, a.eval[1:], state, run_dir if a.bench else None, skip=a.skip_eval,
                    bench_check=a.bench_check, fidelity=measure_fidelity if a.fidelity else None)

    import torch
    original_run = getattr(main_mod, "_run_lm_svd", None)
    if original_run is not None:
        def timed_run(*xs, **kw):
            with locked(a.compress_lock):
                if a.fidelity:                                       # the uncompressed projections, to compare with
                    from .fidelity import projections
                    state["dense"] = projections(lsvd.module("utils.model_utils").get_layers(xs[0]))
                t0 = time.time()
                out = original_run(*xs, **kw)
                state["compress_seconds"] = time.time() - t0
                state["compress_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
                if a.compress_lock and torch.cuda.is_available():     # hand the calibration's memory to the next run
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
            return out
        main_mod._run_lm_svd = timed_run

    t0 = time.time()
    main_mod.main(args)
    metrics = {"scores": state["scores"], "eval_seconds": state["eval_seconds"],
               "compress_seconds": state.get("compress_seconds", earlier.get("compress_seconds")),
               "total_seconds": time.time() - t0,
               "save_path": args.save_path, "extra_save_paths": state["save_paths"],
               "act_cache_dir": args.act_cache_dir,
               "peak_gpu_memory_gb": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None}
    metrics["compress_peak_gpu_memory_gb"] = state.get("compress_peak_gb")
    if a.bench:
        metrics["bench"] = state.get("bench")
    if a.fidelity:
        metrics["fidelity"] = state.get("fidelity")
    metrics["details"] = collect_details(state["save_paths"], run_dir)
    method = state.get("method") or {}
    for key in ("factors", "targets", "family"):
        if key in method:
            metrics[key] = jsonable(method[key])
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"run": a.run_dir, "scores": {k: str(v)[:200] for k, v in state["scores"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
