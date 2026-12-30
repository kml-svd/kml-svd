"""The method inside LSVD's released pipeline.

LSVD computes two Kronecker factors per projection before its loss-aware SVD:
`scaling_diag_matrixS` on the Q/K/V input side (lower Cholesky factor of the
summed x^T x, shared by Q, K and V) and `output_grad_scaling_matrix` per head
(upper Cholesky factor of the summed g^T g), then an importance score from
per-sample gradients, then the SVD and the rank allocation. This module replaces
only the first step: `install()` swaps LSVD's two calibration functions for
`calibrate()`, which sets the same attributes on the same modules, and wraps
`svd_lm_setup` so that, while it runs, the calibration messages and the loss
targets are the method's (self-generated responses, model-sampled targets).
LSVD's SVD, importance score, allocation and evaluators run unchanged.

The training inputs are built here, per model family, with LSVD's prompt formats
but with labels aligned the Hugging Face way (labels[t] = input_ids[t], the
loss shifts), the prompt masked and the response kept.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint

from . import kron, lsvd
from .targets import SampledTargets

log = logging.getLogger("vlmcurv")

LLAVA15_SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
                  "The assistant gives helpful, detailed, and polite answers to the human's questions. ")
SMOL_REPLACE = {"\nOptions:": "\nChoices:",
                "Please select the correct answer from the options above.": "Answer with the letter."}
LETTER_SUFFIX = "\nAnswer with the option's letter from the given choices directly."
GENERIC_INSTRUCTIONS = [
    "Describe this image in detail.",
    "What objects can you see in this image? List them.",
    "What is happening in this scene?",
    "Describe the setting and the background of this image.",
    "Is there any text visible in this image? If so, what does it say?",
    "How many people are in this image, and what are they doing?",
    "Describe the colors and the layout of the main objects.",
    "Write a short caption for this image.",
]


@dataclass
class MethodConfig:
    """What the calibration estimates. `factors="lsvd"` leaves LSVD's own calibration in place."""

    factors: str = "lsvd"          # lsvd | kfac (same tokens) | nkp (token weights) | gnkp (one weight per token type)
                                   # | gkl (KL-nearest with one weight per token type: image, prompt, response)
                                   # | snkp (nearest Kronecker product of the per-sample Fisher: token kernels)
                                   # | kl / skl (KL-nearest Kronecker product, token / sequence level: leverage weights)
                                   # | facts (one step towards the Frobenius-nearest product from identity factors:
                                   #   tokens weighted by their squared norms; Thoma et al., BMVC 2026)
    nkp_steps: int = 2             # alternating passes after the K-FAC pass (nkp)
    mix: str = "both"              # factors from the reweighted passes: both | x (input only) | g (gradient only)
    first_token: str = "leverage"  # the first token's weight in the reweighted input factor: leverage (its own)
                                   # | mean (the mean weight of its sample's other tokens, as K-FAC weighs it)
    targets: str = "data"          # data (the labels) | model (self-distilled, sampled targets) | both (the two losses)
    trajectory: str = "reference"  # reference (the data's answers) | self (the model's greedy responses)
    calib_set: str = "sqa"         # sqa (ScienceQA train, LSVD's sampler) | generic (COCO test2017 + instructions)
                                   # | coco (generic without the held-out images of vlmcurv.fidelity)
                                   # | mixed (half sqa with the reference answers, half coco with the model's own)
    max_new_tokens: int = 128
    shrink: str = "none"           # none | lw: Ledoit-Wolf shrinkage of the final factors toward pass 0's K-FAC
    checkpoint: bool = False       # activation checkpointing in the backward passes (same factors, less memory)
    diagnostics: bool = False
    monitor: bool = False          # record the KL objective's terms and each sample's weight (monitor.json)
    token_weights: bool = False    # record the weight of every token of the first sample in X (token_weights.json)
    save_variants: bool = False    # kl, skl: also cache the earlier passes' factors and the mixed pairs
    precise: bool = False          # sums in float64 (kron.LayerFactors); by default they are in float32, and a factor
                                   # that rounding leaves indefinite gets a small multiple of the identity
    alloc: str = "score"           # ranks from LSVD's importance score | sv (the surrogate's own singular values,
                                   # no gradient pass) | uniform (the same rank for every head of a projection)
    seed: int = 0
    data_root: str = ""
    run_dir: str = ""

    def __post_init__(self):
        if self.shrink != "none" and self.factors not in ("nkp", "snkp", "kl", "skl"):
            raise ValueError("shrinkage applies to the reweighted factors (nkp, snkp), toward pass 0's K-FAC")
        if self.first_token != "leverage" and self.factors not in ("nkp", "kl"):
            raise ValueError("the first token's weight applies to the token-level reweighted passes (nkp, kl)")
        if self.save_variants and (self.factors not in ("kl", "skl") or self.mix != "both"
                                   or self.first_token != "leverage" or self.shrink != "none"):
            raise ValueError("only a plain kl or skl run passes through the factors of the other variants")
        if self.token_weights and self.factors not in ("nkp", "kl"):
            raise ValueError("only the token-level reweighted passes (nkp, kl) give each token a weight of its own")
        if self.precise and (self.factors not in ("kfac", "facts", "nkp", "kl") or self.shrink != "none"
                             or self.diagnostics):
            raise ValueError("sums in float64 are for the token-level factors, without the variance diagnostics")
        if self.alloc != "score" and self.factors == "lsvd":
            raise ValueError("the other rank allocations are for the factors computed here")

    @property
    def aligned(self) -> bool:
        """Whether every pass, LSVD's importance pass included, sees the training inputs built here, with aligned labels."""
        return self.factors != "lsvd"

    def released(self) -> bool:
        """LSVD exactly as released: its calibration, its training inputs, nothing patched."""
        return (self.factors == "lsvd" and self.targets == "data" and self.trajectory == "reference"
                and self.calib_set == "sqa")

    def namespace(self) -> str:
        """LSVD cache namespace: one per calibration variant, shared by the five ratios."""
        if self.released():
            return "lsvd"
        parts = [self.factors + (str(self.nkp_steps) if self.factors in ("nkp", "snkp", "kl", "skl") else ""),
                 "t" + self.targets, "r" + self.trajectory, self.calib_set, "aligned" if self.aligned else "released"]
        if self.mix != "both":
            parts.append("mix" + self.mix)
        if self.first_token != "leverage":
            parts.append("f0" + self.first_token)
        if self.shrink != "none":
            parts.append("sh" + self.shrink)
        if self.precise:
            parts.append("f64")
        if self.alloc != "score":
            parts.append("a" + self.alloc)
        return "vc-" + "-".join(parts)


# --------------------------------------------------------------------------- inputs

def family_of(model, tokenizer, args) -> str:
    gi = lsvd.module("utils.grad_info_utils")
    if gi._is_qwen_model(args, model, tokenizer):
        return "qwen2vl"
    if tokenizer is None:
        return "smolvlm"
    if tokenizer == "hf_v16":
        return "llavanext"
    return "llava15"


def _common_prefix(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(a.numel(), b.numel())
    eq = (a[:n] == b[:n]).long()
    return int(eq.cumprod(0).sum())


def _parts(message):
    images = [m["value"] for m in message if m["type"] == "image"]
    answer = "".join(m["value"] for m in message if m["type"] == "textanw")
    return images, answer


def _llava15_prompt(message) -> str:
    text = ""
    for m in message:
        if m["type"] == "text":
            text += m["value"]
        elif m["type"] == "image":
            text += " <image> "
    return LLAVA15_SYSTEM + "USER: " + text + " ASSISTANT: "


def _llavanext_prompt(message, processor) -> tuple[str, list]:
    content = []
    for m in message:
        if m["type"] == "text":
            content.append({"type": "text", "text": m["value"].replace(LETTER_SUFFIX, "")})
        elif m["type"] == "image":
            content.append({"type": "image"})
    return content, processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)


def _smol_prompt(message) -> str:
    prompt = "<|im_start|>User:"
    for m in message:
        if m["type"] == "image":
            prompt += "<image>"
        elif m["type"] == "text":
            instruction = m["value"].strip()
            for k, v in SMOL_REPLACE.items():
                instruction = instruction.replace(k, v)
            prompt += instruction
    return prompt + "<end_of_utterance>\nAssistant: Answer:"


def _dtype(model) -> torch.dtype:
    """The model's floating dtype (LSVD loads Qwen2-VL in bfloat16, the others in float16)."""
    return next(p.dtype for p in model.parameters() if p.is_floating_point())


def _load_images(paths):
    from PIL import Image
    return [Image.open(p).convert("RGB") for p in paths]


def prompt_inputs(family, message, model, tokenizer, processor, device) -> dict:
    """Model inputs of the prompt alone (for generating a response)."""
    paths, _ = _parts(message)
    if family == "llava15":
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.mm_utils import process_images, tokenizer_image_token
        ids = tokenizer_image_token(_llava15_prompt(message), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        imgs = _load_images(paths)
        return {"input_ids": ids[None].to(device),
                "images": process_images(imgs, processor, model.config).to(device, _dtype(model)),
                "image_sizes": [im.size for im in imgs]}
    if family == "llavanext":
        _, text = _llavanext_prompt(message, processor)
        inp = processor(text=text, images=_load_images(paths), return_tensors="pt")
    elif family == "smolvlm":
        inp = processor(text=_smol_prompt(message), images=_load_images(paths), return_tensors="pt")
    elif family == "qwen2vl":
        q = lsvd.module("utils.qwen_vlm_utils")
        content, _, _ = q._build_qwen23_content(message, "qwen2vl")
        msgs = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = q._process_qwen_vision_info(msgs, image_processor=processor, family="qwen2vl")
        inp = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
    else:
        raise ValueError(family)
    out = {k: v.to(device) for k, v in inp.items()}
    if "pixel_values" in out and out["pixel_values"].is_floating_point():
        out["pixel_values"] = out["pixel_values"].to(_dtype(model))
    return out


def train_inputs(family, message, model, tokenizer, processor, device):
    """(model kwargs, labels, info) for prompt + response, labels on the response only.

    info: input_ids (1, T_in), prompt_len (tokens of the prompt in input_ids), and how
    to find the image positions of the language model's sequence.
    """
    paths, answer = _parts(message)
    if family == "llava15":
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.mm_utils import process_images, tokenizer_image_token
        prompt = _llava15_prompt(message)
        ids_p = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        ids_f = tokenizer_image_token(prompt + answer.lstrip(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        q = _common_prefix(ids_p, ids_f)
        labels = ids_f.clone()
        labels[:q] = -100
        labels[labels == IMAGE_TOKEN_INDEX] = -100
        imgs = _load_images(paths)
        kwargs = {"input_ids": ids_f[None].to(device),
                  "images": process_images(imgs, processor, model.config).to(device, _dtype(model)),
                  "image_sizes": [im.size for im in imgs],
                  "attention_mask": torch.ones(1, ids_f.numel(), dtype=torch.long, device=device)}
        info = {"input_ids": ids_f[None], "prompt_len": q, "image_index": IMAGE_TOKEN_INDEX}
        return kwargs, labels[None].to(device), info
    if family == "qwen2vl":
        qv = lsvd.module("utils.qwen_vlm_utils")
        full, labels, meta = qv.build_qwen2_train_inputs(message, processor, device)
        kwargs = dict(full)
        if "pixel_values" in kwargs:
            kwargs["pixel_values"] = kwargs["pixel_values"].to(_dtype(model))
        info = {"input_ids": full["input_ids"].cpu(), "prompt_len": int(meta["prompt_token_length"]),
                "image_token_id": int(model.config.image_token_id)}
        return kwargs, labels, info
    if family == "llavanext":
        content, prompt = _llavanext_prompt(message, processor)
        full = processor.apply_chat_template(
            [{"role": "user", "content": content},
             {"role": "assistant", "content": [{"type": "text", "text": answer.strip()}]}],
            add_generation_prompt=False)
        token_id = int(model.config.image_token_index)
    elif family == "smolvlm":
        prompt = _smol_prompt(message)
        full = prompt + (answer if answer.startswith(" ") else " " + answer)
        token_id = int(model.config.image_token_id)
    else:
        raise ValueError(family)
    imgs = _load_images(paths)
    inp_f = processor(text=full, images=imgs, return_tensors="pt")
    inp_p = processor(text=prompt, images=imgs, return_tensors="pt")
    q = _common_prefix(inp_p["input_ids"][0], inp_f["input_ids"][0])
    labels = inp_f["input_ids"].clone()
    labels[:, :q] = -100
    labels[inp_f["input_ids"] == token_id] = -100
    pad = getattr(getattr(processor, "tokenizer", processor), "pad_token_id", None)
    if pad is not None:
        labels[inp_f["input_ids"] == pad] = -100
    kwargs = {k: v.to(device) for k, v in inp_f.items()}
    if "pixel_values" in kwargs and kwargs["pixel_values"].is_floating_point():
        kwargs["pixel_values"] = kwargs["pixel_values"].to(_dtype(model))
    info = {"input_ids": inp_f["input_ids"], "prompt_len": q, "image_token_id": token_id}
    return kwargs, labels.to(device), info


def token_types(info, seq_len: int) -> torch.Tensor:
    """Per position of the language model's sequence: 0 image, 1 prompt text, 2 response."""
    ids = info["input_ids"][0]
    q = info["prompt_len"]
    if "image_index" in info:              # LLaVA-1.5: one placeholder, expanded inside the model
        pos = (ids == info["image_index"]).nonzero().flatten().tolist()
        n_img = seq_len - (ids.numel() - len(pos))
        per = n_img // max(len(pos), 1)
        types = []
        for t, tok in enumerate(ids.tolist()):
            if tok == info["image_index"]:
                types += [0] * per
            else:
                types.append(2 if t >= q else 1)
        return torch.tensor(types[:seq_len])
    types = torch.ones_like(ids)
    types[q:] = 2
    types[ids == info["image_token_id"]] = 0
    return types[:seq_len]


# --------------------------------------------------------------------------- calibration messages

def generic_messages(data_root: str, n: int, seed: int, exclude=frozenset()) -> list:
    """n COCO images, none of them in `exclude`, each with one of the generic instructions."""
    img_dir = os.path.join(data_root, "coco_test2017", "images")
    names = [f for f in sorted(os.listdir(img_dir)) if f not in exclude]
    rng = random.Random(seed)
    picks = rng.sample(names, n)
    return [[{"type": "image", "value": os.path.join(img_dir, f)},
             {"type": "text", "value": rng.choice(GENERIC_INSTRUCTIONS)},
             {"type": "textanw", "value": ""}] for f in picks]


def calibration_messages(cfg: MethodConfig, args, seqlen: int, loaders, respond) -> list:
    """The calibration sequences: ScienceQA problems with their reference answers, COCO images with generic instructions,
    or half of each. respond(messages, name of the set) puts the model's own answers in the place of the data's, which
    COCO does not have."""
    def problems(n: int) -> list:
        return loaders(args.cal_dataset, nsamples=n, seed=args.seed, model=args.model, seqlen=seqlen, eval_mode=False)[0]

    def photos(n: int) -> list:
        from .fidelity import heldout_images
        return generic_messages(cfg.data_root, n, args.seed, heldout_images(cfg.data_root))

    n = args.nsamples
    if cfg.calib_set == "mixed":
        return problems(n // 2) + respond(photos(n - n // 2), "coco")
    messages = (generic_messages(cfg.data_root, n, args.seed) if cfg.calib_set == "generic" else
                photos(n) if cfg.calib_set == "coco" else problems(n))
    return respond(messages, cfg.calib_set) if cfg.trajectory == "self" else messages


@torch.no_grad()
def self_generate(family, messages, model, tokenizer, processor, device, max_new_tokens, cache_path) -> list:
    """The model's greedy response to each calibration prompt replaces the data's answer."""
    if os.path.exists(cache_path):
        responses = json.load(open(cache_path))["responses"]
    else:
        responses, t0 = [], time.time()
        model.eval()
        for msg in messages:
            inp = prompt_inputs(family, msg, model, tokenizer, processor, device)
            if family == "llava15":       # llava's generate takes the ids positionally and returns the continuation
                ids = inp.pop("input_ids")
                out = model.generate(ids, **inp, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
            else:                         # Hugging Face generate returns prompt + continuation
                out = model.generate(**inp, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
                out = out[:, inp["input_ids"].shape[1]:]
            dec = tokenizer if family == "llava15" else processor
            responses.append(dec.batch_decode(out, skip_special_tokens=True)[0])
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(f"{cache_path}.{os.getpid()}", "w") as f:             # whole or not at all: other runs may read it
            json.dump({"responses": responses, "seconds": time.time() - t0, "max_new_tokens": max_new_tokens}, f, indent=1)
        os.replace(f.name, cache_path)
    out = []
    for msg, r in zip(messages, responses):
        out.append([m for m in msg if m["type"] != "textanw"] + [{"type": "textanw", "value": r}])
    return out


# --------------------------------------------------------------------------- factors

class _Collector:
    """Hooks on every layer's q/k/v projections for one calibration pass."""

    def __init__(self, layers, n_heads, n_kv, head_dim, X_ref, G_ref, diagnostics, groups=False, seq=False, track=False,
                 whiten=False, first_token="leverage", monitor=False, token_weights=False, precise=False):
        self.layers, self.X_ref, self.G_ref = layers, X_ref, G_ref
        self.first_token = first_token
        self.groups, self.seq = groups, seq
        self.whiten = whiten          # references are whitening matrices (KL-nearest factors: leverage weights)
        self.heads = {"q_proj": n_heads, "k_proj": n_kv, "v_proj": n_kv}
        self.d = head_dim
        self.acc = [kron.LayerFactors(track=track, precise=precise) for _ in layers]
        self.x, self.v, self.w, self.seen, self.gx = {}, {}, {}, {}, {}
        self.types = None
        self.diag = [dict() for _ in layers] if diagnostics else None
        # Per layer: "S.<proj>" (per head, sum over tokens of the two leverages' product: the data term of
        # the KL objective of the reference factors), "tokens", "w": each sample's total input weight, and
        # "w2": the sum of the squared token weights. At the sequence level, _run_pass() adds S and "sequences"; the
        # tokens then have no weights of their own, and "w" stays empty.
        self.mon = [{"tokens": 0, "w": [], "w2": 0.0} for _ in layers] if monitor else None
        # Per layer, the weight of every token of the sample in the input factor, over their mean; None: not recorded
        self.token_w = {} if token_weights else None
        self.handles = []

    def _norm_refs(self, i):
        X = self.X_ref[i] if self.X_ref is not None else None
        G = self.G_ref[i] if self.G_ref is not None else None
        if X is not None:
            X = kron.unit_trace(X)
        if G is not None:                       # shared X: the joint problem keeps the projections' relative scales
            total = sum(float(torch.diagonal(g, dim1=-2, dim2=-1).sum()) for g in G.values())
            G = {p: g / max(total, 1e-30) for p, g in G.items()}
        return X, G

    def _g_weights(self, x, Xr):
        """The gradient factor's token weights (token kernel at the sequence level) from the inputs."""
        if Xr is None:
            return None
        if self.whiten:
            xw = kron.whitened_inputs(x, Xr)
            return xw @ xw.T if self.seq else (xw * xw).sum(1)
        return kron.token_kernel_from_inputs(x, Xr) if self.seq else kron.token_weights_from_inputs(x, Xr)

    def _x_weights(self, g, Gr, i=None, p=None):
        """The input factor's token weights (token kernel at the sequence level) from one projection's gradients."""
        if self.whiten:
            gw = kron.whitened_grads(g, Gr)
            if self.seq:
                return torch.einsum("tbd,sbd->ts", gw, gw)
            lev = (gw * gw).sum(dim=2)                          # per token and head
            if self.mon is not None:
                s = (self.v[i].double() @ lev.double())
                m = self.mon[i]
                m[f"S.{p}"] = s if f"S.{p}" not in m else m[f"S.{p}"] + s
            return lev.sum(dim=1)
        return kron.token_kernel_from_grads(g, Gr) if self.seq else kron.token_weights_from_grads(g, Gr)

    def register(self):
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            if self.whiten:              # whitening matrices: their scale is already irrelevant
                X_ref = self.X_ref[i] if self.X_ref is not None else None
                G_ref = self.G_ref[i] if self.G_ref is not None else None
            else:
                X_ref, G_ref = self._norm_refs(i)
            dev = attn.q_proj.weight.device
            Xr = X_ref.to(dev) if X_ref is not None else None
            Gr = {p: g.to(dev) for p, g in G_ref.items()} if G_ref is not None else None

            def fwd(module, inputs, output, i=i, Xr=Xr):
                x = inputs[0].detach()[0]
                self.x[i] = x
                self.v[i] = self._g_weights(x, Xr)   # sequence level: the token kernel x X x^T
            self.handles.append(attn.q_proj.register_forward_hook(fwd))
            for p in ("q_proj", "k_proj", "v_proj"):
                def bwd(module, grad_in, grad_out, i=i, p=p, Gr=Gr):
                    g = grad_out[0].detach()[0].reshape(-1, self.heads[p], self.d)
                    v = self.v[i]
                    if self.seq and v is not None:
                        self.acc[i].add_grad_cov(p, kron.kernel_grad_cov(g, v))
                    else:
                        self.acc[i].add_grad(p, g, v)
                    if Gr is not None:
                        wp = self._x_weights(g, Gr[p], i, p)
                        self.w[i] = wp if i not in self.w else self.w[i] + wp
                    if self.groups:
                        t = self.types.to(g.device)
                        for m in range(3):
                            self.acc[i].add_grad_group(m, p, g[t == m])
                    if self.diag is not None:
                        self._diagnose(i, p, g)
                    self.seen[i] = self.seen.get(i, 0) + 1
                    if self.seen[i] == 3:
                        w = self.w.get(i)
                        if self.mon is not None:
                            self.mon[i]["tokens"] += int(self.x[i].shape[0])
                            if w is not None and w.dim() == 1:
                                self.mon[i]["w"].append(float(w.double().sum()))
                                self.mon[i]["w2"] += float((w.double() ** 2).sum())
                        if self.first_token == "mean" and w is not None and w.dim() == 1 and w.numel() > 1:
                            w = w.clone()                       # the first token (the same in every sample)
                            w[0] = w[1:].mean()                 # weighs as an average token of its sample
                            self.w[i] = w
                        if self.token_w is not None and w is not None and w.dim() == 1:
                            self.token_w[i] = [float(f"{v:.5g}") for v in (w.double() / w.double().mean()).tolist()]
                        if self.seq and i in self.w:
                            self.acc[i].add_input_cov(kron.kernel_input_cov(self.x[i], self.w[i]),
                                                      int(self.x[i].shape[0]))
                        elif not self.groups:
                            self.acc[i].add_input(self.x[i], self.w.get(i))
                        else:                                   # with groups, their three sums are all that fits beside 13B
                            self.acc[i].tokens += int(self.x[i].shape[0])
                        if self.groups:
                            t = self.types.to(self.x[i].device)
                            for m in range(3):
                                self.acc[i].add_input_group(m, self.x[i][t == m])
                        if self.diag is not None:
                            self._diagnose_x(i)
                            self._diagnose_w(i)
                        for dct in (self.x, self.v, self.w, self.seen, self.gx):
                            dct.pop(i, None)
                self.handles.append(getattr(attn, p).register_full_backward_hook(bwd))

    def _diagnose(self, i, p, g):
        t = self.types.to(g.device)
        e = (g.float() ** 2).sum(dim=(1, 2))
        xx = (self.x[i].float() ** 2).sum(1)
        d = self.diag[i]
        for m in range(3):
            sel = t == m
            d[f"{p}.g2.{m}"] = d.get(f"{p}.g2.{m}", 0.0) + float(e[sel].sum())
            d[f"{p}.x2g2.{m}"] = d.get(f"{p}.x2g2.{m}", 0.0) + float((e[sel] * xx[sel]).sum())
        # Sequence-level (per-sample) Fisher trace ||sum_t x_t^T g_t||_F^2 = sum_{t,s} (x_t.x_s)(g_t.g_s),
        # split into blocks of token groups; its diagonal is the token-level trace above.
        if i not in self.gx:
            xf = self.x[i].float()
            self.gx[i] = xf @ xf.T
        gf = g.float().reshape(g.shape[0], -1)
        prod = self.gx[i] * (gf @ gf.T)
        for m in range(3):
            for m2 in range(m, 3):
                block = prod[t == m][:, t == m2].sum()
                if m2 != m:
                    block = 2 * block
                d[f"{p}.seq.{m}{m2}"] = d.get(f"{p}.seq.{m}{m2}", 0.0) + float(block)

    def _diagnose_w(self, i):
        """The input factor's reweighting: each token type's share of Tr X under the pass's weights.

        Token level: sum_t w_t ||x_t||^2 per type, with sum w and sum w^2 (the weights'
        effective sample size). Sequence level: Tr(x^T M x) split into blocks of types.
        """
        w = self.w.get(i)
        if w is None:
            return
        t = self.types.to(self.x[i].device)
        xf = self.x[i].float()
        d = self.diag[i]
        if w.dim() == 1:
            wf = w.float()
            e = wf * (xf ** 2).sum(1)
            d["w.sum"] = d.get("w.sum", 0.0) + float(wf.sum())
            d["w.sq"] = d.get("w.sq", 0.0) + float((wf ** 2).sum())
            d["w.pos0"] = d.get("w.pos0", 0.0) + float(wf[0])          # the first token (attention sink)
            top = int(wf.argmax())
            d["w.top1"] = d.get("w.top1", 0.0) + float(wf[top])        # each sample's heaviest token
            d[f"w.top1_type.{int(t[top])}"] = d.get(f"w.top1_type.{int(t[top])}", 0) + 1
            d["wx2.pos0"] = d.get("wx2.pos0", 0.0) + float(e[0])
            for m in range(3):
                d[f"w.type.{m}"] = d.get(f"w.type.{m}", 0.0) + float(wf[t == m].sum())
                d[f"wx2.{m}"] = d.get(f"wx2.{m}", 0.0) + float(e[t == m].sum())
            return
        K = self.gx[i] if i in self.gx else xf @ xf.T
        prod = w.float() * K
        for m in range(3):
            for m2 in range(m, 3):
                block = prod[t == m][:, t == m2].sum()
                if m2 != m:
                    block = 2 * block
                d[f"wx2.{m}{m2}"] = d.get(f"wx2.{m}{m2}", 0.0) + float(block)

    def _diagnose_x(self, i):
        t = self.types.to(self.x[i].device)
        xx = (self.x[i].float() ** 2).sum(1)
        d = self.diag[i]
        d["x2.pos0"] = d.get("x2.pos0", 0.0) + float(xx[0])
        for m in range(3):
            sel = t == m
            d[f"n.{m}"] = d.get(f"n.{m}", 0) + int(sel.sum())
            d[f"x2.{m}"] = d.get(f"x2.{m}", 0.0) + float(xx[sel].sum())

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _run_pass(model, messages, family, tokenizer, processor, args, cfg, X_ref, G_ref, groups=False):
    mu = lsvd.module("utils.model_utils")
    layers = mu.get_layers(model)
    cfg_attn = layers[0].self_attn.config
    n_heads, n_kv = cfg_attn.num_attention_heads, cfg_attn.num_key_value_heads
    head_dim = cfg_attn.hidden_size // n_heads
    col = _Collector(layers, n_heads, n_kv, head_dim, X_ref, G_ref, cfg.diagnostics,
                     groups=groups, seq=(cfg.factors in ("snkp", "skl")),
                     track=(cfg.diagnostics or cfg.shrink != "none"), whiten=(cfg.factors in ("kl", "skl")),
                     first_token=cfg.first_token, monitor=cfg.monitor, token_weights=cfg.token_weights,
                     precise=cfg.precise)
    device = layers[0].self_attn.q_proj.weight.device
    model.eval()
    params = []
    for p in model.parameters():
        p.requires_grad_(False)
    for name in ("q_proj", "k_proj", "v_proj"):         # a graph through every layer's q/k/v
        w = getattr(layers[0].self_attn, name).weight
        w.requires_grad_(True)
        params.append(w)
    col.register()
    stats = {"samples": 0, "skipped": 0, "tokens": 0, "response_tokens": 0}
    first_sample = None
    try:
        for msg in messages:
            kwargs, labels, info = train_inputs(family, msg, model, tokenizer, processor, device)
            if int((labels != -100).sum()) == 0:
                stats["skipped"] += 1
                continue
            col.types = None

            def first_fwd(module, inputs, output):
                if col.types is None:
                    col.types = token_types(info, inputs[0].shape[1])
            h = layers[0].self_attn.q_proj.register_forward_hook(first_fwd)
            with torch.enable_grad():
                out = model(**kwargs, labels=labels)
                out.loss.backward()
            h.remove()
            for w in params:
                w.grad = None
            stats["samples"] += 1
            stats["tokens"] += int(col.types.numel())
            stats["response_tokens"] += int((col.types == 2).sum())
            if col.token_w is not None:                       # one sample is enough
                first_sample = {"types": col.types.tolist(), "weights": [col.token_w.get(i) for i in range(len(layers))]}
                col.token_w = None
    finally:
        col.remove()
        for w in params:
            w.requires_grad_(False)
            w.grad = None
    X = [a.input_factor() for a in col.acc]
    G = [{p: g.detach().cpu() for p, g in a.G.items()} for a in col.acc]
    var = [a.variance() for a in col.acc]
    grp = None
    if groups:
        grp = [{"Xg": {m: x.detach().cpu() for m, x in a.Xg.items()},
                "Gg": {m: {p: g.detach().cpu() for p, g in d.items()} for m, d in a.Gg.items()},
                "ng": dict(a.ng)} for a in col.acc]
    mon = None
    if col.mon is not None:
        if col.seq and G_ref is not None:
            _sequence_terms(col.mon, G, G_ref, stats["samples"])
        mon = [{k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in m.items()} for m in col.mon]
    return {"X": X, "G": G, "stats": stats, "diag": col.diag, "groups": grp, "var": var, "monitor": mon,
            "first_sample": first_sample}


def _group_factors(g, kl):
    """The factors of one layer with one weight per token type, on the GPU if there is one (kl inverts them each step)."""
    if not (kl and torch.cuda.is_available()):
        return kron.group_nkp(g["Xg"], g["Gg"], g["ng"], steps=20, kl=kl)
    Xg = {m: x.cuda() for m, x in g["Xg"].items()}
    Gg = {m: {p: v.cuda() for p, v in d.items()} for m, d in g["Gg"].items()}
    X, G, w = kron.group_nkp(Xg, Gg, g["ng"], steps=20, kl=True)
    return X.cpu(), {p: v.cpu() for p, v in G.items()}, w


def _identity_factors(layers):
    """Identity references for every layer: the weights of the next pass are ||g_t||^2 and ||x_t||^2."""
    out_x, out_g = [], []
    for layer in layers:
        a = layer.self_attn
        d = a.config.hidden_size // a.config.num_attention_heads
        out_x.append(torch.eye(a.q_proj.weight.shape[1]))
        out_g.append({p: torch.eye(d).repeat(getattr(a, p).weight.shape[0] // d, 1, 1)
                      for p in ("q_proj", "k_proj", "v_proj")})
    return out_x, out_g


def _whiten_all(X, G):
    """Whitening matrices of every layer's factors, on the CPU: the references of a leverage-weighted pass."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return ([kron.whitening(x.to(dev)).cpu() for x in X],
            [{p: kron.whitening(g.to(dev)).cpu() for p, g in gi.items()} for gi in G])


def _logdets(X_ref, G_ref):
    """Per layer, the log-determinants of the unit-trace factors behind whitening matrices W = L^{-T}."""
    def ld(W):
        return -2.0 * torch.log(torch.diagonal(W.double(), dim1=-2, dim2=-1)).sum(-1)
    return [{"X": float(ld(x)), **{f"G.{p}": ld(g).tolist() for p, g in gi.items()}} for x, gi in zip(X_ref, G_ref)]


def _traces(G):
    """Per layer and projection, the trace of each head's gradient factor (its weight in the shared update)."""
    return [{p: torch.diagonal(g, dim1=-2, dim2=-1).sum(-1).tolist() for p, g in gi.items()} for gi in G]


def _sequence_terms(mon, G, G_ref, sequences: int) -> None:
    """The data terms of the KL objective for the gradients Gamma_n of whole sequences, per head: sum_n Tr(X^-1 Gamma_n^T
    G_h^-1 Gamma_n) = Tr(G_h^-1 G'_h), with X and G_h the references of the pass and G'_h the update that it has summed."""
    for i, m in enumerate(mon):
        m["sequences"] = sequences
        for p, W in G_ref[i].items():                              # W W^T = G_h^-1
            W = W.double()
            m[f"S.{p}"] = torch.einsum("bde,bdf,bfe->b", W, G[i][p].double(), W)


def _save_variants(args, cfg, factors, history, family):
    """Cache the factors a plain kl or skl run passes through under the names of the variants that use them.

    factors[k] is the pair (X, G) after pass k: K-FAC for k = 0, the KL-nearest factors after k passes
    otherwise. The mixed pairs combine pass 2 with K-FAC. The files are the ones calibrate() would write.
    """
    here = os.path.realpath(os.path.join(args.act_cache_dir, "cache"))          # <root>/<variant>/cache
    root, name = os.path.dirname(os.path.dirname(here)), f"vlmcurv_factors_n{args.nsamples}_s{args.seed}.pt"
    plain = replace(cfg, monitor=False, save_variants=False, diagnostics=False)
    pairs = [(replace(plain, factors="kfac", nkp_steps=2), factors[0])]
    pairs += [(replace(plain, nkp_steps=k), factors[k]) for k in range(1, len(factors))]
    if len(factors) > 2:
        pairs += [(replace(plain, nkp_steps=2, mix="x"), (factors[2][0], factors[0][1])),
                  (replace(plain, nkp_steps=2, mix="g"), (factors[0][0], factors[2][1]))]
    written = []
    for c, (X, G) in pairs:
        path = os.path.join(root, c.namespace(), "cache", name)
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        k = 0 if c.factors == "kfac" else c.nkp_steps
        torch.save({"X": X, "G": G, "history": history[:k + 1], "config": asdict(c), "group_weights": None,
                    "shrinkage": None, "family": family, "seconds": history[k]["seconds"],
                    "from_run_with_steps": cfg.nkp_steps}, path + ".part")
        os.replace(path + ".part", path)
        written.append(c.namespace())
    return written


def _variance_diagnostics(diag, X, G, var, X0, G0, k):
    """Per layer: the sampling variance of each unit-trace factor and, from pass 1 on,
    its distance to pass 0's K-FAC factor and the Ledoit-Wolf intensity toward it."""
    for i, d in enumerate(diag):
        v = var[i]
        if d is None or v["X"] is None:
            continue
        S = X[i]
        d["X.n"] = v["n"]
        d["X.var"] = v["X"]
        d["X.fro2hat"] = float((kron.unit_trace(S.double()) ** 2).sum())
        if k > 0:
            d["X.dist2_kfac"] = float(((kron.unit_trace(S.double()) - kron.unit_trace(X0[i].double())) ** 2).sum())
            d["X.alpha"] = float(kron.shrinkage_intensity(S, X0[i], v["X"]))
        for p, g in G[i].items():
            if p not in v["G"]:
                continue
            d[f"G.{p}.var"] = v["G"][p].tolist()
            d[f"G.{p}.fro2hat"] = (kron.unit_trace(g.double()) ** 2).sum(dim=(-2, -1)).tolist()
            if k > 0:
                d[f"G.{p}.alpha"] = kron.shrinkage_intensity(g, G0[i][p], v["G"][p]).tolist()


def _shrink_factors(X_fin, G_fin, X0, G0, var, mix):
    """Ledoit-Wolf shrinkage of the final factors toward pass 0's K-FAC factors:
    per layer for the shared input factor, per head for the gradient factors.
    Returns the shrunk factors and the intensities used."""
    Xs, Gs, used = [], [], []
    for i in range(len(X_fin)):
        v, rec = var[i], {}
        if mix != "g":
            a = kron.shrinkage_intensity(X_fin[i], X0[i], v["X"])
            Xs.append(kron.shrink(X_fin[i], X0[i], a))
            rec["X"] = float(a)
        else:
            Xs.append(X_fin[i])
        Gi = {}
        for p, g in G_fin[i].items():
            if mix != "x":
                a = kron.shrinkage_intensity(g, G0[i][p], v["G"][p])
                Gi[p] = kron.shrink(g, G0[i][p], a)
                rec[f"G.{p}"] = a.tolist()
            else:
                Gi[p] = g
        Gs.append(Gi)
        used.append(rec)
    return Xs, Gs, used


def factor_cache(args, cfg) -> str:
    """Where this variant's factors are kept. The rank allocation does not change them, so the variants that
    differ only in it read and write the same file."""
    name = f"vlmcurv_factors_n{args.nsamples}_s{args.seed}.pt"
    if cfg.alloc == "score":
        return os.path.join(args.act_cache_dir, "cache", name)
    here = os.path.realpath(os.path.join(args.act_cache_dir, "cache"))          # <root>/<variant>/cache
    return os.path.join(os.path.dirname(os.path.dirname(here)), replace(cfg, alloc="score").namespace(), "cache", name)


def surrogate_scores(model, args, cfg) -> None:
    """In place of LSVD's gradient pass: the scores that rank the singular components by the loss that the factors
    themselves predict, (1/2) c sigma^2 with c the factors' natural scale, or, with alloc="uniform", by their
    position, so that every head keeps the same number.

    LSVD multiplies the stored value by sigma and keeps the components with the largest products in each of Q, K and
    V, over all heads and layers; a stored sqrt(c) therefore orders them by c sigma^2.
    """
    from .fidelity import natural_scale
    gi = lsvd.module("utils.grad_info_utils")
    layers = lsvd.module("utils.model_utils").get_layers(model)
    gi.prepare_fuse_svd(model, args)
    stored = {}
    for i, layer in enumerate(layers):
        L = layer.self_attn.q_proj.scaling_diag_matrixS.double()
        X = L @ L.t()
        c = natural_scale(cfg.factors, float(torch.trace(X)), float((X * X).sum()), X.shape[0], 1)
        stored[f"layer_{i}"] = {}
        for p in ("q_proj", "k_proj", "v_proj"):
            S = getattr(layer.self_attn, p).svd_info["S"].float()
            if cfg.alloc == "uniform":
                n = S.shape[-1]
                # steps of 10%, far above the rounding of LSVD's 16-bit product
                value = 1.1 ** torch.arange(n, 0, -1, dtype=S.dtype).expand_as(S) / S.clamp_min(1e-30)
            else:
                value = torch.full_like(S, c ** 0.5)
            stored[f"layer_{i}"][p] = value
    torch.save(stored, gi.build_sigma_grad_info_cache_path(args, gi._resolve_grad_cache_dir(args)))


def calibrate(model, dataloader, tokenizer, image_processor, args, use_cache=True, cache_file=None, *, cfg, state):
    """Replacement for LSVD's calib_grad_distribution: sets both Kronecker factors."""
    mu = lsvd.module("utils.model_utils")
    layers = mu.get_layers(model)
    family = family_of(model, tokenizer, args)
    cache = factor_cache(args, cfg)
    # A diagnostics run recomputes its factors, since the diagnostics come from the
    # passes; it writes the cache only where none exists, so runs that already used a
    # cached factor keep it.
    if use_cache and os.path.exists(cache) and not (cfg.diagnostics or cfg.monitor or cfg.save_variants
                                                    or cfg.token_weights):
        saved = torch.load(cache, map_location="cpu")
        log.info("vlmcurv: factors from %s", cache)
    else:
        t0 = time.time()
        messages = state["messages"]
        passes = 1 if cfg.factors in ("kfac", "gnkp", "gkl", "facts") else 1 + cfg.nkp_steps
        X_ref = G_ref = None
        if cfg.factors == "facts":
            X_ref, G_ref = _identity_factors(layers)
        X0 = G0 = X_last = G_last = None
        history, group_weights, shrinkage, var = [], None, None, None
        record, kept = [], []                  # the monitor's record per pass; the factors of passes 0 to 3
        by_token = []                          # the first sample's token weights in the update of X, per pass
        for k in range(passes):
            out = _run_pass(model, messages, family, tokenizer, image_processor, args, cfg, X_ref, G_ref,
                            groups=(cfg.factors in ("gnkp", "gkl")))
            if cfg.monitor:
                record.append({"pass": k, "layers": out["monitor"], "traces": _traces(out["G"])})
                if cfg.factors in ("kl", "skl") and k > 0:       # the objective of pass k - 1's factors
                    record[-1]["logdets_of_references"] = _logdets(X_ref, G_ref)
            if cfg.token_weights:
                by_token.append({"pass": k, **out["first_sample"]})
            X, G, stats, diag, var = out["X"], out["G"], out["stats"], out["diag"], out["var"]
            history.append({"pass": k, **stats, "seconds": time.time() - t0})
            log.info("vlmcurv: pass %d of %d done: %s", k + 1, passes, stats)
            if k == 0:
                X0, G0 = X, G
            if diag is not None:
                _variance_diagnostics(diag, X, G, var, X0, G0, k)
                if cfg.run_dir:
                    torch.save(diag, os.path.join(cfg.run_dir, f"diagnostics_pass{k}.pt"))
            if cfg.factors in ("gnkp", "gkl"):
                res = [_group_factors(g, cfg.factors == "gkl") for g in out["groups"]]
                X = [r[0] for r in res]
                G = [r[1] for r in res]
                group_weights = [r[2] for r in res]
            X_last, G_last = X, G
            if cfg.save_variants and k <= 3:
                kept.append((X, G))
            if k + 1 < passes and cfg.factors in ("kl", "skl"):     # the next pass weighs by leverage
                X_ref, G_ref = _whiten_all(X, G)
            else:
                X_ref, G_ref = X, G
        seconds = time.time() - t0
        if cfg.monitor:                        # one more pass, which only evaluates the final factors
            Xw, Gw = _whiten_all(X_last, G_last)
            out = _run_pass(model, messages, family, tokenizer, image_processor, args,
                            replace(cfg, factors="skl" if cfg.factors == "skl" else "kl", first_token="leverage",
                                    diagnostics=False, token_weights=False),
                            Xw, Gw)
            record.append({"pass": passes, "evaluation_only": True, "layers": out["monitor"],
                           "logdets_of_references": _logdets(Xw, Gw)})
            del out, Xw, Gw
            shape = {"m": int(X_last[0].shape[-1]), "d": int(next(iter(G_last[0].values())).shape[-1])}
            with open(os.path.join(cfg.run_dir, "monitor.json"), "w") as f:
                json.dump({"factors": cfg.factors, "steps": cfg.nkp_steps, "seed": args.seed, **shape,
                           "passes": record}, f)
        if cfg.token_weights:
            with open(os.path.join(cfg.run_dir, "token_weights.json"), "w") as f:
                json.dump({"factors": cfg.factors, "steps": cfg.nkp_steps, "seed": args.seed,
                           "types": ["image", "prompt", "response"], "passes": by_token}, f)
        if cfg.save_variants:
            log.info("vlmcurv: cached the factors of %s", _save_variants(args, cfg, kept, history, family))
        X_fin = X0 if cfg.mix == "g" else X_last
        G_fin = G0 if cfg.mix == "x" else G_last
        if cfg.shrink == "lw":
            X_fin, G_fin, shrinkage = _shrink_factors(X_fin, G_fin, X0, G0, var, cfg.mix)
            log.info("vlmcurv: Ledoit-Wolf intensities of the input factor, per layer: %s",
                     [round(r.get("X", float("nan")), 3) for r in shrinkage])
        saved = {"X": X_fin, "G": G_fin, "history": history, "config": asdict(cfg), "group_weights": group_weights,
                 "shrinkage": shrinkage, "family": family, "seconds": seconds}
        if not os.path.exists(cache):
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save(saved, cache + ".part")
            os.replace(cache + ".part", cache)
    state["factors"] = {"history": saved["history"], "seconds": saved["seconds"], "cache": cache,
                        "group_weights": saved.get("group_weights"), "shrinkage": saved.get("shrinkage")}
    shifts = []
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for i, layer in enumerate(layers):
        L, s = kron.cholesky_lower(saved["X"][i].to(dev))
        shifts.append(s)
        L = L.cpu()                                             # one matrix, shared by the three projections
        for p in ("q_proj", "k_proj", "v_proj"):
            getattr(layer.self_attn, p).scaling_diag_matrixS = L
            U, s2 = kron.cholesky_upper(saved["G"][i][p].cuda() if torch.cuda.is_available() else saved["G"][i][p])
            mod = getattr(layer.self_attn, p)
            mod.output_grad_scaling_matrix = U.float().cpu()
            mod.output_grad_distribution = None
            shifts.append(s2)
    state["factors"]["max_diag_shift"] = max(shifts)


@contextlib.contextmanager
def checkpointed(layers):
    """Activation checkpointing of the decoder layers in the passes that back-propagate.

    A layer called with gradients enabled keeps only its input and recomputes its
    activations in the backward pass (torch.utils.checkpoint, non-reentrant), so a
    13B model's gradient passes fit on a 48 GB GPU. Calls under no_grad (generation,
    evaluation) run the layer unchanged. A checkpointed call bypasses the key-value
    cache, which the recomputation would append to a second time; gradient passes
    need none. Forward hooks of submodules fire again during the recomputation, on
    the same values; backward hooks fire once. The factors are the same as without.
    """
    patched = []
    for layer in layers:
        own = "forward" in layer.__dict__
        f = layer.forward

        def wrapped(*args, _f=f, _qwen=type(layer).__name__.startswith(("Qwen2VL", "Qwen2_5_VL")), **kwargs):
            if not torch.is_grad_enabled():
                return _f(*args, **kwargs)
            for k in ("past_key_value", "past_key_values"):
                if k in kwargs:
                    kwargs[k] = None
            asked = kwargs.get("use_cache", False)
            if "use_cache" in kwargs:
                kwargs["use_cache"] = False
            out = torch.utils.checkpoint.checkpoint(_f, *args, use_reentrant=False, **kwargs)
            # Qwen2-VL's and Qwen2.5-VL's decoder loops read the cache from the layer's output when they asked for one
            return out + (None,) if _qwen and asked and len(out) == 1 else out

        layer.forward = wrapped
        patched.append((layer, own, f))
    try:
        yield
    finally:
        for layer, own, f in patched:
            if own:
                layer.forward = f
            else:
                del layer.forward


def _with_checkpointing(svd_utils) -> None:
    """Run LSVD's svd_lm_setup (calibration, importance pass, SVD) with checkpointed layers."""
    inner = svd_utils.svd_lm_setup

    def setup(model, args, tokenizer=None, image_processor=None):
        with checkpointed(lsvd.module("utils.model_utils").get_layers(model)):
            return inner(model, args, tokenizer, image_processor)

    svd_utils.svd_lm_setup = setup


def _skip_input_calibration(*args, **kwargs):
    """LSVD's activation pass: the input factor comes from calibrate() instead."""
    log.info("vlmcurv: input factor comes from the joint calibration pass")


# --------------------------------------------------------------------------- installation

def install(cfg: MethodConfig) -> dict:
    """Patch LSVD's modules for this run; returns the shared state the run records."""
    state: dict = {"config": asdict(cfg)}
    svd_utils = lsvd.module("utils.svd_utils")
    if cfg.released():                     # LSVD as released: nothing is patched but the memory saving
        if cfg.checkpoint:
            _with_checkpointing(svd_utils)
        return state
    data_utils = lsvd.module("utils.data_utils")
    act = lsvd.module("utils.act_aware_utils")
    loss = lsvd.module("utils.loss_aware_utils")
    gptq = lsvd.module("utils.gptq_utils")
    original_setup = svd_utils.svd_lm_setup
    original_loaders = data_utils.get_loaders
    original_builder = gptq.message_to_prompt_train

    def aligned_builder(message, image_processor, model, tokenizer, label_mode="q-a", label_return=False):
        """LSVD's training-input builder, returning aligned labels in the shape each caller expects."""
        if tokenizer == "intern":
            return original_builder(message, image_processor, model, tokenizer, label_mode, label_return)
        family = "smolvlm" if tokenizer is None else ("llavanext" if tokenizer == "hf_v16" else "llava15")
        device = next(model.parameters()).device
        kwargs, labels, _ = train_inputs(family, message, model, tokenizer, image_processor, device)
        if family == "llava15":
            return kwargs["input_ids"], (kwargs["images"], kwargs["image_sizes"]), labels
        if family == "llavanext":
            return dict(kwargs), None, labels
        return dict(kwargs), None, {"input_ids": labels}

    if cfg.factors != "lsvd":
        act.calib_input_distributionlowresources = _skip_input_calibration
        act.calib_input_distribution = _skip_input_calibration

        def grad_replacement(model, dataloader, tokenizer, image_processor, args, use_cache=True, cache_file=None):
            return calibrate(model, dataloader, tokenizer, image_processor, args, use_cache, cache_file,
                             cfg=cfg, state=state)
        loss.calib_grad_distribution = grad_replacement
    if cfg.alloc != "score":
        def scores_from_the_factors(model, dataloader, tokenizer, image_processor, args, use_cache=True, cache_file=None):
            surrogate_scores(model, args, cfg)
        lsvd.module("utils.grad_info_utils").calib_grad_info = scores_from_the_factors

    def svd_lm_setup(model, args, tokenizer=None, image_processor=None):
        family = family_of(model, tokenizer, args)
        # LSVD's mains leave the model on the CPU until its calibration moves it; the
        # method's passes (and self-generation) run on LSVD's device from the start.
        device = lsvd.module("utils.utils").get_dev()
        model.to(device)

        def respond(messages, name):
            here = os.path.realpath(os.path.join(args.act_cache_dir, "cache"))      # <root>/<variant>/cache
            if name == "coco":                                                      # the same answers for every variant
                here = os.path.join(os.path.dirname(os.path.dirname(here)), "responses")
            path = os.path.join(here, f"vlmcurv_responses_{name}_n{len(messages)}_s{args.seed}.json")
            return self_generate(family, messages, model, tokenizer, image_processor, device, cfg.max_new_tokens, path)

        messages = calibration_messages(cfg, args, model.seqlen, original_loaders, respond)
        state["messages"] = messages
        state["family"] = family

        def loaders(name, nsamples=128, seed=0, seqlen=2048, model="", hf_token=None, eval_mode=False):
            if not eval_mode:
                return messages, None
            return original_loaders(name, nsamples=nsamples, seed=seed, seqlen=seqlen, model=model,
                                    hf_token=hf_token, eval_mode=eval_mode)

        with contextlib.ExitStack() as stack:
            data_utils.get_loaders = loaders
            stack.callback(setattr, data_utils, "get_loaders", original_loaders)
            if cfg.aligned:
                gptq.message_to_prompt_train = aligned_builder
                stack.callback(setattr, gptq, "message_to_prompt_train", original_builder)
            if cfg.targets != "data":
                st = stack.enter_context(SampledTargets(model, seed=cfg.seed, both=cfg.targets == "both"))
                state["targets"] = st.stats
            return original_setup(model, args, tokenizer, image_processor)

    svd_utils.svd_lm_setup = svd_lm_setup
    if cfg.checkpoint:
        _with_checkpointing(svd_utils)
    return state
