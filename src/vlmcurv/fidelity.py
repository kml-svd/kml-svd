"""How close a compressed model stays to the uncompressed one, on sequences the calibration did not see.

The compressed model and the uncompressed one differ only in the Q, K and V projections of the language
model, so both live on one GPU: `put` swaps one set of projections for the other. Three measurements:

- divergence(): teacher-forced on a response, the Kullback-Leibler divergence from the uncompressed to the
  compressed next-token distribution at every response token, and whether both would write the same token.
  It needs no labels and no evaluator, and it applies to answers of any length;
- second_order(): with the gradients of the uncompressed model, the quadratic loss that the error of each
  head's weight causes, (1/2) sum_t (g_t^T dW x_t)^2 at the token level and (1/2) sum_n (sum_t g_t^T dW x_t)^2
  at the sequence level, split by token type, beside the loss that the Kronecker factors predicted for the
  same error, (1/2) Tr(G dW X dW^T);
- the same pass can follow every singular component of every head (components=...): for the rank-one weight
  b a^T that component i stands for, with a^T X a = b^T G b = 1, the measured curvature
  sum_t (g_t^T b)^2 (x_t^T a)^2. Over the scale of the factors this is the calibration ratio of the paper:
  one when the factors predict the component's curvature exactly. From the components follow the loss of the
  truncation alone, without the rounding of the two thin factors to the model's 16 bits ("exact"), and the
  mean ratio of every input direction a over all output directions, and conversely ("dir_in", "dir_out"); for the
  gradients of whole sequences, Gamma_n = sum_t g_t x_t^T, that of every input direction ("dir_in_seq").

Held-out sequences: ScienceQA training problems that no calibration seed draws, with their reference answers
(the calibration's domain), and COCO images with generic instructions, answered at length by the
uncompressed model itself (another domain, and long answers).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

import torch

from . import bridge, lsvd
from .targets import SampledTargets

PROJS = ("q_proj", "k_proj", "v_proj")
HELDOUT_SEED = 20261228
TYPES = ("image", "prompt", "response", "first")     # the first token apart: it is the same in every sample


def projections(layers) -> list[dict]:
    """The Q, K and V modules of every layer, as they are now."""
    return [{p: getattr(layer.self_attn, p) for p in PROJS} for layer in layers]


def put(layers, modules: list[dict]) -> None:
    for layer, m in zip(layers, modules):
        for p in PROJS:
            setattr(layer.self_attn, p, m[p])


# --------------------------------------------------------------------------- held-out sequences

def _image_of(message) -> str:
    return next(m["value"] for m in message if m["type"] == "image")


def heldout_scienceqa(loaders, args, seqlen: int, n: int, seeds=range(5), nmax: int = 1024) -> list:
    """n ScienceQA training problems with an image, none of them drawn by the calibration sampler for `seeds`."""
    draw = lambda k, s: loaders(args.cal_dataset, nsamples=k, seed=s, model=args.model, seqlen=seqlen,  # noqa: E731
                                eval_mode=False)[0]
    used = {_image_of(m) for s in seeds for m in draw(nmax, s)}
    out = []
    for m in draw(20 * n, HELDOUT_SEED):
        key = _image_of(m)
        if key not in used:
            used.add(key)
            out.append(m)
            if len(out) == n:
                return out
    raise RuntimeError(f"only {len(out)} held-out problems")


def heldout_images(data_root: str, n: int = 128) -> frozenset[str]:
    """The file names of long_answers()'s images, which a calibration on COCO leaves out (--calib-set coco)."""
    return frozenset(os.path.basename(_image_of(m)) for m in bridge.generic_messages(data_root, n, HELDOUT_SEED))


def long_answers(family, model, tokenizer, processor, device, data_root: str, n: int, max_new_tokens: int,
                 path: str) -> list:
    """n COCO images with generic instructions, answered greedily by the model as it is now (kept in `path`)."""
    messages = bridge.generic_messages(data_root, n, HELDOUT_SEED)
    return bridge.self_generate(family, messages, model, tokenizer, processor, device, max_new_tokens, path)


# --------------------------------------------------------------------------- outputs

@torch.no_grad()
def divergence(model, layers, dense, low, messages, family, tokenizer, processor, device) -> dict:
    """Per sequence: response tokens, summed KL(uncompressed || compressed), tokens on which both argmaxes
    agree, and the two summed cross-entropies of the response as given."""
    head = model.get_output_embeddings()
    state = {}

    def only_response(module, args):
        h = args[0]
        types = bridge.token_types(state["info"], h.shape[1])
        state["pos"] = (types == 2).nonzero().flatten().to(h.device) - 1       # position t - 1 predicts token t
        return (h[:, state["pos"]],) + tuple(args[1:])

    hook = head.register_forward_pre_hook(only_response)
    rows = {k: [] for k in ("tokens", "kl", "same", "ce_dense", "ce_low")}
    model.eval()
    try:
        for msg in messages:
            kwargs, labels, info = bridge.train_inputs(family, msg, model, tokenizer, processor, device)
            state["info"] = info
            logp = []
            for modules in (dense, low):
                put(layers, modules)
                out = model(**kwargs, use_cache=False)
                logp.append(torch.log_softmax(out.logits[0].float(), dim=-1))
                del out
            p0, p1 = logp
            n = p0.shape[0]
            if n == 0:
                continue
            target = info["input_ids"][0, -n:].to(p0.device)[:, None]           # the response ends the sequence
            rows["tokens"].append(n)
            rows["kl"].append(float((p0.exp() * (p0 - p1)).sum(-1).clamp_min(0).double().sum()))
            rows["same"].append(int((p0.argmax(-1) == p1.argmax(-1)).sum()))
            rows["ce_dense"].append(-float(p0.gather(1, target).double().sum()))
            rows["ce_low"].append(-float(p1.gather(1, target).double().sum()))
    finally:
        hook.remove()
        put(layers, low)
    total = sum(rows["tokens"])
    rows["summary"] = {"sequences": len(rows["tokens"]), "response_tokens": total,
                       "kl_per_token": sum(rows["kl"]) / total, "same_token": sum(rows["same"]) / total,
                       "ce_increase_per_token": (sum(rows["ce_low"]) - sum(rows["ce_dense"])) / total}
    return rows


# --------------------------------------------------------------------------- the second-order loss

def component_directions(module, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(A, B, S) of one projection's heads: component i of head h is the weight S_hi b_hi a_hi^T.

    LSVD keeps on the module its SVD of U_G W L_X, with X = L_X L_X^T and G = U_G^T U_G. The directions are the
    columns of L_X^{-T} V and U_G^{-1} U, for which a^T X a = 1 and b^T G b = 1. A holds the a_hi of all heads
    side by side, (m, H d); B is (H, d, d).
    """
    info = module.svd_info
    L = module.scaling_diag_matrixS.to(device).double()
    V = info["V"].to(device).double()                                        # (H, m, d)
    A = torch.linalg.solve_triangular(L.t(), V.transpose(0, 1).reshape(V.shape[1], -1), upper=True)
    B = info["output_grad_scaling_matrix_inv"].to(device).double() @ info["U"].to(device).double()
    return A.float(), B.float(), info["S"].to(device).float()


def remember_components() -> None:
    """Make LSVD's truncation note on each projection which singular components of its heads it keeps (module.kept)."""
    cls = lsvd.module("utils.svd_utils").SVDLinear
    inner = cls.from_linear_with_grad

    def noting(linear, *args, **kwargs):
        new = inner(linear, *args, **kwargs)
        chosen = kwargs["singular_indices"]
        of = (lambda h: chosen.get(h, [])) if isinstance(chosen, dict) else chosen.__getitem__
        new.kept = [[int(i) for i in of(h)] or [0] for h in range(new.head_num)]          # LSVD keeps one at least
        return new
    cls.from_linear_with_grad = staticmethod(noting)


def kept_mask(low_module, heads: int, d: int) -> torch.Tensor | None:
    """(H, d): 1 for the components that the compressed projection keeps; None if they were not noted."""
    noted = next((m.kept for m in low_module.modules() if hasattr(m, "kept")), None)
    if noted is None:
        return None
    mask = torch.zeros(heads, d, dtype=torch.bool)
    for h, idx in enumerate(noted):
        mask[h, idx] = True
    return mask


class _Loss:
    """Hooks on the uncompressed projections: the weight error's effect on the output, times the gradient."""

    def __init__(self, layers, dense, low, heads, d, components=None):
        self.layers, self.dense, self.low, self.heads, self.d = layers, dense, low, heads, d
        self.follow = components or []                     # the layers whose components are followed in this pass
        self.keep, self.types, self.handles, self.acc = {}, None, [], {}
        self.armed = True                                  # False while a checkpointed forward pass runs: see second_order()
        dev = dense[0]["q_proj"].weight.device
        self.dirs = {(i, p): component_directions(dense[i][p], dev) for i in self.follow for p in PROJS}
        self.uinv = {(i, p): dense[i][p].svd_info["output_grad_scaling_matrix_inv"].to(dev).float()
                     for i in self.follow for p in PROJS}
        self.linv, self.xlev, self.cut = {}, {}, {}
        for i in self.follow:
            L = dense[i]["q_proj"].scaling_diag_matrixS.to(dev).double()                  # Q, K and V share X = L L^T
            eye = torch.eye(L.shape[0], dtype=L.dtype, device=dev)
            self.linv[i] = torch.linalg.solve_triangular(L, eye, upper=False).float()
            for p in PROJS:
                kept = kept_mask(low[i][p], heads[p], d)
                if kept is not None:
                    self.cut[(i, p)] = self.dirs[(i, p)][2] * (~kept).to(dev)             # sigma of what is discarded

    def _add(self, key, value):
        self.acc[key] = value if key not in self.acc else self.acc[key] + value

    def _by_type(self, per_token: torch.Tensor) -> torch.Tensor:
        """(T, H) -> (4, H): sums over the token types."""
        out = per_token.new_zeros(4, per_token.shape[1])
        return out.index_add_(0, self.types.to(per_token.device), per_token)

    def register(self):
        for i in range(len(self.layers)):
            for p in PROJS:
                def fwd(module, inputs, output, i=i, p=p):
                    if not self.armed:
                        return
                    x = inputs[0].detach()
                    with torch.no_grad():
                        dy = (self.low[i][p](x) - output.detach())[0]
                        z = None
                        if (i, p) in self.dirs:
                            z = (x[0].float() @ self.dirs[(i, p)][0]).view(x.shape[1], self.heads[p], self.d)
                            if p == "q_proj":                                   # the leverage x^T X^-1 x of the inputs
                                self.xlev[i] = ((x[0].float() @ self.linv[i].t()) ** 2).sum(-1)
                    self.keep[(i, p)] = (dy, output.detach()[0], z)

                def bwd(module, grad_in, grad_out, i=i, p=p):
                    dy, y, z = self.keep.pop((i, p))
                    H, d = self.heads[p], self.d
                    g = grad_out[0].detach()[0].float().view(-1, H, d)
                    dy, y = dy.float().view(-1, H, d), y.float().view(-1, H, d)
                    c = (g * dy).sum(-1).double()                                     # (T, H): g_t^T dW x_t
                    self._add((i, p, "tok"), self._by_type(c * c))
                    self._add((i, p, "seq"), c.sum(0) ** 2)
                    self._add((i, p, "err"), self._by_type((dy * dy).sum(-1).double()))
                    self._add((i, p, "ref"), self._by_type((y * y).sum(-1).double()))
                    if z is not None:
                        # the leverage g^T G^-1 g of each token's gradient under the factors as stored (plain sums)
                        lev = ((g.transpose(0, 1) @ self.uinv[(i, p)]) ** 2).sum(-1).transpose(0, 1)
                        self._add((i, p, "lev"), self._by_type(lev.double()))
                        B = self.dirs[(i, p)][1]
                        gb = (g.transpose(0, 1) @ B).transpose(0, 1)
                        q = z * gb
                        self._add((i, p, "comp_tok"), (q * q).double().sum(0))
                        self._add((i, p, "comp_seq"), q.double().sum(0) ** 2)
                        # sums over a basis of the other side: d (or m) times the mean curvature of a direction
                        self._add((i, p, "dir_in"), ((z * z).double() * lev[..., None]).sum(0))
                        self._add((i, p, "dir_out"), ((gb * gb).double() * self.xlev[i][:, None, None]).sum(0))
                        # and for the whole sequence: ||U^-T Gamma_n a||^2, with G = U^T U
                        za = z.permute(1, 2, 0) @ (g.transpose(0, 1) @ self.uinv[(i, p)])               # (H, d, d)
                        self._add((i, p, "dir_in_seq"), (za * za).double().sum(-1))
                        if (i, p) in self.cut:
                            cut = self.cut[(i, p)]
                            c = -(q * cut).sum(-1).double()                      # g_t^T dW x_t before any rounding
                            self._add((i, p, "exact_tok"), self._by_type(c * c))
                            self._add((i, p, "exact_seq"), c.sum(0) ** 2)
                            e = (z * cut).transpose(0, 1) @ B.transpose(1, 2)
                            self._add((i, p, "exact_err"), self._by_type((e * e).sum(-1).transpose(0, 1).double()))
                m = self.dense[i][p]
                self.handles += [m.register_forward_hook(fwd), m.register_full_backward_hook(bwd)]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles, self.keep = [], {}


def second_order(model, layers, dense, low, messages, family, tokenizer, processor, device, heads, d,
                 checkpoint=False, components=()) -> dict:
    """The quadratic loss of the weight errors, summed over the sequences: {(layer, projection, what): tensor},
    and the number of tokens of each type under "n"."""
    put(layers, dense)
    model.eval()
    for prm in list(model.parameters()) + [q for row in low for mod in row.values() for q in mod.parameters()]:
        prm.requires_grad_(False)
    roots = [dense[0][p].weight for p in PROJS]                       # a graph through every projection
    for w in roots:
        w.requires_grad_(True)
    loss = _Loss(layers, dense, low, heads, d, list(components))
    loss.register()
    ctx = bridge.checkpointed(layers) if checkpoint else contextlib.nullcontext()
    try:
        with ctx:
            for msg in messages:
                kwargs, labels, info = bridge.train_inputs(family, msg, model, tokenizer, processor, device)
                loss.types = None

                def first(module, inputs, output):
                    if loss.types is None:
                        t = bridge.token_types(info, inputs[0].shape[1]).clone()
                        t[0] = 3
                        loss.types = t
                        loss._add("n", torch.bincount(t, minlength=4))
                h = dense[0]["q_proj"].register_forward_hook(first, prepend=True)
                with torch.enable_grad():
                    loss.armed = not checkpoint                       # a checkpointed layer runs again in the backward
                    out = model(**kwargs, labels=labels)
                    loss.armed = True
                    out.loss.backward()
                h.remove()
                for w in roots:
                    w.grad = None
    finally:
        loss.remove()
        for w in roots:
            w.requires_grad_(False)
            w.grad = None
        put(layers, low)
    return {k: v.cpu() for k, v in loss.acc.items()}


@torch.no_grad()
def weight_error(dense_module, low_module, heads: int, d: int) -> torch.Tensor:
    """dW of one projection per head, (H, d, m), read off the compressed module by applying it to the identity."""
    W = dense_module.weight
    eye = torch.eye(W.shape[1], dtype=W.dtype, device=W.device)[None]
    low = low_module(eye)[0].float()
    if getattr(dense_module, "bias", None) is not None:
        low = low - low_module(torch.zeros_like(eye[:, :1]))[0].float()
    return (low.t() - W.float()).view(heads, d, -1)


@torch.no_grad()
def predicted(layers, dense, low, heads, d) -> dict:
    """Tr(G dW X dW^T) per head for the factors that LSVD holds on the uncompressed modules, at their own scale,
    and Tr X and ||X||_F^2, from which natural_scale() follows."""
    out = {}
    for i in range(len(layers)):
        for p in PROJS:
            m = dense[i][p]
            dev = m.weight.device
            L = m.scaling_diag_matrixS.to(dev).float()
            U = m.output_grad_scaling_matrix.to(dev).float()
            E = U @ weight_error(m, low[i][p], heads[p], d) @ L
            out[(i, p, "pred")] = (E.double() ** 2).sum(dim=(1, 2)).cpu()
            if p == "q_proj":
                X = L @ L.t()
                out[(i, p, "trX")] = torch.trace(X).double().cpu()[None]
                out[(i, p, "froX2")] = (X.double() ** 2).sum().cpu()[None]
    return out


def natural_scale(factors: str, tr_x: float, fro_x2: float, m: int, tokens: int) -> float:
    """c such that c X (x) G_h is each criterion's own estimate of head h's Fisher sum_t (x x^T) (x) (g g^T).

    The factors are stored as plain sums. K-FAC: the product of the means times the number of tokens, c = 1/T.
    KL-nearest: with X at unit trace, G / m is the exact minimizer given X, c = 1 / (m Tr X). Frobenius-nearest:
    with X at unit trace, the minimizer given X is G / ||X||_F^2, c = Tr X / ||X||_F^2.
    """
    if factors in ("kl", "skl", "gkl"):
        return 1.0 / (m * tr_x)
    if factors in ("nkp", "snkp"):
        return tr_x / fro_x2
    return 1.0 / tokens


# --------------------------------------------------------------------------- one run

FOLLOWED = ("comp_tok", "comp_seq", "lev", "dir_in", "dir_out", "dir_in_seq", "exact_tok", "exact_seq", "exact_err")
BY_TYPE = ("tok", "err", "ref", "lev", "exact_tok", "exact_err")                 # (token types, heads), not (heads, ...)


def _stack(acc: dict, layers, what: str) -> torch.Tensor:
    """(layers, heads of Q, K and V, ...) from the per-projection tensors; the head axis comes last, or before the
    components."""
    rows = []
    for i in layers:
        parts = [acc[(i, p, what)] for p in PROJS]
        axis = 1 if what in BY_TYPE else 0
        rows.append(torch.cat(parts, dim=axis))
    return torch.stack(rows)


def run_fidelity(model, family: str, args, rest, run_dir: Path, dense: list[dict], config: dict, calibration: list,
                 loaders, data_root: str, answers_dir: str, full: bool = False, n_sqa: int = 256, n_coco: int = 128,
                 max_new_tokens: int = 128, chunk: int | None = None) -> dict:
    """Measure a model that LSVD has just compressed; `dense` holds its projections from before, `config` says how
    the factors were computed (vlmcurv.bridge.MethodConfig) and `calibration` holds the calibration sequences.

    Writes fidelity.json (outputs per sequence and the summaries) and, with full=True, fidelity.npz: per layer and
    head (Q, then K, then V) the measured and predicted second-order losses, of the weights as deployed in 16 bits and
    of the truncation alone, and per singular component its singular value, whether it is kept, its measured curvature
    and those of its two directions, on the calibration sequences ("cal") and on held-out ones ("held"), always for the
    reference answers. If the factors were computed with drawn targets, a last pass over the held-out sequences takes
    the loss that they stand for ("own").
    """
    import numpy as np
    processor, tokenizer = rest[-1], (rest[0] if len(rest) > 1 else None)
    device = lsvd.module("utils.utils").get_dev()
    model = model.to(device).eval()
    layers = lsvd.module("utils.model_utils").get_layers(model)
    low = projections(layers)
    for row in dense:
        for m in row.values():
            m.to(device)
            if not full:                                        # tens of gigabytes of the host's memory
                for name in ("svd_info", "scaling_diag_matrixS", "scaling_diag_matrix", "scaling_matrix_inverse_transpose",
                             "output_grad_scaling_matrix", "S_grad_info"):
                    m.__dict__.pop(name, None)
    cfg = layers[0].self_attn.config
    heads = {"q_proj": cfg.num_attention_heads, "k_proj": cfg.num_key_value_heads, "v_proj": cfg.num_key_value_heads}
    d = cfg.hidden_size // cfg.num_attention_heads
    t0 = time.time()
    held = heldout_scienceqa(loaders, args, model.seqlen, n_sqa)
    put(layers, dense)
    path = os.path.join(answers_dir, f"coco_answers_n{n_coco}_t{max_new_tokens}.json")
    longer = long_answers(family, model, tokenizer, processor, device, data_root, n_coco, max_new_tokens, path)
    where = (family, tokenizer, processor, device)
    result = {"family": family, "method": config, "ratio": args.rank_ratio, "seed": args.seed,
              "outputs": {"sqa": divergence(model, layers, dense, low, held, *where),
                          "coco": divergence(model, layers, dense, low, longer, *where)}}
    result["seconds_outputs"] = time.time() - t0
    (Path(run_dir) / "fidelity.json").write_text(json.dumps(result))
    if not full:
        return {k: v["summary"] for k, v in result["outputs"].items()}

    n_layers = len(layers)
    m = int(dense[0]["q_proj"].weight.shape[1])
    chunk = chunk or (n_layers if n_layers * m <= 150_000 else -(-n_layers // 2))     # the 13B model's directions: 13 GB
    pred = predicted(layers, dense, low, heads, d)
    arrays = {"pred": _stack(pred, range(n_layers), "pred").numpy()}
    for name in ("trX", "froX2"):
        arrays[name] = np.array([float(pred[(i, "q_proj", name)]) for i in range(n_layers)])
    arrays["sigma"] = torch.stack([torch.cat([dense[i][p].svd_info["S"].float().cpu() for p in PROJS])
                                   for i in range(n_layers)]).numpy()
    arrays["kept"] = torch.stack([torch.cat([kept_mask(low[i][p], heads[p], d) for p in PROJS])
                                  for i in range(n_layers)]).numpy()
    passes = [("cal", calibration, contextlib.nullcontext), ("held", held, contextlib.nullcontext)]
    if config.get("targets", "data") != "data":
        passes.append(("own", held, lambda: SampledTargets(model, seed=HELDOUT_SEED, both=config["targets"] == "both")))
    for tag, messages, loss in passes:
        for start in range(0, n_layers, chunk):
            follow = range(start, min(start + chunk, n_layers))
            with loss():
                acc = second_order(model, layers, dense, low, messages, *where, heads, d,
                                   checkpoint=config.get("checkpoint", False), components=follow)
            if start == 0:
                arrays[f"{tag}_n"] = acc["n"].numpy()
                for what in ("tok", "seq", "err", "ref"):
                    arrays[f"{tag}_{what}"] = _stack(acc, range(n_layers), what).float().numpy()
            for what in FOLLOWED:
                arrays.setdefault(f"{tag}_{what}", []).append(_stack(acc, follow, what).float().numpy())
            torch.cuda.empty_cache()
        for what in FOLLOWED:
            arrays[f"{tag}_{what}"] = np.concatenate(arrays[f"{tag}_{what}"])
    result["samples"] = {"cal": len(calibration), "held": len(held)}
    result["shape"] = {"layers": n_layers, "heads": heads, "d": d, "m": m}
    result["seconds"] = time.time() - t0
    np.savez_compressed(Path(run_dir) / "fidelity.npz", **arrays)
    (Path(run_dir) / "fidelity.json").write_text(json.dumps(result))
    return {k: v["summary"] for k, v in result["outputs"].items()}
