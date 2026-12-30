"""Which weights are behind the divergence of a few tokens (run.py --fidelity trace).

On the held-out ScienceQA texts with the most tokens whose divergence exceeds a threshold, the projections of the
compressed and of the uncompressed model are exchanged one layer, one kind of projection and one head at a time: what
an exchange does to the divergence of these tokens shows whether its weights cause it. For the heads that do, the
attention to the first token and the size of its value are recorded, before and after the compression. Then these heads
get their original weights back, and the divergence of all held-out texts is measured again.
"""

from __future__ import annotations

import os
import statistics
from collections import Counter

import torch

from . import bridge, lsvd
from .fidelity import PROJS, divergence, heldout_scienceqa, long_answers, projections, put, weight_error


@torch.no_grad()
def run_trace(model, family: str, args, rest, dense: list[dict], loaders, data_root: str, answers_dir: str,
              restore: list[str] | None = None, n_sqa: int = 256, n_coco: int = 128, max_new_tokens: int = 128,
              n_pick: int = 6, threshold: float = 1.0) -> dict:
    """restore: the heads that get their weights back ("27.q_proj.13"); without it, those that the trace finds."""
    processor, tokenizer = rest[-1], (rest[0] if len(rest) > 1 else None)
    device = lsvd.module("utils.utils").get_dev()
    model = model.to(device).eval()
    layers = lsvd.module("utils.model_utils").get_layers(model)
    low = projections(layers)
    for row in dense:
        for m in row.values():
            m.to(device)
            for name in ("svd_info", "scaling_diag_matrixS", "scaling_diag_matrix", "scaling_matrix_inverse_transpose",
                         "output_grad_scaling_matrix", "S_grad_info"):                                  # the host's memory
                m.__dict__.pop(name, None)
    cfg = layers[0].self_attn.config
    d = cfg.hidden_size // cfg.num_attention_heads
    where = (family, tokenizer, processor, device)
    texts = heldout_scienceqa(loaders, args, model.seqlen, n_sqa)
    if restore:
        out, chosen = {}, [(int(j), p, int(h)) for j, p, h in (r.split(".") for r in restore)]
    else:
        out, chosen = _find(model, layers, dense, low, texts, where, d, n_pick, threshold)
    out["heads"] = [f"{j}.{p}.{h}" for j, p, h in chosen]
    if not chosen:
        return out
    hooks = []
    for j, p in sorted({(j, p) for j, p, _ in chosen}):
        dW = weight_error(dense[j][p], low[j][p], _heads(cfg, p), d)
        hooks.append(low[j][p].register_forward_hook(_give_back([h for a, b, h in chosen if (a, b) == (j, p)], dW, d)))
    put(layers, dense)
    path = os.path.join(answers_dir, f"coco_answers_n{n_coco}_t{max_new_tokens}.json")
    longer = long_answers(family, model, tokenizer, processor, device, data_root, n_coco, max_new_tokens, path)
    for name, messages in (("sqa", texts), ("coco", longer)):
        out[name] = divergence(model, layers, dense, low, messages, *where)["summary"]
    for h in hooks:
        h.remove()
    return out


def _heads(cfg, p: str) -> int:
    return cfg.num_attention_heads if p == "q_proj" else cfg.num_key_value_heads


def _give_back(which: list[int], dW: torch.Tensor, d: int):
    """A forward hook that takes the weight error of some heads back out of a compressed projection's output."""
    def hook(module, inputs, output):
        y = output.clone()
        for h in which:
            y[..., h * d:(h + 1) * d] -= (inputs[0].float() @ dW[h].t()).to(y.dtype)
        return y
    return hook


def _find(model, layers, dense, low, texts, where, d: int, n_pick: int, threshold: float) -> tuple[dict, list]:
    """The heads whose original weights take away at least half of the divergence of the diverging tokens, on most of
    the n_pick texts with the most such tokens."""
    family, tokenizer, processor, device = where
    state: dict = {}

    def only_response(module, a):
        types = bridge.token_types(state["info"], a[0].shape[1])
        state["pos"] = (types == 2).nonzero().flatten().to(a[0].device) - 1          # position t - 1 predicts token t
        return (a[0][:, state["pos"]],) + tuple(a[1:])

    def logp(kwargs, modules):
        put(layers, modules)
        return torch.log_softmax(model(**kwargs, use_cache=False).logits[0].float(), dim=-1)

    def take(message):
        kwargs, _, state["info"] = bridge.train_inputs(family, message, model, tokenizer, processor, device)
        return kwargs

    kl = lambda p, q: (p.exp() * (p - q)).sum(-1).clamp_min(0).double()                                  # noqa: E731
    layer_ids, out = range(len(layers)), {"texts": []}
    head_hook = model.get_output_embeddings().register_forward_pre_hook(only_response)
    try:
        each = []
        for message in texts:
            kwargs = take(message)
            each.append(kl(logp(kwargs, dense), logp(kwargs, low)).cpu())
        tokens = torch.cat(each)
        far = tokens > threshold
        out |= {"tokens": len(tokens), "threshold": threshold, "diverging": int(far.sum()),
                "their_share": float(tokens[far].sum() / tokens.sum())}
        for n in sorted(range(len(each)), key=lambda i: -int((each[i] > threshold).sum()))[:n_pick]:
            far = each[n] > threshold
            if not far.any():
                break
            kwargs = take(texts[n])
            p0 = logp(kwargs, dense)
            loss = lambda modules: float(kl(p0, logp(kwargs, modules)).cpu()[far].sum())                  # noqa: E731
            swap = lambda f: [{p: (dense if f(i, p) else low)[i][p] for p in PROJS} for i in layer_ids]     # noqa: E731
            rec = {"text": n, "diverging": int(far.sum()), "divergence": loss(low),
                   "without_layer": [loss(swap(lambda i, p: i == j)) for j in layer_ids],
                   "only_layer": [loss(swap(lambda i, p: i != j)) for j in layer_ids]}
            j = min(layer_ids, key=lambda i: rec["without_layer"][i])
            rec |= {"layer": j, "without_projection": {q: loss(swap(lambda i, p: (i, p) == (j, q))) for q in PROJS}}
            q = min(PROJS, key=rec["without_projection"].get)
            dW = weight_error(dense[j][q], low[j][q], _heads(layers[j].self_attn.config, q), d)
            rec |= {"projection": q, "without_head": []}
            for h in range(len(dW)):
                hook = low[j][q].register_forward_hook(_give_back([h], dW, d))
                rec["without_head"].append(loss(low))
                hook.remove()
            rec["heads"] = [h for h, v in enumerate(rec["without_head"]) if v < 0.5 * rec["divergence"]]
            if q == "q_proj" and rec["heads"]:
                for name, modules in (("original", dense), ("compressed", low)):
                    put(layers, modules)
                    rec[name] = first_token(model, layers[j], kwargs, rec["heads"], state["pos"], far)
            out["texts"].append(rec)
    finally:
        head_hook.remove()
        put(layers, low)
    votes = Counter((r["layer"], r["projection"], h) for r in out["texts"] for h in r["heads"])
    return out, sorted(k for k, c in votes.items() if 2 * c > len(out["texts"]))


def first_token(model, layer, kwargs, which: list[int], pos: torch.Tensor, far: torch.Tensor) -> dict:
    """For some heads of a layer (Qwen2-VL, Qwen2.5-VL): the median share of the attention that goes to the first token,
    at the positions that predict the diverging tokens and at the other response positions, and the norm of the first
    token's value over the median of the others'."""
    attn, seen = layer.self_attn, {}
    hooks = [getattr(attn, p).register_forward_hook(lambda m, a, o, p=p: seen.__setitem__(p, o[0].float())) for p in PROJS]
    hooks.append(attn.register_forward_pre_hook(lambda m, a, k: seen.__setitem__("rope", k["position_embeddings"]),
                                                with_kwargs=True))
    model(**kwargs, use_cache=False)
    for h in hooks:
        h.remove()
    H, K = attn.config.num_attention_heads, attn.config.num_key_value_heads
    d = attn.config.hidden_size // H
    split = lambda t, n: t.view(t.shape[0], n, d).transpose(0, 1).repeat_interleave(H // n, 0)            # noqa: E731
    q, k, v = split(seen["q_proj"], H), split(seen["k_proj"], K), split(seen["v_proj"], K)               # (H, T, d)
    parts = attn.config.rope_scaling["mrope_section"] * 2                                              # time, height, width
    cos, sin = (torch.cat([m[i % 3] for i, m in enumerate(t.float().split(parts, dim=-1))], dim=-1)[0] for t in seen["rope"])
    turn = lambda t: t * cos + torch.cat((-t[..., d // 2:], t[..., :d // 2]), dim=-1) * sin               # noqa: E731
    q, k = turn(q), turn(k)
    later = torch.arange(k.shape[1], device=pos.device)[None] > pos[:, None]
    out: dict = {"diverging": [], "others": [], "value": []}
    far = far.to(pos.device)
    for h in which:
        first = torch.softmax(((q[h, pos] @ k[h].t()) / d ** 0.5).masked_fill(later, float("-inf")), -1)[:, 0]
        out["diverging"].append(statistics.median(first[far].tolist()))
        out["others"].append(statistics.median(first[~far].tolist()) if (~far).any() else None)
        size = v[h].norm(dim=-1)
        out["value"].append(float(size[0] / size[1:].median()))
    return out
