"""Inference cost of a compressed model: latency and memory, the key-value cache included.

LSVD's evaluation keeps the per-head factors in its own wrappers (SVDLinear), which
rebuild their padded weights at every call and hand full keys and values to the
cache. That is right for accuracy and wrong for cost. This module takes the same
factors and runs them the way a deployment would, inside Hugging Face's `generate`:

- a projection is one dense down-projection, the heads' ranks side by side, followed
  by the heads' up-projections in one batched product (HeadFactors);
- with `cache="latent"`, the key-value cache stores the down-projected activations
  z_K and z_V, as many numbers per token as the heads' ranks add up to, instead of K
  and V (heads x head dimension). A new token's attention needs neither K nor V: its
  scores are computed on z_K, with the rotary embedding moved onto the up-projection
  (HeadFactors.scores), and the attention-weighted sum is taken over z_V and
  projected up once (HeadFactors.rebuild_sum). Both are exact;
- with `cache="full"`, only the projections change and the cache holds K and V, as in
  the uncompressed model.

The uncompressed model is timed in the same loop with its own attention. Times are for
the language model: the prefill of the whole prompt, image tokens included, and the
mean time per new token after it.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import lsvd


class HeadFactors(nn.Module):
    """One projection y_h = A_h B_h x for heads of unequal ranks r_h.

    `down` holds the B_h stacked (R x m, R = sum of the ranks), `up` the A_h^T padded to
    the largest rank (heads x r_max x d); `index` maps (head, k) to its column of z = B x,
    or to a zero column appended to z when k exceeds the head's rank.
    """

    def __init__(self, ups: list[torch.Tensor], down: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        ranks = [a.shape[1] for a in ups]
        self.heads, self.d, self.rank, self.r_max = len(ups), ups[0].shape[0], sum(ranks), max(ranks)
        if down.shape[0] != self.rank:
            raise ValueError(f"{down.shape[0]} rows in the down-projection for ranks that add up to {self.rank}")
        up = down.new_zeros(self.heads, self.r_max, self.d)
        index = torch.full((self.heads, self.r_max), self.rank, dtype=torch.long, device=down.device)
        start = 0
        for h, a in enumerate(ups):
            r = a.shape[1]
            up[h, :r] = a.t().to(up)
            index[h, :r] = torch.arange(start, start + r, device=down.device)
            start += r
        head_of = torch.repeat_interleave(torch.arange(self.heads), torch.tensor(ranks)).to(down.device)
        self.down = nn.Parameter(down.clone(), requires_grad=False)
        self.up = nn.Parameter(up, requires_grad=False)
        self.register_buffer("index", index)
        self.register_buffer("head_of", head_of)                                       # the head of each column of z
        self.register_buffer("members", F.one_hot(head_of, self.heads).to(up.dtype))   # R x heads
        self.register_buffer("rows", torch.cat([a.t() for a in ups]).to(up))           # the A_h^T stacked, R x d
        self.bias = None if bias is None else nn.Parameter(bias.clone().to(up), requires_grad=False)

    @classmethod
    def from_svd_linear(cls, svd) -> "HeadFactors":
        """From LSVD's SVDLinear, whose BLinear may sit in a (pass-through) quantization wrapper."""
        down = getattr(svd.BLinear, "module", svd.BLinear).weight.data
        A = svd.ALinear
        ups = [a.data for a in A] if isinstance(A, nn.ParameterList) else list(A.data.unbind(0))
        return cls(ups, down, None if svd.bias is None else svd.bias.data)

    def stored_values(self) -> int:
        """Numbers a deployment stores: the factors without the padding, and the bias."""
        ranks = (self.index < self.rank).sum(1)
        return self.down.numel() + int(ranks.sum()) * self.d + (0 if self.bias is None else self.bias.numel())

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        """z = B x: (b, t, m) -> (b, t, R)."""
        return F.linear(x, self.down)

    def rebuild(self, z: torch.Tensor) -> torch.Tensor:
        """The projection's output per head from z: (b, t, R) -> (b, heads, t, d)."""
        b, t, _ = z.shape
        z = F.pad(z, (0, 1)).index_select(-1, self.index.flatten())
        z = z.view(b * t, self.heads, self.r_max).transpose(0, 1)
        y = torch.bmm(z, self.up).view(self.heads, b, t, self.d).transpose(0, 1)
        if self.bias is not None:
            y = y + self.bias.view(1, self.heads, 1, self.d)
        return y

    def rebuild_sum(self, s: torch.Tensor, groups: int) -> torch.Tensor:
        """The values' weighted sums from latent sums: s (b, heads * groups, R) -> (b, heads * groups, d).

        Row h of s sums z_V with query head h's attention weights; its columns of value
        head h // groups are the only ones that head needs. The weights add up to one, so
        the bias enters as it is.
        """
        b, n, _ = s.shape
        idx = self.index.repeat_interleave(groups, 0) if groups > 1 else self.index
        up = self.up.repeat_interleave(groups, 0) if groups > 1 else self.up
        s = F.pad(s, (0, 1)).gather(2, idx.expand(b, n, self.r_max))
        y = torch.bmm(s.transpose(0, 1), up).transpose(0, 1)
        if self.bias is not None:
            bias = self.bias.view(self.heads, self.d)
            y = y + (bias.repeat_interleave(groups, 0) if groups > 1 else bias)
        return y

    def scores(self, q: torch.Tensor, z: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
        """q . (R_t A_h z_t) for every cached token t, without rebuilding the keys.

        q: (b, heads * groups, d), the rotated queries of one new token; z: (b, T, R); turn:
        (b, T, d), the cosines then the sines of each token's rotary angles. The rotation R_t
        acts on the pairs (i, i + d/2), so with q = (q1, q2) and A_h = (A1; A2),
            q . (R_t A_h z) = sum_r z_r sum_i [ cos_ti (q1 A1 + q2 A2)_ir + sin_ti (q2 A1 - q1 A2)_ir ]:
        a product of `turn` with a d x R matrix per query, then a sum over each head's columns.
        Returns (b, heads * groups, T).
        """
        b, n, d = q.shape
        q = q.view(b, self.heads, n // self.heads, d).transpose(1, 2)                  # (b, groups, heads, d)

        def onto(q, a):
            (q1, q2), (a1, a2) = q.chunk(2, -1), a.chunk(2, -1)
            return torch.cat((q1 * a1 + q2 * a2, q2 * a1 - q1 * a2), -1).transpose(-1, -2)

        u = turn[:, None] @ onto(q[:, :, self.head_of], self.rows)                      # (b, groups, T, R)
        s = u.mul_(z[:, None]) @ self.members                                          # (b, groups, T, heads)
        if self.bias is not None:
            s = s + turn[:, None] @ onto(q, self.bias.view(self.heads, d))
        return s.permute(0, 3, 1, 2).reshape(b, n, z.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The projection as a drop-in linear layer: (b, t, m) -> (b, t, heads * d)."""
        y = self.rebuild(self.latent(x))
        return y.transpose(1, 2).flatten(2)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def _rotary(attn, position_embeddings) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin as (b, 1, t, d); Qwen2-VL's three position axes are merged by its sections."""
    cos, sin = position_embeddings
    if cos.dim() == 4:
        sections = attn.rope_scaling["mrope_section"] * 2
        cos, sin = (torch.cat([m[i % 3] for i, m in enumerate(c.split(sections, dim=-1))], dim=-1) for c in (cos, sin))
    return cos.unsqueeze(1), sin.unsqueeze(1)


def _rotary_history(cache, layer_idx: int, cos, sin):
    """The rotary angles of every cached position, cosines then sines of the d/2 pairs, as (b, T, d):
    kept once per cache and extended by the first layer."""
    if layer_idx == 0:
        half = cos.shape[-1] // 2                       # both halves of cos (and of sin) are equal
        new = torch.cat((cos[:, 0, :, :half], sin[:, 0, :, :half]), -1)
        old = getattr(cache, "_rotary_history", None)
        cache._rotary_history = new if old is None else torch.cat((old, new), 1)
    return cache._rotary_history


def latent_attention(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_value=None, **kwargs):
    """The attention of a Llama or Qwen2-VL decoder layer on per-head factors, with z_K and z_V in the cache."""
    b, t, _ = hidden_states.shape
    turn = None
    fq, fk, fv = self.q_proj, self.k_proj, self.v_proj
    groups = fq.heads // fk.heads
    cos, sin = _rotary(self, position_embeddings)
    q = fq.rebuild(fq.latent(hidden_states))
    q = q * cos + _rotate_half(q) * sin
    zk, zv = fk.latent(hidden_states), fv.latent(hidden_states)
    before = zk
    if past_key_value is not None:
        zk, zv = past_key_value.update(zk[:, None], zv[:, None], self.layer_idx)
        zk, zv = zk[:, 0], zv[:, 0]
        turn = _rotary_history(past_key_value, self.layer_idx, cos, sin)
    total = zk.shape[1]
    mask = attention_mask[:, :, :, :total] if attention_mask is not None else None
    if t > 1:                                              # the prompt: nothing cached before it
        if total != before.shape[1]:
            raise NotImplementedError("several new tokens after a cached prefix")
        k, v = fk.rebuild(zk), fv.rebuild(zv)
        k = k * cos + _rotate_half(k) * sin
        if groups > 1:
            k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        out = out.transpose(1, 2).flatten(2)
    else:
        scores = fk.scores(q[:, :, 0] * (fq.d ** -0.5), zk, turn)
        if mask is not None:
            scores = scores + mask[:, 0, -1, None]
        w = torch.softmax(scores, dim=-1, dtype=torch.float32).to(zv.dtype)
        out = fv.rebuild_sum(w @ zv, groups).reshape(b, 1, -1)
    out = self.o_proj(out)
    qwen = type(self).__name__.startswith(("Qwen2VL", "Qwen2_5_VL"))
    return (out, None, past_key_value) if qwen else (out, None)


def unwrap(model: nn.Module) -> int:
    """Replace LSVD's pass-through activation-quantization wrappers (16 bits) by the layers they hold."""
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child).__name__ == "ActQuantWrapper":
                setattr(parent, name, child.module)
                n += 1
    return n


def install_low_rank(layers, cache: str) -> None:
    """Put HeadFactors in place of every SVDLinear of the decoder layers; cache: "latent" or "full"."""
    for layer in layers:
        attn = layer.self_attn
        for p in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(attn, p)
            if not isinstance(mod, HeadFactors):
                setattr(attn, p, HeadFactors.from_svd_linear(mod))
        if cache == "latent":
            attn.forward = types.MethodType(latent_attention, attn)
        else:
            attn.__dict__.pop("forward", None)


def parameter_counts(model: nn.Module, layers) -> dict:
    """Numbers stored by the model: all of it (vision encoder included), and its Q, K and V projections."""
    seen, total = set(), 0
    for prm in model.parameters():
        if id(prm) not in seen:
            seen.add(id(prm))
            total += prm.numel()
    qkv = padded = 0
    for layer in layers:
        for p in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(layer.self_attn, p)
            n = sum(x.numel() for x in mod.parameters())
            stored = mod.stored_values() if isinstance(mod, HeadFactors) else n
            qkv += stored
            padded += n - stored
    return {"total": total - padded, "qkv": qkv}


class _Clock:
    """A logits processor that records when each new token's logits are ready."""

    def __init__(self):
        self.start, self.times = None, []

    def begin(self, module, args, kwargs):             # forward pre-hook of the first decoder layer
        if self.start is None:
            _sync()
            self.start = time.perf_counter()

    def __call__(self, input_ids, scores):
        _sync()
        self.times.append(time.perf_counter())
        return scores


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _repeat(inputs: dict, b: int) -> dict:
    out = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.repeat(b, *([1] * (v.dim() - 1)))
        else:
            out[k] = v * b                             # LLaVA-1.5's list of image sizes
    return out


def cache_bytes(cache) -> tuple[int, int]:
    """Bytes held by a DynamicCache and its length in tokens."""
    n = sum(t.numel() * t.element_size() for t in list(cache.key_cache) + list(cache.value_cache))
    return n, int(cache.key_cache[0].shape[-2])


@torch.no_grad()
def timed_generate(model, family: str, layers, inputs: dict, new_tokens: int) -> dict:
    from transformers import LogitsProcessorList
    clock = _Clock()
    hook = layers[0].register_forward_pre_hook(clock.begin, with_kwargs=True)
    inp = dict(inputs)
    lead = (inp.pop("input_ids"),) if family == "llava15" else ()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        out = model.generate(*lead, **inp, do_sample=False, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                             use_cache=True, return_dict_in_generate=True,
                             logits_processor=LogitsProcessorList([clock]))
    finally:
        hook.remove()
    kv, length = cache_bytes(out.past_key_values)
    steps = [b - a for a, b in zip(clock.times, clock.times[1:])]
    return {"prefill_s": clock.times[0] - clock.start, "decode_s": statistics.mean(steps),
            "decode_median_s": statistics.median(steps), "kv_bytes": kv, "kv_tokens": length,
            "tokens": out.sequences[:, -new_tokens:].tolist(),
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}


def _summary(rows: list[dict], batch: int) -> dict:
    prompt = [r["kv_tokens"] - len(r["tokens"][0]) + 1 for r in rows]
    peaks = [r["peak_bytes"] for r in rows if r["peak_bytes"] is not None]
    return {"batch": batch, "prompts": len(rows), "prompt_tokens": statistics.mean(prompt),
            "prefill_ms": 1e3 * statistics.mean(r["prefill_s"] for r in rows),
            "decode_ms": 1e3 * statistics.mean(r["decode_s"] for r in rows),
            "decode_median_ms": 1e3 * statistics.median(r["decode_median_s"] for r in rows),
            "kv_bytes_per_token": statistics.mean(r["kv_bytes"] / r["kv_tokens"] for r in rows) / batch,
            "kv_mb": statistics.mean(r["kv_bytes"] for r in rows) / 2**20,
            "peak_gb": max(peaks) / 2**30 if peaks else None}


@torch.no_grad()
def check_exact(model, family: str, layers, messages, tokenizer, processor, device, steps: int = 8) -> dict:
    """The two caches in float32, where rounding does not hide a mistake: over the first steps of each prompt,
    the largest difference of the logits, their scale, and the prompts whose tokens agree. In 16 bits the two
    caches round differently, and forced continuations after a short answer are often near-ties."""
    from .bridge import prompt_inputs
    model.float()
    logits, tokens = {}, {}
    for mode in ("full", "latent"):
        install_low_rank(layers, mode)
        logits[mode], tokens[mode] = [], []
        for msg in messages:
            inp = prompt_inputs(family, msg, model, tokenizer, processor, device)
            lead = (inp.pop("input_ids"),) if family == "llava15" else ()
            out = model.generate(*lead, **inp, do_sample=False, max_new_tokens=steps, min_new_tokens=steps,
                                 use_cache=True, return_dict_in_generate=True, output_logits=True)
            logits[mode].append(torch.stack(out.logits).float().cpu())
            tokens[mode].append(out.sequences[0, -steps:].tolist())
    same = [a == b for a, b in zip(tokens["full"], tokens["latent"])]
    # later steps compare only while the inputs are the same
    diff = [float((a - b).abs().max()) for a, b, ok in zip(logits["full"], logits["latent"], same) if ok]
    first = [float((a[0] - b[0]).abs().max()) for a, b in zip(logits["full"], logits["latent"])]
    return {"dtype": "float32", "prompts": len(messages), "steps": steps, "same_tokens": sum(same),
            "max_logit_difference": max(diff) if diff else None, "max_first_step_difference": max(first),
            "logit_scale": float(max(a.abs().max() for a in logits["full"]))}


def run_bench(model, family: str, testenc, args, rest, run_dir: Path, n_prompts: int = 16, new_tokens: int = 64,
              batches=(1, 8), check: bool = False) -> dict:
    """Time a model LSVD has prepared (compressed or not) on the first questions of a benchmark; with check,
    compare the two caches in float32 instead (check_exact)."""
    from .bridge import prompt_inputs
    dataset = testenc[1] if isinstance(testenc, (tuple, list)) else testenc
    processor, tokenizer = rest[-1], (rest[0] if len(rest) > 1 else None)
    device = lsvd.module("utils.utils").get_dev()
    model = model.to(device).eval()
    layers = lsvd.module("utils.model_utils").get_layers(model)
    low_rank = type(layers[0].self_attn.q_proj).__name__ == "SVDLinear"
    result = {"family": family, "low_rank": low_rank, "unwrapped": unwrap(model), "new_tokens": new_tokens}
    messages = [dataset.build_prompt(dataset.data.iloc[i]) for i in range(n_prompts)]
    if check:
        result["check"] = check_exact(model, family, layers, messages, tokenizer, processor, device)
        (Path(run_dir) / "bench.json").write_text(json.dumps(result, indent=1))
        return result
    prompts = [prompt_inputs(family, m, model, tokenizer, processor, device) for m in messages]

    reference = [timed_generate(model, family, layers, p, 8)["tokens"] for p in prompts] if low_rank else None
    modes = ("full", "latent") if low_rank else ("uncompressed",)
    for mode in modes:
        if low_rank:
            install_low_rank(layers, mode)
        gc.collect()
        torch.cuda.empty_cache()
        entry = {"weight_bytes": sum(p.numel() * p.element_size() for p in {id(p): p for p in model.parameters()}.values())}
        if low_rank:                                   # the inference path gives the evaluated model's answers
            mine = [timed_generate(model, family, layers, p, 8)["tokens"] for p in prompts]
            entry["same_first_token"] = sum(a[0][0] == b[0][0] for a, b in zip(mine, reference))
            entry["same_8_tokens"] = sum(a == b for a, b in zip(mine, reference))
        timed_generate(model, family, layers, prompts[0], new_tokens)                       # warm-up
        for b in batches:
            use = prompts if b == 1 else prompts[: max(4, n_prompts // 4)]
            try:
                rows = [timed_generate(model, family, layers, _repeat(p, b), new_tokens) for p in use]
                entry[f"batch{b}"] = _summary(rows, b)
            except torch.cuda.OutOfMemoryError as e:
                entry[f"batch{b}"] = {"batch": b, "out_of_memory": str(e)[:200]}
            torch.cuda.empty_cache()
        result[mode] = entry
    result["parameters"] = parameter_counts(model, layers)
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    (Path(run_dir) / "bench.json").write_text(json.dumps(result, indent=1))
    return result
