"""The inference path of vlmcurv.bench: per-head factors with low-rank activations in the key-value cache."""

import copy

import pytest
import torch
from torch import nn

from vlmcurv import bench


def _fake_svd(rng, heads, d, m, bias=None, r_max=None):
    """What LSVD leaves in place of a projection: per-head up factors and one stacked down factor."""
    ranks = torch.randint(1, (r_max or d) + 1, (heads,), generator=rng).tolist()
    svd = nn.Module()
    svd.ALinear = nn.ParameterList([nn.Parameter(torch.randn(d, r, generator=rng) / d ** 0.5) for r in ranks])
    svd.BLinear = nn.Linear(m, sum(ranks), bias=False)
    svd.BLinear.weight.data = torch.randn(sum(ranks), m, generator=rng) / m ** 0.5
    svd.bias = None if bias is None else nn.Parameter(bias.clone())
    return svd, ranks


def _dense(svd, ranks):
    """The same projection as one dense weight."""
    parts = svd.BLinear.weight.split(ranks, 0)
    return torch.cat([a @ b for a, b in zip(svd.ALinear, parts)], 0)


def test_head_factors_reproduce_the_dense_projection():
    rng = torch.Generator().manual_seed(0)
    svd, ranks = _fake_svd(rng, 4, 8, 32, bias=torch.randn(32, generator=rng))
    f = bench.HeadFactors.from_svd_linear(svd)
    x = torch.randn(2, 5, 32, generator=rng)
    want = x @ _dense(svd, ranks).T + svd.bias
    assert torch.allclose(f(x), want, atol=1e-5)
    assert f.stored_values() == sum(ranks) * (32 + 8) + 32
    # weights that add up to one, over the cached tokens, for two query heads per value head
    w = torch.softmax(torch.randn(2, 8, 5, generator=rng), -1)
    v = f.rebuild(f.latent(x)).repeat_interleave(2, 1)                         # (b, 8, t, d)
    assert torch.allclose(f.rebuild_sum(w @ f.latent(x), 2), (w[:, :, None] @ v)[:, :, 0], atol=1e-5)


def _compress(model, layers, seed=0):
    """Factors in one copy (through HeadFactors), the equal dense weights in the other."""
    rng = torch.Generator().manual_seed(seed)
    dense = copy.deepcopy(model)
    for layer, ref in zip(layers(model), layers(dense)):
        for p in ("q_proj", "k_proj", "v_proj"):
            lin = getattr(layer.self_attn, p)
            d = layer.self_attn.head_dim
            bias = None if lin.bias is None else lin.bias.data
            svd, ranks = _fake_svd(rng, lin.out_features // d, d, lin.in_features, bias)
            getattr(ref.self_attn, p).weight.data = _dense(svd, ranks).detach().clone()
            setattr(layer.self_attn, p, svd)
    return model, dense, layers


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=61, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(cfg).float().eval(), lambda m: m.model.layers


def _tiny_qwen():
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2VLConfig(vocab_size=61, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}, bos_token_id=1, eos_token_id=2,
                        vision_start_token_id=57, vision_end_token_id=58, image_token_id=59, video_token_id=60,
                        vision_config={"depth": 1, "embed_dim": 16, "hidden_size": 32, "num_heads": 2})
    return Qwen2VLForConditionalGeneration(cfg).float().eval(), lambda m: m.model.language_model.layers


@pytest.mark.parametrize("tiny", [_tiny_llama, _tiny_qwen])
def test_latent_cache_generates_what_the_dense_model_generates(tiny):
    model, dense, layers = _compress(*tiny())
    ids = torch.randint(3, 57, (2, 9), generator=torch.Generator().manual_seed(1))
    kw = dict(attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12, min_new_tokens=12,
              return_dict_in_generate=True, output_logits=True, pad_token_id=0)
    ref = dense.generate(ids, **kw)
    full = {}
    for cache in ("full", "latent"):
        bench.install_low_rank(layers(model), cache)
        out = model.generate(ids, **kw)
        assert torch.equal(out.sequences, ref.sequences)
        assert torch.allclose(torch.stack(out.logits), torch.stack(ref.logits), atol=1e-4)
        full[cache] = bench.cache_bytes(out.past_key_values)
    d, k = layers(model)[0].self_attn.head_dim, 4                              # bytes per float32
    n = full["full"][1]
    assert full["full"] == (2 * n * k * 3 * 2 * 2 * d, n)                      # batch, tokens, layers, K and V, 2 heads
    ranks = sum(getattr(la.self_attn, p).rank for la in layers(model) for p in ("k_proj", "v_proj"))
    assert full["latent"] == (2 * n * k * ranks, n)


def test_timed_generate_counts_steps_and_parameters():
    model, dense, layers = _compress(*_tiny_llama())
    bench.install_low_rank(layers(model), "latent")
    ids = torch.randint(3, 60, (1, 9))
    r = bench.timed_generate(model, "llavanext", layers(model), {"input_ids": ids}, 6)
    assert len(r["tokens"][0]) == 6 and r["kv_tokens"] == 9 + 5 and r["prefill_s"] > 0 and r["decode_s"] > 0
    assert bench._summary([r], 1)["prompt_tokens"] == 9
    c = bench.parameter_counts(model, layers(model))
    want = sum(getattr(la.self_attn, p).stored_values() for la in layers(model) for p in ("q_proj", "k_proj", "v_proj"))
    other = sum(p.numel() for n, p in dense.named_parameters() if not any(x in n for x in ("q_proj", "k_proj", "v_proj")))
    assert c == {"total": want + other, "qkv": want}


def test_unwrap_restores_the_layers():
    class ActQuantWrapper(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
    net = nn.Sequential(ActQuantWrapper(nn.Linear(3, 3)), nn.ReLU())
    net.inner = nn.Module()
    net.inner.proj = ActQuantWrapper(nn.Linear(2, 2))
    assert bench.unwrap(net) == 2
    assert isinstance(net[0], nn.Linear) and isinstance(net.inner.proj, nn.Linear)
