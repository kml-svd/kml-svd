"""Held-out measurements (src/vlmcurv/fidelity.py) on a small random model, against their definitions."""

import json
import types

import pytest
import torch
from torch import nn

from vlmcurv import bridge, fidelity, kron

D, H, KV, M = 8, 4, 2, 32                        # head dimension, query heads, key-value heads, width


def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=M, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=H, num_key_value_heads=KV, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).float().eval()


HEADS = {"q_proj": H, "k_proj": KV, "v_proj": KV}


@pytest.fixture()
def setup(monkeypatch):
    """A model, its projections, truncated ones, sequences of 12 tokens (4 image, 4 prompt, 4 response)."""
    model = tiny()
    layers = model.model.layers
    dense = fidelity.projections(layers)
    low = []
    for row in dense:
        new = {}
        for p, mod in row.items():
            U, S, V = torch.linalg.svd(mod.weight.data, full_matrices=False)
            lin = nn.Linear(M, mod.weight.shape[0], bias=False)
            lin.weight.data = (U[:, :4] * S[:4]) @ V[:4]
            new[p] = lin
        low.append(new)
    gen = torch.Generator().manual_seed(1)
    seqs = [torch.randint(0, 50, (1, 12), generator=gen) for _ in range(5)]

    def inputs(family, msg, *rest, **kw):
        labels = msg.clone()
        labels[:, :8] = -100
        return {"input_ids": msg}, labels, {"input_ids": msg, "prompt_len": 8}

    monkeypatch.setattr(bridge, "train_inputs", inputs)
    monkeypatch.setattr(bridge, "token_types", lambda info, n: torch.tensor([0] * 4 + [1] * 4 + [2] * 4))
    return types.SimpleNamespace(model=model, layers=layers, dense=dense, low=low, seqs=seqs,
                                 where=("x", None, None, torch.device("cpu")))


def tokens(s):
    """Every token's input and output gradients, by plain hooks on the uncompressed model."""
    xs, gs, handles = {}, {}, []
    for i, layer in enumerate(s.layers):
        for p in fidelity.PROJS:
            m = getattr(layer.self_attn, p)
            handles.append(m.register_forward_hook(lambda mod, a, o, i=i, p=p: xs.setdefault((i, p), []).append(a[0][0].detach())))
            handles.append(m.register_full_backward_hook(lambda mod, a, o, i=i, p=p: gs.setdefault((i, p), []).append(o[0][0].detach())))
    w = s.layers[0].self_attn.q_proj.weight
    w.requires_grad_(True)
    for ids in s.seqs:
        labels = ids.clone()
        labels[:, :8] = -100
        with torch.enable_grad():
            s.model(input_ids=ids, labels=labels).loss.backward()
    for h in handles:
        h.remove()
    w.requires_grad_(False)
    w.grad = None
    return xs, gs


def test_divergence_reads_the_response(setup):
    s = setup
    fidelity.put(s.layers, s.low)
    out = fidelity.divergence(s.model, s.layers, s.dense, s.low, s.seqs, *s.where)
    assert out["tokens"] == [4] * 5 and s.layers[0].self_attn.q_proj is s.low[0]["q_proj"]
    kl = same = up = 0.0
    for ids in s.seqs:
        fidelity.put(s.layers, s.dense)
        p0 = torch.log_softmax(s.model(input_ids=ids).logits[0, 7:11], -1)
        fidelity.put(s.layers, s.low)
        p1 = torch.log_softmax(s.model(input_ids=ids).logits[0, 7:11], -1)
        kl += float((p0.exp() * (p0 - p1)).sum())
        same += int((p0.argmax(-1) == p1.argmax(-1)).sum())
        up += float((p0 - p1).gather(1, ids[0, 8:, None]).sum())
    assert out["summary"]["kl_per_token"] == pytest.approx(kl / 20, rel=1e-4) and kl > 0
    assert out["summary"]["same_token"] == same / 20
    assert out["summary"]["ce_increase_per_token"] == pytest.approx(up / 20, rel=1e-3)
    zero = fidelity.divergence(s.model, s.layers, s.dense, s.dense, s.seqs, *s.where)["summary"]
    assert zero["kl_per_token"] == 0 and zero["same_token"] == 1


@pytest.mark.parametrize("checkpoint", [False, True])
def test_second_order_loss_matches_its_definition(setup, checkpoint):
    s = setup
    xs, gs = tokens(s)
    acc = fidelity.second_order(s.model, s.layers, s.dense, s.low, s.seqs, *s.where, HEADS, D, checkpoint=checkpoint)
    kinds = torch.tensor([3] + [0] * 3 + [1] * 4 + [2] * 4)
    assert acc["n"].tolist() == [15, 20, 20, 5]
    for (i, p), x in xs.items():
        dW = (s.low[i][p].weight - s.dense[i][p].weight).view(HEADS[p], D, M)
        tok, seq = torch.zeros(4, HEADS[p]), torch.zeros(HEADS[p])
        for xn, gn in zip(x, gs[(i, p)]):
            c = torch.einsum("thd,hdm,tm->th", gn.view(-1, HEADS[p], D), dW, xn)
            tok.index_add_(0, kinds, c ** 2)
            seq += c.sum(0) ** 2
        assert torch.allclose(acc[(i, p, "tok")].float(), tok, rtol=1e-3)
        assert torch.allclose(acc[(i, p, "seq")].float(), seq, rtol=1e-3)
        y = torch.stack(x) @ s.dense[i][p].weight.T
        assert float(acc[(i, p, "ref")].sum()) == pytest.approx(float((y ** 2).sum()), rel=1e-4)
    assert s.layers[1].self_attn.k_proj is s.low[1]["k_proj"]
    assert all(not prm.requires_grad for prm in s.model.parameters())


def with_factors(s, xs, gs, X, G):
    """What LSVD leaves on each projection: L_X, U_G, and its SVD of U_G W L_X."""
    for (i, p) in xs:
        m = s.dense[i][p]
        m.scaling_diag_matrixS = kron.cholesky_lower(X[(i, p)])[0]
        U = kron.cholesky_upper(G[(i, p)])[0]
        m.output_grad_scaling_matrix = U.float()
        u, sv, vt = torch.linalg.svd(U @ m.weight.view(HEADS[p], D, M).double() @ m.scaling_diag_matrixS)
        m.svd_info = {"U": u, "S": sv, "V": vt[:, :D].transpose(1, 2), "output_grad_scaling_matrix_inv": torch.linalg.inv(U)}


def test_component_curvature_and_prediction(setup):
    s = setup
    xs, gs = tokens(s)
    X, G = {}, {}
    for (i, p), x in xs.items():
        x, g = torch.cat(x).double(), torch.cat(gs[(i, p)]).double().view(-1, HEADS[p], D)
        X[(i, p)] = x.T @ x + 1e-3 * torch.eye(M, dtype=torch.float64)
        G[(i, p)] = torch.einsum("thd,the->hde", g, g) + 1e-9 * torch.eye(D, dtype=torch.float64)
    with_factors(s, xs, gs, X, G)
    acc = fidelity.second_order(s.model, s.layers, s.dense, s.low, s.seqs, *s.where, HEADS, D, components=(0, 2))
    assert (1, "q_proj", "comp_tok") not in acc
    for (i, p) in [(0, "q_proj"), (2, "v_proj")]:
        m = s.dense[i][p]
        A, B, S = (v.double() for v in fidelity.component_directions(m, "cpu"))
        a, b = A[:, 1 * D + 3], B[1][:, 3]                              # head 1, component 3
        assert float(a @ X[(i, p)] @ a) == pytest.approx(1, rel=1e-6) and float(b @ G[(i, p)][1] @ b) == pytest.approx(1, rel=1e-4)
        rebuilt = sum(S[1, k] * torch.outer(B[1][:, k], A[:, D + k]) for k in range(D))
        assert torch.allclose(rebuilt.float(), m.weight.view(HEADS[p], D, M)[1], atol=1e-4)
        tok = seq = 0.0
        for xn, gn in zip(xs[(i, p)], gs[(i, p)]):
            q = (xn.double() @ a) * (gn.view(-1, HEADS[p], D)[:, 1].double() @ b)
            tok, seq = tok + float((q ** 2).sum()), seq + float(q.sum()) ** 2
        assert float(acc[(i, p, "comp_tok")][1, 3]) == pytest.approx(tok, rel=1e-3)
        assert float(acc[(i, p, "comp_seq")][1, 3]) == pytest.approx(seq, rel=2e-3)
    g = torch.cat(gs[(2, "v_proj")]).double().view(-1, KV, D)
    lev = torch.einsum("thd,hde,the->h", g, torch.linalg.inv(G[(2, "v_proj")]), g)
    assert torch.allclose(acc[(2, "v_proj", "lev")].sum(0), lev, rtol=1e-3)            # H numbers near the rank d
    pred = fidelity.predicted(s.layers, s.dense, s.low, HEADS, D)
    dW = fidelity.weight_error(s.dense[1]["k_proj"], s.low[1]["k_proj"], KV, D).double()
    direct = torch.einsum("hab,hbm,mn,han->h", G[(1, "k_proj")], dW, X[(1, "k_proj")], dW)
    assert torch.allclose(pred[(1, "k_proj", "pred")], direct, rtol=1e-3)
    assert float(pred[(1, "q_proj", "trX")]) == pytest.approx(float(torch.trace(X[(1, "q_proj")])), rel=1e-4)


def test_the_truncation_alone_and_the_mean_ratio_of_every_direction(setup):
    """With the compressed weights in full precision, the loss followed through the discarded components is that of the
    deployed weights; dir_in and dir_out are the sums of the components' curvature over a basis of the other side."""
    s = setup
    xs, gs = tokens(s)
    X, G = {}, {}
    for (i, p), x in xs.items():
        x, g = torch.cat(xs[(i, "q_proj")]).double(), torch.cat(gs[(i, p)]).double().view(-1, HEADS[p], D)
        X[(i, p)] = x.T @ x + 1e-3 * torch.eye(M, dtype=torch.float64)
        G[(i, p)] = torch.einsum("thd,the->hde", g, g) + 1e-9 * torch.eye(D, dtype=torch.float64)
    with_factors(s, xs, gs, X, G)
    gen = torch.Generator().manual_seed(7)
    for (i, p) in xs:
        A, B, S = fidelity.component_directions(s.dense[i][p], "cpu")
        kept = [sorted(torch.randperm(D, generator=gen)[:3].tolist()) for _ in range(HEADS[p])]
        W = torch.cat([sum(S[h, k] * torch.outer(B[h][:, k], A[:, h * D + k]) for k in kept[h]) for h in range(HEADS[p])])
        s.low[i][p].weight.data, s.low[i][p].kept = W, kept
        assert fidelity.kept_mask(s.low[i][p], HEADS[p], D).sum(1).tolist() == [3] * HEADS[p]
    acc = fidelity.second_order(s.model, s.layers, s.dense, s.low, s.seqs, *s.where, HEADS, D, components=range(3))
    for (i, p) in xs:
        for what in ("tok", "seq", "err"):
            assert torch.allclose(acc[(i, p, "exact_" + what)], acc[(i, p, what)], rtol=5e-3), what
        A, B, _ = (v.double() for v in fidelity.component_directions(s.dense[i][p], "cpu"))
        x, g = torch.cat(xs[(i, p)]).double(), torch.cat(gs[(i, p)]).double().view(-1, HEADS[p], D)
        z = (x @ A).view(-1, HEADS[p], D)
        gb = torch.einsum("thd,hdk->thk", g, B)                           # B's columns are a basis orthonormal for G
        assert torch.allclose(acc[(i, p, "dir_in")], torch.einsum("thi,thj->hi", z ** 2, gb ** 2), rtol=1e-3)
        basis = torch.linalg.inv(torch.linalg.cholesky(X[(i, p)])).T      # and one of the inputs, for X
        assert torch.allclose(acc[(i, p, "dir_out")], torch.einsum("thi,tj->hi", gb ** 2, (x @ basis) ** 2), rtol=1e-3)
        whole = sum(torch.einsum("thi,thj->hij", z[12 * n: 12 * n + 12], gb[12 * n: 12 * n + 12]) ** 2 for n in range(5))
        assert torch.allclose(acc[(i, p, "dir_in_seq")], whole.sum(-1), rtol=1e-3)                  # sequences of 12 tokens


def test_natural_scale_is_each_criterions_own_optimum():
    """On random tokens, c X (x) G with c = natural_scale() minimizes the criterion over the scale of the product."""
    gen = torch.Generator().manual_seed(3)
    T, m, d = 400, 6, 4
    x = torch.randn(T, m, generator=gen, dtype=torch.float64) @ torch.randn(m, m, generator=gen, dtype=torch.float64)
    g = torch.randn(T, d, generator=gen, dtype=torch.float64) * torch.rand(T, 1, generator=gen, dtype=torch.float64)
    F = torch.einsum("ta,tb,tc,td->abcd", x, g, x, g).reshape(m * d, m * d)
    X, G = x.T @ x, g.T @ g
    for _ in range(60):                                              # Frobenius: the references at unit trace
        Xh, Gh = kron.unit_trace(X), kron.unit_trace(G)
        X, G = kron.weighted_input_cov(x, kron.token_weights_from_inputs(g, Gh)), kron.weighted_input_cov(g, kron.token_weights_from_inputs(x, Xh))
    P = torch.kron(X, G)
    best = float((F * P).sum() / (P * P).sum())
    assert fidelity.natural_scale("nkp", float(torch.trace(X)), float((X * X).sum()), m, T) == pytest.approx(best, rel=1e-6)
    X, G = x.T @ x, g.T @ g
    assert fidelity.natural_scale("kfac", 1.0, 1.0, m, T) == 1 / T
    for _ in range(60):                                              # KL: the inverses as references
        Xi, Gi = torch.linalg.inv(kron.unit_trace(X)), torch.linalg.inv(kron.unit_trace(G))
        X, G = kron.weighted_input_cov(x, kron.token_weights_from_inputs(g, Gi)), kron.weighted_input_cov(g, kron.token_weights_from_inputs(x, Xi))
    P = torch.kron(X, G)
    best = float(torch.trace(torch.linalg.solve(P, F))) / (m * d)     # argmin over c of tr(F / cP) + md log c
    assert fidelity.natural_scale("kl", float(torch.trace(X)), 0.0, m, T) == pytest.approx(best, rel=1e-6)


def test_heldout_problems_are_never_calibration_problems():
    problems = [[{"type": "image", "value": f"{i}.png"}, {"type": "text", "value": "q"}] for i in range(3000)]

    def loaders(name, nsamples, seed, **kw):
        import random
        rng = random.Random(seed)
        return [problems[rng.randrange(3000)] for _ in range(nsamples)], None

    args = types.SimpleNamespace(cal_dataset="ScienceQA_Train", model="m")
    held = fidelity.heldout_scienceqa(loaders, args, 2048, 40)
    used = {m[0]["value"] for s in range(5) for m in loaders("x", 1024, s)[0]}
    names = [m[0]["value"] for m in held]
    assert len(set(names)) == 40 and not used & set(names)
    assert json.dumps(held) == json.dumps(fidelity.heldout_scienceqa(loaders, args, 2048, 40))


def test_trace_finds_the_weights_behind_a_divergence(setup, monkeypatch):
    """An error in one head alone is traced to that head, and giving it its weights back cures every text."""
    from vlmcurv import trace
    s = setup
    d = s.model.config.hidden_size // s.model.config.num_attention_heads
    low = [{p: nn.Linear(M, m.weight.shape[0], bias=False) for p, m in row.items()} for row in s.dense]
    for a, b in zip(low, s.dense):
        for p in a:
            a[p].weight.data = b[p].weight.data.clone()
    low[1]["v_proj"].weight.data[d:2 * d] += 3.0                                              # the second head of layer 1
    fidelity.put(s.layers, low)
    mods = {"utils.utils": types.SimpleNamespace(get_dev=lambda: torch.device("cpu")),
            "utils.model_utils": types.SimpleNamespace(get_layers=lambda m: s.layers)}
    monkeypatch.setattr(trace.lsvd, "module", mods.__getitem__)
    monkeypatch.setattr(trace, "heldout_scienceqa", lambda *a: s.seqs)
    monkeypatch.setattr(trace, "long_answers", lambda *a: s.seqs)
    s.model.seqlen = 12
    out = trace.run_trace(s.model, "x", None, [None], s.dense, None, "", "", n_pick=2, threshold=1e-4)
    assert out["tokens"] == 20 and len(out["texts"]) == 2 and out["their_share"] > 0.9
    for rec in out["texts"]:
        assert (rec["layer"], rec["projection"], rec["heads"]) == (1, "v_proj", [1]) and rec["divergence"] > 0
        assert rec["without_layer"][1] < 1e-6 and rec["only_layer"][0] < 1e-6
        assert rec["only_layer"][1] == pytest.approx(rec["divergence"], rel=1e-3)
        assert rec["without_head"][1] < 1e-3 * rec["divergence"]
        assert rec["without_head"][0] == pytest.approx(rec["divergence"], rel=1e-3)
    assert out["heads"] == ["1.v_proj.1"] and out["sqa"]["kl_per_token"] < 1e-6 and out["coco"]["same_token"] == 1
    given = trace.run_trace(s.model, "x", None, [None], s.dense, None, "", "", restore=["1.v_proj.0"])
    assert "texts" not in given and given["sqa"]["kl_per_token"] > 1e-4                       # the wrong head cures nothing


def test_attention_to_the_first_token_is_the_models_own():
    """trace.first_token recomputes a head's attention from the layer's projections and rotary embedding."""
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    from vlmcurv import trace
    torch.manual_seed(0)
    cfg = Qwen2VLConfig(vocab_size=200, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
                        max_position_embeddings=512, attn_implementation="eager", vision_start_token_id=190,
                        vision_end_token_id=191, vision_token_id=192, image_token_id=193, video_token_id=194,
                        vision_config=dict(depth=1, embed_dim=32, num_heads=2, hidden_size=64))
    model = Qwen2VLForConditionalGeneration(cfg).eval()
    layers = model.model.layers if hasattr(model.model, "layers") else model.model.language_model.layers
    ids, pos = torch.randint(0, 150, (1, 14)), torch.arange(5, 13)
    far = torch.tensor([True, False, True, False, False, True, False, False])
    with torch.no_grad():
        ref = model(input_ids=ids, output_attentions=True, use_cache=False).attentions[1][0]
        got = trace.first_token(model, layers[1], {"input_ids": ids}, [0, 3], pos, far)
    for n, h in enumerate((0, 3)):
        assert got["diverging"][n] == pytest.approx(float(ref[h, pos[far], 0].median()), rel=1e-3)
    assert got["value"][0] > 0
