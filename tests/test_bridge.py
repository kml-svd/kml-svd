"""Model-free parts of the bridge into LSVD (src/vlmcurv/bridge.py)."""

import os

import pytest
import torch

from vlmcurv import bridge


def test_common_prefix():
    a = torch.tensor([1, 2, 3, 4])
    assert bridge._common_prefix(a, torch.tensor([1, 2, 3, 4, 5, 6])) == 4
    assert bridge._common_prefix(a, torch.tensor([1, 2, 9, 4, 5])) == 2   # a merged boundary token
    assert bridge._common_prefix(a, torch.tensor([7])) == 0


def test_token_types_hugging_face_layout():
    # image tokens already expanded in input_ids (id 9), prompt of 6 tokens, response after
    ids = torch.tensor([[1, 9, 9, 9, 2, 3, 4, 5]])
    info = {"input_ids": ids, "prompt_len": 6, "image_token_id": 9}
    assert bridge.token_types(info, 8).tolist() == [1, 0, 0, 0, 1, 1, 2, 2]


def test_token_types_llava15_placeholder_expanded():
    # one placeholder (-200) at index 2 expands to 4 image positions inside the model
    ids = torch.tensor([[1, 2, -200, 3, 4, 5]])
    info = {"input_ids": ids, "prompt_len": 4, "image_index": -200}
    types = bridge.token_types(info, 6 - 1 + 4)
    assert types.tolist() == [1, 1, 0, 0, 0, 0, 1, 2, 2]


def test_a_calibration_on_coco_leaves_the_heldout_images_out(tmp_path):
    from vlmcurv import fidelity
    img = tmp_path / "coco_test2017" / "images"
    img.mkdir(parents=True)
    for i in range(400):
        (img / f"{i:03d}.jpg").touch()
    held = fidelity.heldout_images(str(tmp_path))
    drawn = {os.path.basename(m[0]["value"]) for m in bridge.generic_messages(str(tmp_path), 256, 0, held)}
    assert len(held) == 128 and len(drawn) == 256 and not held & drawn
    assert bridge.generic_messages(str(tmp_path), 20, 0) == bridge.generic_messages(str(tmp_path), 20, 0, frozenset())


def test_calibration_sets(tmp_path):
    """Each set has the right problems, and the model answers where there is no reference answer, and only there."""
    import types

    from vlmcurv import fidelity
    images = tmp_path / "coco_test2017" / "images"
    images.mkdir(parents=True)
    for i in range(400):
        (images / f"{i:012d}.jpg").touch()
    args = types.SimpleNamespace(cal_dataset="ScienceQA_TRAIN", nsamples=256, seed=1, model="m")
    problem = lambda i: [{"type": "text", "value": f"problem {i}"}, {"type": "textanw", "value": "reference"}]     # noqa: E731
    loaders = lambda name, nsamples, **kw: ([problem(i) for i in range(nsamples)], None)                          # noqa: E731
    asked = []

    def respond(messages, name):
        asked.append((name, len(messages)))
        return [m[:-1] + [{"type": "textanw", "value": "own"}] for m in messages]

    def draw(**kw):
        asked.clear()
        cfg = bridge.MethodConfig(factors="skl", targets="model", data_root=str(tmp_path), **kw)
        got = bridge.calibration_messages(cfg, args, 2048, loaders, respond)
        assert len(got) == 256
        return [m[-1]["value"] for m in got], list(asked), got

    assert draw() == (["reference"] * 256, [], loaders("", 256)[0])
    assert draw(trajectory="self")[:2] == (["own"] * 256, [("sqa", 256)])
    held = fidelity.heldout_images(str(tmp_path))
    answers, by, got = draw(calib_set="coco", trajectory="self")
    assert (answers, by) == (["own"] * 256, [("coco", 256)]) and not {os.path.basename(m[0]["value"]) for m in got} & held
    answers, by, got = draw(calib_set="mixed")
    assert (answers, by) == (["reference"] * 128 + ["own"] * 128, [("coco", 128)])
    assert not {os.path.basename(m[0]["value"]) for m in got[128:]} & held
    names = {bridge.MethodConfig(factors="skl", targets="model", calib_set=c).namespace() for c in ("sqa", "coco", "mixed")}
    assert len(names) == 3


def test_generic_messages_are_seeded(tmp_path):
    img = tmp_path / "coco_test2017" / "images"
    img.mkdir(parents=True)
    for i in range(20):
        (img / f"{i:03d}.jpg").write_bytes(b"x")
    a = bridge.generic_messages(str(tmp_path), 5, seed=3)
    b = bridge.generic_messages(str(tmp_path), 5, seed=3)
    c = bridge.generic_messages(str(tmp_path), 5, seed=4)
    assert a == b and a != c
    assert len({m[0]["value"] for m in a}) == 5                      # no image twice
    assert all(m[1]["value"] in bridge.GENERIC_INSTRUCTIONS and m[2] == {"type": "textanw", "value": ""} for m in a)


def test_namespaces():
    assert bridge.MethodConfig().released() and bridge.MethodConfig().namespace() == "lsvd"
    assert not bridge.MethodConfig(factors="kfac").released()
    m = bridge.MethodConfig(factors="nkp", targets="model", trajectory="self")
    assert m.aligned and m.namespace() == "vc-nkp2-tmodel-rself-sqa-aligned"
    assert bridge.MethodConfig(factors="kfac").namespace() != bridge.MethodConfig(factors="nkp").namespace()
    assert bridge.MethodConfig(factors="kl", precise=True).namespace() == "vc-kl2-tdata-rreference-sqa-aligned-f64"
    with pytest.raises(ValueError):
        bridge.MethodConfig(factors="skl", precise=True)               # only the token-level sums have the option


@pytest.mark.parametrize("factors", ["kfac", "kl"])
def test_precise_passes_give_the_same_factors(factors, monkeypatch):
    """Sums in float64 change nothing but the rounding: two passes on a small language model agree with the plain ones."""
    import types

    from vlmcurv import kron
    model = _tiny_llama()
    ids = [torch.randint(0, 50, (1, 12)) for _ in range(kron.BLOCK + 2)]
    monkeypatch.setattr(bridge, "train_inputs", lambda f, msg, *a, **k: (
        {"input_ids": msg}, msg.clone(), {"input_ids": msg, "prompt_len": 4, "image_token_id": -1}))
    monkeypatch.setattr(bridge.lsvd, "module", lambda name: types.SimpleNamespace(get_layers=lambda m: m.model.layers))
    got = []
    for precise in (False, True):
        cfg = bridge.MethodConfig(factors=factors, precise=precise)
        X_ref = G_ref = None
        for _ in range(1 if factors == "kfac" else 2):
            out = bridge._run_pass(model, ids, "smolvlm", None, None, None, cfg, X_ref, G_ref)
            X_ref, G_ref = bridge._whiten_all(out["X"], out["G"])
        got.append(out)
    for a, b in zip(got[0]["X"], got[1]["X"]):
        assert b.dtype == torch.float64 and torch.allclose(a.double(), b, rtol=1e-3, atol=1e-5 * float(b.abs().max()))
    for a, b in zip(got[0]["G"], got[1]["G"]):
        for p in a:
            assert torch.allclose(a[p].double(), b[p], rtol=1e-3, atol=1e-4 * float(b[p].abs().max()))


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg).float().eval()


def _hooked_pass(model, ids, wrap):
    """Forward and backward with hooks like the collector's: inputs of q_proj, output grads of q/k/v."""
    layers = model.model.layers
    xs, gs, handles = {}, {}, []
    for i, layer in enumerate(layers):
        handles.append(layer.self_attn.q_proj.register_forward_hook(
            lambda mod, inp, out, i=i: xs.setdefault(i, []).append(inp[0].detach().clone())))
        for p in ("q_proj", "k_proj", "v_proj"):
            handles.append(getattr(layer.self_attn, p).register_full_backward_hook(
                lambda mod, gin, gout, i=i, p=p: gs.setdefault((i, p), []).append(gout[0].detach().clone())))
    w = layers[0].self_attn.q_proj.weight
    w.requires_grad_(True)
    ctx = bridge.checkpointed(layers) if wrap else torch.enable_grad()
    with ctx, torch.enable_grad():
        out = model(input_ids=ids, labels=ids, use_cache=True)
        out.loss.backward()
    for h in handles:
        h.remove()
    w.requires_grad_(False)
    w.grad = None
    return xs, gs, float(out.loss)


def test_checkpointed_layers_give_the_same_hooked_statistics():
    """Checkpointing changes neither the loss nor the captured gradients; forward hooks
    fire again in the recomputation, on the same inputs; the layers are restored after."""
    model = _tiny_llama()
    for prm in model.parameters():
        prm.requires_grad_(False)
    ids = torch.randint(0, 50, (1, 12))
    xs0, gs0, loss0 = _hooked_pass(model, ids, wrap=False)
    xs1, gs1, loss1 = _hooked_pass(model, ids, wrap=True)
    assert abs(loss0 - loss1) < 1e-6
    assert set(gs0) == set(gs1) and all(len(v) == 1 for v in gs1.values())   # backward hooks once
    for k in gs0:
        assert torch.allclose(gs0[k][0], gs1[k][0], atol=1e-6)
    for i in xs0:
        assert len(xs0[i]) == 1 and len(xs1[i]) == 2                           # recomputed forward
        assert all(torch.allclose(xs0[i][0], x, atol=1e-6) for x in xs1[i])
    assert all("forward" not in layer.__dict__ for layer in model.model.layers)


def test_checkpointed_qwen2vl_layers_give_the_same_gradients():
    """Qwen2-VL's decoder loop indexes the cache in each layer's output: checkpointing must keep a place for it."""
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2VLConfig(vocab_size=61, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}, bos_token_id=1, eos_token_id=2,
                        vision_start_token_id=57, vision_end_token_id=58, image_token_id=59, video_token_id=60,
                        vision_config={"depth": 1, "embed_dim": 16, "hidden_size": 32, "num_heads": 2})
    model = Qwen2VLForConditionalGeneration(cfg).float().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = model.model.language_model.layers
    ids = torch.randint(3, 57, (1, 10), generator=torch.Generator().manual_seed(1))
    w, grads = layers[0].self_attn.q_proj.weight, []
    w.requires_grad_(True)
    for ctx in (torch.enable_grad(), bridge.checkpointed(layers)):
        with ctx, torch.enable_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss.backward()
        grads.append(w.grad.clone())
        w.grad = None
    assert grads[0].abs().sum() > 0 and torch.allclose(grads[0], grads[1], atol=1e-6)


def test_checkpointed_layers_leave_no_grad_calls_alone():
    """Under no_grad (generation), the wrapped layers run as before, cache included."""
    model = _tiny_llama()
    ids = torch.randint(0, 50, (1, 6))
    with torch.no_grad():
        ref = model.generate(ids, max_new_tokens=4, do_sample=False)
        with bridge.checkpointed(model.model.layers):
            out = model.generate(ids, max_new_tokens=4, do_sample=False)
    assert torch.equal(ref, out)


def test_shrink_config():
    import pytest
    with pytest.raises(ValueError):
        bridge.MethodConfig(factors="kfac", shrink="lw")
    cfg = bridge.MethodConfig(factors="nkp", shrink="lw", checkpoint=True)
    assert cfg.namespace() == "vc-nkp2-tdata-rreference-sqa-aligned-shlw"
    assert bridge.MethodConfig(factors="kl").namespace() == "vc-kl2-tdata-rreference-sqa-aligned"
    assert bridge.MethodConfig(checkpoint=True).released()


def _collector_pass(model, ids, X_ref, G_ref, seq, diagnostics=True, track=True, whiten=False):
    layers = model.model.layers
    col = bridge._Collector(layers, 4, 2, 8, X_ref, G_ref, diagnostics, seq=seq, track=track, whiten=whiten)
    ws = [getattr(layers[0].self_attn, p).weight for p in ("q_proj", "k_proj", "v_proj")]   # as _run_pass
    for w in ws:
        w.requires_grad_(True)
    col.register()
    try:
        for row in ids:
            col.types = torch.tensor([0] * 6 + [1] * 3 + [2] * 3)       # image, prompt, response
            with torch.enable_grad():
                out = model(input_ids=row[None], labels=row[None])
                out.loss.backward()
            for w in ws:
                w.grad = None
    finally:
        col.remove()
        for w in ws:
            w.requires_grad_(False)
    return col


def test_collector_passes_record_variance_and_reweighting():
    """K-FAC pass, then token- and sequence-level reweighted passes, with diagnostics:
    every layer gets its factors, their sampling variances, and the reweighting shares."""
    model = _tiny_llama()
    for prm in model.parameters():
        prm.requires_grad_(False)
    ids = torch.randint(0, 50, (5, 12))
    col0 = _collector_pass(model, ids, None, None, seq=False)
    X0 = [a.X for a in col0.acc]
    G0 = [dict(a.G) for a in col0.acc]
    for a in col0.acc:
        v = a.variance()
        assert a.n == 5 and v["X"] is not None and v["X"] >= 0 and set(v["G"]) == {"q_proj", "k_proj", "v_proj"}
    for seq in (False, True):
        col = _collector_pass(model, ids, X0, G0, seq=seq)
        for a, d in zip(col.acc, col.diag):
            assert a.n == 5 and a.X.shape == (32, 32) and a.G["k_proj"].shape == (2, 8, 8)
            assert a.variance()["X"] is not None
            keys = [k for k in d if k.startswith("wx2.") and k != "wx2.pos0"]
            assert 0 < d["x2.pos0"] < sum(d[f"x2.{m}"] for m in range(3))
            if not seq:                                      # the first token belongs to its type (image here)
                assert 0 < d["wx2.pos0"] <= d["wx2.0"] and abs(sum(d[f"w.type.{m}"] for m in range(3)) / d["w.sum"] - 1) < 1e-5
            assert len(keys) == (6 if seq else 3) and sum(d[k] for k in keys) > 0
            assert all(f"q_proj.seq.{b}" in d for b in ("00", "01", "02", "11", "12", "22"))
    col = _collector_pass(model, ids, X0, G0, seq=False, diagnostics=False, track=False)
    assert col.diag is None and col.acc[0].variance()["X"] is None
    # KL-nearest factors: whitening references, leverage weights, token and sequence level
    from vlmcurv import kron
    Wx = [kron.whitening(x) for x in X0]
    Wg = [{p: kron.whitening(g) for p, g in gi.items()} for gi in G0]
    for seq in (False, True):
        col = _collector_pass(model, ids, Wx, Wg, seq=seq, whiten=True)
        for a, d in zip(col.acc, col.diag):
            assert torch.isfinite(a.X).all() and all(torch.isfinite(g).all() for g in a.G.values())
            if not seq:
                assert d["w.top1"] <= d["w.sum"] and sum(d[f"w.top1_type.{m}"] for m in range(3)
                                                          if f"w.top1_type.{m}" in d) == 5


def test_monitor_gives_the_kl_objective_and_the_sample_weights(tmp_path):
    """The monitor's terms equal the objective computed from every token's gradient g x^T; each
    half-update lowers it; the effective number of samples follows the samples' total weights."""
    import json
    import math
    import sys
    sys.path.insert(0, str(bridge.lsvd.ROOT / "scripts"))
    import analyze_monitor as A
    from vlmcurv import kron

    model = _tiny_llama()
    for prm in model.parameters():
        prm.requires_grad_(False)
    ids = torch.randint(0, 50, (8, 12), generator=torch.Generator().manual_seed(2))
    layers, m, d = model.model.layers, 32, 8

    def run(X_ref, G_ref):
        col = bridge._Collector(layers, 4, 2, d, X_ref, G_ref, False, whiten=True, monitor=True)
        w = layers[0].self_attn.q_proj.weight
        xs, gs = {i: [] for i in range(3)}, {}
        hs = []
        for i, layer in enumerate(layers):
            hs.append(layer.self_attn.q_proj.register_forward_hook(
                lambda mod, inp, out, i=i: xs[i].append(inp[0][0].detach())))
            for p in ("q_proj", "k_proj", "v_proj"):
                hs.append(getattr(layer.self_attn, p).register_full_backward_hook(
                    lambda mod, gi, go, i=i, p=p: gs.setdefault((i, p), []).append(go[0][0].detach())))
        ws = [getattr(layers[0].self_attn, p).weight for p in ("q_proj", "k_proj", "v_proj")]
        for w in ws:
            w.requires_grad_(True)
        col.register()
        for row in ids:
            with torch.enable_grad():
                model(input_ids=row[None], labels=row[None]).loss.backward()
        col.remove()
        for h in hs:
            h.remove()
        for w in ws:
            w.requires_grad_(False)
            w.grad = None
        x = {i: torch.cat(v).double() for i, v in xs.items()}
        g = {k: torch.cat(v).double().view(-1, col.heads[k[1]], d) for k, v in gs.items()}
        return col, x, g

    col0, x, g = run(None, None)
    X = [[a.X for a in col0.acc]]
    G = [[dict(a.G) for a in col0.acc]]
    traces0 = bridge._traces(G[0])
    record = [{"pass": 0, "layers": col0.mon, "traces": traces0}]
    for k in range(1, 4):
        Wx, Wg = bridge._whiten_all(X[-1], G[-1])
        col, _, _ = run(Wx, Wg)
        mon = [{a: (b.tolist() if isinstance(b, torch.Tensor) else b) for a, b in la.items()} for la in col.mon]
        record.append({"pass": k, "layers": mon, "logdets_of_references": bridge._logdets(Wx, Wg)})
        X.append([a.X for a in col.acc])
        G.append([dict(a.G) for a in col.acc])

    def direct(i, p, b, Xk, Gk):
        """KL / (md) of one head at its best scale, from the tokens themselves."""
        Xi, Gb = kron.unit_trace(Xk[i].double()), kron.unit_trace(Gk[i][p][b].double())
        lx = torch.einsum("ta,ab,tb->t", x[i], torch.linalg.inv(Xi), x[i])
        lg = torch.einsum("ta,ab,tb->t", g[(i, p)][:, b], torch.linalg.inv(Gb), g[(i, p)][:, b])
        T = x[i].shape[0]
        return 0.5 * (math.log(float((lx * lg).sum()) / (T * m * d)) + float(torch.logdet(Xi)) / m
                      + float(torch.logdet(Gb)) / d)

    for k in range(1, 4):
        got = A.layer_objectives(record[k], m, d, traces0)
        for i in range(3):
            num = den = 0.0
            for p in ("q_proj", "k_proj", "v_proj"):
                for b, o in enumerate(traces0[i][p]):
                    num, den = num + o * direct(i, p, b, X[k - 1], G[k - 1]), den + o
            assert abs(got[i][0] - num / den) < 2e-3
    # each head's update alone is an exact minimization given X
    for p in ("q_proj", "k_proj", "v_proj"):
        for b in range(len(traces0[0][p])):
            assert direct(0, p, b, X[0], G[1]) <= direct(0, p, b, X[0], G[0]) + 1e-6
    lay = record[1]["layers"][0]
    assert len(lay["w"]) == 8 and lay["tokens"] == 96
    es = A.effective_samples(record[1])
    assert len(es) == 3 and all(1 <= e <= 8 + 1e-9 for e in es)
    even = {"layers": [{"w": [2.0] * 8, "w2": 1.0}, {"w": [1.0] + [0.0] * 7, "w2": 1.0}]}
    assert A.effective_samples(even) == [8.0, 1.0]
    res = A.analyze(json.loads(json.dumps({"factors": "kl", "steps": 3, "seed": 0, "m": m, "d": d,
                                           "passes": record})))
    assert res["objective"][0]["objective"] == 0 and set(res["objective"]) == {0, 1, 2}
    assert set(res["weights"]) == {1, 2, 3}


def test_monitor_gives_the_objective_of_whole_sequences():
    """For the gradients Gamma_n = sum_t g_t x_t^T of whole sequences, the terms equal sum_n Tr(X^-1 Gamma_n^T G_h^-1 Gamma_n)
    formed from the tokens, and the objective falls."""
    import sys
    sys.path.insert(0, str(bridge.lsvd.ROOT / "scripts"))
    import analyze_monitor as A
    from vlmcurv import kron

    model = _tiny_llama()
    for prm in model.parameters():
        prm.requires_grad_(False)
    ids = torch.randint(0, 50, (8, 12), generator=torch.Generator().manual_seed(2))
    layers, m, d, projs = model.model.layers, 32, 8, ("q_proj", "k_proj", "v_proj")

    def run(X_ref, G_ref):
        col = bridge._Collector(layers, 4, 2, d, X_ref, G_ref, False, seq=True, whiten=True, monitor=True)
        xs, gs, hs = {}, {}, []
        for i, layer in enumerate(layers):
            hs.append(layer.self_attn.q_proj.register_forward_hook(
                lambda mod, inp, out, i=i: xs.setdefault(i, []).append(inp[0][0].detach().double())))
            for p in projs:
                hs.append(getattr(layer.self_attn, p).register_full_backward_hook(
                    lambda mod, gi, go, i=i, p=p: gs.setdefault((i, p), []).append(go[0][0].detach().double().view(-1, col.heads[p], d))))
        ws = [getattr(layers[0].self_attn, p).weight for p in projs]
        for w in ws:
            w.requires_grad_(True)
        col.register()
        for row in ids:
            with torch.enable_grad():
                model(input_ids=row[None], labels=row[None]).loss.backward()
        col.remove()
        for h in hs:
            h.remove()
        for w in ws:
            w.requires_grad_(False)
            w.grad = None
        gammas = {k: torch.stack([torch.einsum("tbd,tm->bdm", g, x) for g, x in zip(v, xs[k[0]])]) for k, v in gs.items()}
        return col, [a.X for a in col.acc], [dict(a.G) for a in col.acc], gammas

    _, X, G, gammas = run(None, None)
    traces, objective = bridge._traces(G), []
    for k in range(3):
        Wx, Wg = bridge._whiten_all(X, G)
        ref, (col, X, G, _) = (X, G), run(Wx, Wg)
        assert not col.mon[0]["w"]
        bridge._sequence_terms(col.mon, G, Wg, len(ids))
        for (i, p), gam in gammas.items():
            Xi = torch.linalg.inv(kron.unit_trace(ref[0][i].double()))
            Gi = torch.linalg.inv(kron.unit_trace(ref[1][i][p].double()))
            assert torch.allclose(col.mon[i][f"S.{p}"], torch.einsum("nbdm,mk,bde,nbek->b", gam, Xi, Gi, gam), rtol=2e-3)
        mon = [{a: (b.tolist() if isinstance(b, torch.Tensor) else b) for a, b in la.items()} for la in col.mon]
        objective.append([a for a, _ in A.layer_objectives({"layers": mon, "logdets_of_references": bridge._logdets(Wx, Wg)},
                                                           m, d, traces)])
    assert all(b < a for a, b in zip(objective[0], objective[1])) and all(c < a for a, c in zip(objective[0], objective[2]))


def test_a_long_kl_run_caches_the_variants_it_passes_through(tmp_path):
    cfg = bridge.MethodConfig(factors="kl", nkp_steps=5, monitor=True, save_variants=True)
    fac = [([torch.full((2, 2), float(k))], [{"q_proj": torch.full((1, 2, 2), 10.0 + k)}]) for k in range(4)]
    hist = [{"pass": k, "seconds": 1.0 * k} for k in range(6)]

    class Args:
        act_cache_dir, nsamples, seed = str(tmp_path / cfg.namespace()), 256, 1
    (tmp_path / cfg.namespace() / "cache").mkdir(parents=True)
    names = bridge._save_variants(Args, cfg, fac, hist, "llava15")
    base = "-tdata-rreference-sqa-aligned"
    assert set(names) == {f"vc-kfac{base}", f"vc-kl1{base}", f"vc-kl2{base}", f"vc-kl3{base}",
                          f"vc-kl2{base}-mixx", f"vc-kl2{base}-mixg"}
    load = lambda n: torch.load(tmp_path / n / "cache" / "vlmcurv_factors_n256_s1.pt")     # noqa: E731
    assert load(f"vc-kl2{base}")["X"][0][0, 0] == 2 and load(f"vc-kfac{base}")["G"][0]["q_proj"][0, 0, 0] == 10
    mix = load(f"vc-kl2{base}-mixg")
    assert mix["X"][0][0, 0] == 0 and mix["G"][0]["q_proj"][0, 0, 0] == 12
    assert bridge._save_variants(Args, cfg, fac, hist, "llava15") == []                    # kept as they are
    # whole sequences with both kinds of targets: the K-FAC factors are those of the same targets
    cfg = bridge.MethodConfig(factors="skl", targets="both", nkp_steps=8, monitor=True, save_variants=True)
    Args.act_cache_dir = str(tmp_path / cfg.namespace())
    (tmp_path / cfg.namespace() / "cache").mkdir(parents=True)
    both = "-tboth-rreference-sqa-aligned"
    assert set(bridge._save_variants(Args, cfg, fac, hist, "llava15")) == {
        f"vc-kfac{both}", f"vc-skl1{both}", f"vc-skl2{both}", f"vc-skl3{both}", f"vc-skl2{both}-mixx", f"vc-skl2{both}-mixg"}


def test_identity_references_weight_tokens_by_their_squared_norms():
    """FACTS: one pass with X weighted by ||g_t||^2, summed over the heads of Q, K and V, and G by ||x_t||^2."""
    from vlmcurv import kron
    model = _tiny_llama()
    for prm in model.parameters():
        prm.requires_grad_(False)
    ids = torch.randint(0, 50, (4, 12), generator=torch.Generator().manual_seed(3))
    X_ref, G_ref = bridge._identity_factors(model.model.layers)
    assert X_ref[0].shape == (32, 32) and G_ref[0]["k_proj"].shape == (2, 8, 8) and G_ref[0]["q_proj"].shape == (4, 8, 8)
    col = _collector_pass(model, ids, X_ref, G_ref, seq=False, diagnostics=False, track=False)
    xs, gs = {}, {}
    layer = model.model.layers[1].self_attn
    hs = [layer.q_proj.register_forward_hook(lambda m, a, o: xs.setdefault("x", []).append(a[0][0].detach()))]
    hs += [getattr(layer, p).register_full_backward_hook(lambda m, a, o, p=p: gs.setdefault(p, []).append(o[0][0].detach()))
           for p in ("q_proj", "k_proj", "v_proj")]
    w = model.model.layers[0].self_attn.q_proj.weight
    w.requires_grad_(True)
    for row in ids:
        with torch.enable_grad():
            model(input_ids=row[None], labels=row[None]).loss.backward()
    for h in hs:
        h.remove()
    w.requires_grad_(False)
    x, g = torch.cat(xs["x"]), {p: torch.cat(v) for p, v in gs.items()}
    want_x = (x * sum((v ** 2).sum(1) for v in g.values())[:, None]).T @ x
    want_g = torch.einsum("t,tbd,tbe->bde", (x ** 2).sum(1), g["v_proj"].view(-1, 2, 8), g["v_proj"].view(-1, 2, 8))
    assert torch.allclose(kron.unit_trace(col.acc[1].X), kron.unit_trace(want_x), atol=1e-5)
    assert torch.allclose(kron.unit_trace(col.acc[1].G["v_proj"]), kron.unit_trace(want_g), atol=1e-5)


def test_token_weights_are_the_leverages_of_the_first_sample(monkeypatch):
    """--token-weights keeps, for the first sample only, each token's weight in X over their mean: the sum over the heads
    of g' G_h^-1 g with factors of unit trace (kl), or of g' G_h g (nkp)."""
    import types

    import pytest
    from vlmcurv import kron
    model = _tiny_llama()
    layers = model.model.layers
    monkeypatch.setattr(bridge.lsvd, "module", lambda name: types.SimpleNamespace(get_layers=lambda m: layers))
    ids = torch.randint(0, 50, (3, 12), generator=torch.Generator().manual_seed(4))
    info = {"input_ids": torch.tensor([[1] + [9] * 5 + [2] * 6]), "prompt_len": 9, "image_token_id": 9}
    monkeypatch.setattr(bridge, "train_inputs", lambda fam, row, *a: ({"input_ids": row[None]}, row[None], info))
    seen = {}
    for p in ("q_proj", "k_proj", "v_proj"):
        getattr(layers[1].self_attn, p).register_full_backward_hook(
            lambda mod, gi, go, p=p: seen.setdefault(p, []).append(go[0][0].detach().double().view(12, -1, 8)))

    def one_pass(factors, X_ref, G_ref):
        seen.clear()
        cfg = bridge.MethodConfig(factors=factors, token_weights=True)
        return bridge._run_pass(model, list(ids), "smolvlm", None, None, None, cfg, X_ref, G_ref)

    first = one_pass("kl", None, None)
    assert first["first_sample"] == {"types": [1] + [0] * 5 + [1] * 3 + [2] * 3, "weights": [None] * 3}      # K-FAC
    for factors, refs in (("kl", bridge._whiten_all(first["X"], first["G"])), ("nkp", (first["X"], first["G"]))):
        got = one_pass(factors, *refs)["first_sample"]["weights"]
        assert len(got) == 3 and all(abs(sum(w) / 12 - 1) < 1e-3 for w in got)
        w = 0.0
        for p, g in seen.items():
            G = first["G"][1][p].double()
            M = torch.linalg.inv(torch.stack([kron.unit_trace(h) for h in G])) if factors == "kl" else G
            w = w + torch.einsum("tha,hab,thb->t", g[0], M, g[0])
        assert torch.allclose(torch.tensor(got[1]).double(), w / w.mean(), rtol=2e-3)
    with pytest.raises(ValueError):
        bridge.MethodConfig(factors="skl", token_weights=True)


def test_one_weight_per_token_type_from_a_single_pass(monkeypatch):
    """--factors gkl: the K-FAC pass keeps the sums of every token type, and the factors of a layer are their mixture
    with one weight per type, the mean leverage of its tokens under the final factors."""
    import types

    from vlmcurv import kron
    model = _tiny_llama()
    layers = model.model.layers
    monkeypatch.setattr(bridge.lsvd, "module", lambda name: types.SimpleNamespace(get_layers=lambda m: layers))
    ids = torch.randint(0, 50, (16, 12), generator=torch.Generator().manual_seed(6))
    info = {"input_ids": torch.tensor([[1] + [9] * 5 + [2] * 6]), "prompt_len": 9, "image_token_id": 9}
    monkeypatch.setattr(bridge, "train_inputs", lambda fam, row, *a: ({"input_ids": row[None]}, row[None], info))
    cfg = bridge.MethodConfig(factors="gkl")
    assert cfg.namespace() == "vc-gkl-tdata-rreference-sqa-aligned"
    out = bridge._run_pass(model, list(ids), "smolvlm", None, None, None, cfg, None, None, groups=True)
    kfac = bridge._run_pass(model, list(ids), "smolvlm", None, None, None, bridge.MethodConfig(factors="kfac"), None, None)
    for i, g in enumerate(out["groups"]):
        assert g["ng"] == {0: 80, 1: 64, 2: 48}
        assert torch.allclose(out["X"][i], kfac["X"][i], rtol=1e-4, atol=1e-6)     # summed over the types, not kept apart
        X, G, w = bridge._group_factors(g, True)
        assert X.device.type == "cpu" and G["k_proj"].shape == (2, 8, 8)
        Xi, Gi = kron.inverse_unit_trace(X), {p: kron.inverse_unit_trace(v) for p, v in G.items()}
        for m in range(3):                                   # the weights have converged to those of the factors they give
            lev = sum(float((Gi[p] * g["Gg"][m][p]).sum()) for p in Gi) / g["ng"][m]
            assert abs(lev / w["w"][m] - 1) < 1e-2
            assert abs(float((Xi * g["Xg"][m]).sum()) / g["ng"][m] / w["v"][m] - 1) < 1e-2
