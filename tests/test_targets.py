"""Self-distilled targets (src/vlmcurv/targets.py) on a tiny random Llama."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from vlmcurv.targets import SampledTargets  # noqa: E402


def tiny_llama(vocab=24):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


def test_ignored_positions_stay_ignored_and_targets_change():
    model = tiny_llama()
    ids = torch.randint(0, 24, (1, 10))
    labels = ids.clone()
    labels[:, :6] = -100
    st = SampledTargets(model, seed=1)
    logits = model(ids).logits
    new = st.sample_labels(logits, labels)
    assert (new[:, :6] == -100).all()                  # the prompt stays out of the loss
    assert (new[:, 6:] >= 0).all()
    assert st.stats["positions"] == 4                  # labels at 6..9 are the targets of logits 5..8


def test_samples_follow_the_model_softmax():
    model = tiny_llama(vocab=5)
    torch.manual_seed(0)
    logits = torch.randn(1, 2, 5)
    labels = torch.tensor([[0, 3]])
    st = SampledTargets(model, seed=2)
    draws = torch.stack([st.sample_labels(logits, labels)[0, 1] for _ in range(4000)])
    freq = torch.bincount(draws, minlength=5).float() / draws.numel()
    assert torch.allclose(freq, torch.softmax(logits[0, 0], -1), atol=0.03)


def test_context_replaces_and_restores_the_loss():
    model = tiny_llama()
    ids = torch.randint(0, 24, (1, 12))
    labels = ids.clone()
    labels[:, :4] = -100
    base = model(ids, labels=labels).loss
    with SampledTargets(model, seed=3) as st:
        sampled = model(ids, labels=labels).loss
        assert st.stats["calls"] == 1 and st.stats["positions"] == 8
    after = model(ids, labels=labels).loss
    assert torch.isclose(base, after)                  # data labels again after exit
    assert not torch.isclose(base, sampled)            # random model: samples differ from the labels
    assert "_loss_function" not in vars(model)


def test_fisher_gradient_has_zero_mean():
    """E_y~p[grad log p(y)] = 0: averaged over many draws, the sampled-target
    gradient of the logits vanishes (the KL target has no first-order term)."""
    model = tiny_llama(vocab=6)
    torch.manual_seed(4)
    logits = torch.randn(1, 3, 6, requires_grad=True)
    labels = torch.tensor([[-100, 2, 4]])
    st = SampledTargets(model, seed=5)
    acc = torch.zeros_like(logits)
    n = 3000
    for _ in range(n):
        loss = st.loss(logits, labels, vocab_size=6)
        g, = torch.autograd.grad(loss, logits)
        acc += g
    assert acc.abs().max() / n < 0.02


def test_both_losses_give_the_sum_of_the_two_curvatures():
    """E[(g + s)(g + s)^T] = g g^T + Fisher, over the logits of a whole response: g for the labels, s for the draws."""
    model = tiny_llama(vocab=4)
    torch.manual_seed(6)
    logits = torch.randn(1, 3, 4, dtype=torch.double, requires_grad=True)
    labels = torch.tensor([[-100, 2, 0]])
    mean = lambda both, n: sum(  # noqa: E731
        torch.outer(g, g) for g in (torch.autograd.grad(st.loss(logits, labels, vocab_size=4), logits)[0].flatten()
                                    for st in [SampledTargets(model, seed=7, both=both)] for _ in range(n))) / n
    g = torch.autograd.grad(torch.nn.functional.cross_entropy(logits[0, :2], labels[0, 1:]), logits)[0].flatten()
    p = torch.softmax(logits[0, :2].detach(), -1)
    fisher = torch.zeros(12, 12, dtype=torch.double)
    for t in range(2):                                              # independent draws: block-diagonal; mean over 2 targets
        fisher[4 * t:4 * t + 4, 4 * t:4 * t + 4] = (torch.diag(p[t]) - torch.outer(p[t], p[t])) / 4
    assert torch.allclose(mean(False, 6000), fisher, atol=0.006)
    assert torch.allclose(mean(True, 6000), torch.outer(g, g) + fisher, atol=0.01)
    assert torch.outer(g, g).abs().max() > 0.05                     # the labels' part is not negligible here


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("both", [False, True])
def test_the_loss_over_the_counted_positions_is_the_library_loss(dtype, both):
    """The loss computed on the logits of the counted positions alone equals transformers' loss over all of them, and
    so does its gradient, bit for bit."""
    from transformers.loss.loss_utils import ForCausalLMLoss
    torch.manual_seed(5)
    logits = (4 * torch.randn(1, 40, 97)).to(dtype).requires_grad_(True)
    labels = torch.randint(0, 97, (1, 40))
    labels[:, :25] = -100
    labels[:, 33] = -100
    ours = SampledTargets(None, seed=7, both=both).loss(logits, labels, 97)
    g, = torch.autograd.grad(ours, logits)
    drawn = SampledTargets(None, seed=7).sample_labels(logits, labels)               # the same draws
    want = ForCausalLMLoss(logits, drawn, 97) + (ForCausalLMLoss(logits, labels, 97) if both else 0)
    w, = torch.autograd.grad(want, logits)
    assert torch.allclose(ours, want, rtol=1e-6) and torch.equal(g, w) and int((g != 0).any(-1).sum()) == 14
