"""The statements of the paper on the three criteria, checked numerically with the package's updates (vlmcurv.kron).

Two populations of tokens, many with small gradients and few with large ones, as the image and the text tokens of a
vision-language model. q(dW) = (1/2T) sum_t (g_t^T dW x_t)^2 is the quadratic loss, (1/2) Tr(G dW X dW^T) its prediction.
"""

import pytest
import torch

from vlmcurv import kron

M, D = 12, 6


def tokens(n_many=1800, n_few=200, seed=0):
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)                               # noqa: E731
    up = lambda n: torch.linspace(0.1, 1, n, dtype=torch.float64)                                       # noqa: E731
    x = torch.cat([rand(n_many, M) @ (rand(M, M) * up(M).flip(0)), rand(n_few, M) @ (rand(M, M) * up(M))])
    g = torch.cat([rand(n_many, D) @ (0.05 * rand(D, D) * up(D).flip(0)), rand(n_few, D) @ (rand(D, D) * up(D))])
    return x, g


def kfac(x, g):
    return x.T @ x / len(x), g.T @ g / len(x)


def kl_x(x, g, G):
    return kron.weighted_input_cov(x, kron.token_weights_from_inputs(g, torch.linalg.inv(G))) / (len(x) * g.shape[1])


def kl_g(x, g, X):
    return kron.weighted_input_cov(g, kron.token_weights_from_inputs(x, torch.linalg.inv(X))) / (len(x) * x.shape[1])


def kl(x, g, sweeps=300):
    X, G = kfac(x, g)
    for _ in range(sweeps):
        X = kl_x(x, g, G)
        G = kl_g(x, g, X)
    return X, G


def frobenius(x, g, sweeps=300):
    X, G = kfac(x, g)
    for _ in range(sweeps):
        X = kron.weighted_input_cov(x, kron.token_weights_from_inputs(g, G)) / (len(x) * (G * G).sum())
        G = kron.weighted_input_cov(g, kron.token_weights_from_inputs(x, X)) / (len(x) * (X * X).sum())
    return X, G


def objective(x, g, X, G):
    lx = kron.token_weights_from_inputs(x, torch.linalg.inv(X))
    lg = kron.token_weights_from_inputs(g, torch.linalg.inv(G))
    return float((lx * lg).mean() + g.shape[1] * torch.logdet(X) + x.shape[1] * torch.logdet(G))


def quadratic(x, g, dW):
    return float((torch.einsum("ti,ij,tj->t", g, dW, x) ** 2).mean() / 2)


def predicted(X, G, dW):
    return float(torch.trace(G @ dW @ X @ dW.T) / 2)


def bases(X, G):
    """An X-orthonormal basis of the inputs and a G-orthonormal one of the outputs, as rows, in random orientation."""
    q = lambda n: torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, generator=torch.Generator().manual_seed(n)))[0]  # noqa: E731
    return q(M) @ torch.linalg.inv(torch.linalg.cholesky(X)), q(D) @ torch.linalg.inv(torch.linalg.cholesky(G))


def ratios(x, g, X, G):
    A, B = bases(X, G)
    return torch.einsum("ti,tj->ij", (x @ A.T) ** 2, (g @ B.T) ** 2) / len(x)          # predictions are all 1/2


def worst(x, g, X, G, tries=30):
    """The largest true over predicted loss among changes of rank one, by alternating eigenvectors."""
    xt = torch.linalg.solve(torch.linalg.cholesky(X), x.T).T
    gt = torch.linalg.solve(torch.linalg.cholesky(G), g.T).T
    gen, best = torch.Generator().manual_seed(1), 0.0
    for _ in range(tries):
        v = torch.randn(g.shape[1], dtype=torch.float64, generator=gen)
        for _ in range(50):
            u = torch.linalg.eigh((xt * ((gt @ v) ** 2)[:, None]).T @ xt)[1][:, -1]
            lam, V = torch.linalg.eigh((gt * ((xt @ u) ** 2)[:, None]).T @ gt / len(x))
            v = V[:, -1]
        best = max(best, float(lam[-1]))
    return best


def test_kl_factors_are_exact_on_average_and_bounded():
    x, g = tokens()
    X, G = kl(x, g)
    K = ratios(x, g, X, G)
    one = torch.ones(1, dtype=torch.float64)
    assert torch.allclose(K.mean(1), one.expand(M), atol=1e-6) and torch.allclose(K.mean(0), one.expand(D), atol=1e-6)
    assert worst(x, g, X, G) <= min(D, M)
    gen = torch.Generator().manual_seed(2)
    for _ in range(200):
        dW = torch.randn(D, M, dtype=torch.float64, generator=gen)
        assert quadratic(x, g, dW) <= min(D, M) * predicted(X, G, dW)
    lev = kron.token_weights_from_inputs(x, torch.linalg.inv(X)) * kron.token_weights_from_inputs(g, torch.linalg.inv(G))
    assert float(lev.mean()) == pytest.approx(D * M, rel=1e-6) and float(lev.max() / lev.sum()) <= 1 / max(D, M)


def test_the_average_extends_to_changes_of_any_rank():
    """Over the rotations of its outputs in whitened coordinates, the mean loss of a change is its prediction with the
    KL factors, not with K-FAC's. The signed cyclic shifts average (g^T R v)^2 exactly as the orthogonal group does."""
    from itertools import product
    x, g = tokens(400, 100)
    shifts = [torch.diag(torch.tensor(s, dtype=torch.float64)).roll(k, 1) for s in product((1.0, -1.0), repeat=D) for k in range(D)]
    dW = torch.randn(D, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(8)) @ torch.randn(
        3, M, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    ratio = {}
    for name, fit in (("kl", kl), ("kfac", kfac)):
        X, G = fit(x, g)
        L = torch.linalg.cholesky(G)
        turned = [torch.linalg.solve(L.T, R @ L.T @ dW) for R in shifts]
        assert predicted(X, G, turned[5]) == pytest.approx(predicted(X, G, dW), rel=1e-9)
        ratio[name] = sum(quadratic(x, g, t) for t in turned) / len(turned) / predicted(X, G, dW)
    assert ratio["kl"] == pytest.approx(1, rel=1e-6) and abs(ratio["kfac"] - 1) > 0.05


def test_a_shared_input_factor_is_exact_on_the_weighted_average_of_the_heads():
    x, g1 = tokens()
    heads, w = [g1, tokens(seed=3)[1][torch.randperm(len(x), generator=torch.Generator().manual_seed(4))]], [1.0, 0.2]
    X, Gs = kfac(x, heads[0])[0], [kfac(x, g)[1] for g in heads]
    for _ in range(300):
        X = sum(wh * kl_x(x, g, G) for wh, g, G in zip(w, heads, Gs)) / sum(w)
        Gs = [kl_g(x, g, X) for g in heads]
    K = [ratios(x, g, X, G) for g, G in zip(heads, Gs)]
    one = torch.ones(1, dtype=torch.float64)
    for k, g, G in zip(K, heads, Gs):
        assert torch.allclose(k.mean(0), one.expand(D), atol=1e-6)            # every output direction of every head
        assert worst(x, g, X, G) <= M
    assert torch.allclose(sum(wh * k.mean(1) for wh, k in zip(w, K)) / sum(w), one.expand(M), atol=1e-6)
    assert max(float((k.mean(1) - 1).abs().max()) for k in K) > 0.01          # not for one head alone


def test_kfac_is_biased_by_the_mean_leverage_of_the_active_tokens():
    x, g = tokens()
    X, G = kfac(x, g)
    K, (A, _) = ratios(x, g, X, G), bases(X, G)
    lev = kron.token_weights_from_inputs(g, torch.linalg.inv(G))
    assert float(lev.mean()) == pytest.approx(D) and float(lev.max()) <= len(x)
    pi = (x @ A.T) ** 2
    assert torch.allclose(K.mean(1), (pi / pi.sum(0) * lev[:, None]).sum(0) / D)
    assert K.mean(1).min() < 0.8 and K.mean(1).max() > 2                       # wrong in both directions
    assert worst(x, g, X, G) <= float(lev.max())
    assert worst(x, g, X, G) > worst(x, g, *kl(x, g))


@pytest.mark.parametrize("T", [10, 1000])
def test_the_rare_token(T):
    e = torch.eye(2, dtype=torch.float64)
    x = torch.cat([e[:1], e[1:].expand(T - 1, 2)])
    dW = torch.outer(e[0], e[0])
    q = quadratic(x, x, dW)
    assert q == pytest.approx(1 / (2 * T))
    assert q / predicted(*kfac(x, x), dW) == pytest.approx(T)
    assert q / predicted(*kl(x, x), dW) == pytest.approx(2)                    # min(d, m), whatever T
    X, G = frobenius(x, x, 60)
    assert predicted(X, G, dW) < 1e-12 * q


def test_only_the_frobenius_product_depends_on_the_coordinates():
    x, g = tokens()
    gen = torch.Generator().manual_seed(5)
    A, B = (torch.randn(n, n, dtype=torch.float64, generator=gen) for n in (M, D))
    C = torch.kron(A, B)
    change = {}
    for name, fit in (("kfac", kfac), ("kl", kl), ("frobenius", frobenius)):
        P, P2 = torch.kron(*fit(x, g)), torch.kron(*fit(x @ A.T, g @ B.T))
        change[name] = float(torch.linalg.norm(P2 - C @ P @ C.T) / torch.linalg.norm(P2))
    assert change["kfac"] < 1e-10 and change["kl"] < 1e-8 and change["frobenius"] > 0.05


def test_parallel_passes_are_two_interleaved_sequences():
    x, g = tokens()
    X0, G0 = kfac(x, g)
    X, G = X0, G0
    for _ in range(2):
        X, G = kl_x(x, g, G), kl_g(x, g, X)
    assert torch.allclose(X, kl_x(x, g, kl_g(x, g, X0))) and torch.allclose(G, kl_g(x, g, kl_x(x, g, G0)))
    seq = [(X0, kl_g(x, g, X0))]
    for _ in range(4):                                                        # the sequence started from K-FAC's X
        X1 = kl_x(x, g, seq[-1][1])
        seq += [(X1, seq[-1][1]), (X1, kl_g(x, g, X1))]
    J = [objective(x, g, *p) for p in seq]
    assert all(b <= a + 1e-9 for a, b in zip(J, J[1:]))
    assert J[-1] >= objective(x, g, *kl(x, g)) - 1e-9


def test_one_weight_per_token_type_suffices_only_for_independent_types():
    """If every activation of a token type meets every gradient of the type, one weight per type (--factors gkl) gives the
    KL-nearest product of all tokens. If the large gradients of a type go with some of its activations, it does not."""
    def pairs(x, g):
        return x.repeat_interleave(len(g), 0), g.repeat(len(x), 1)

    x, g = tokens(60, 40)
    types = [pairs(x[:60], g[:30]), pairs(x[60:], g[60:72])]
    gap = {}
    for case in ("independent", "dependent"):
        if case == "dependent":                                  # in the first type, activations and gradients grow together
            xa, ga = types[0]
            types[0] = (xa, ga * (1 + 20 * (xa[:, :1] > 0.5)))
        acc = kron.LayerFactors()
        for m, (xt, gt) in enumerate(types):
            acc.add_input_group(m, xt)
            acc.add_grad_group(m, "q", gt[:, None])
        X, G, _ = kron.group_nkp(acc.Xg, acc.Gg, acc.ng, steps=200, kl=True)
        Xk, Gk = kl(torch.cat([a for a, _ in types]), torch.cat([b for _, b in types]))
        same = lambda a, b: float(torch.linalg.norm(kron.unit_trace(a.double()) - kron.unit_trace(b))   # noqa: E731
                                  / torch.linalg.norm(kron.unit_trace(b)))
        gap[case] = max(same(X, Xk), same(G["q"][0], Gk))
    assert gap["independent"] < 1e-4 and gap["dependent"] > 0.05


def test_drawn_targets_give_the_curvature_of_the_divergence():
    """Whole responses: a response of L positions, each of whose predictions depends on the weight through all tokens so far. Over every
    draw of one target per position, the mean of vec(Gamma) vec(Gamma)^T, with Gamma the gradient of the mean loss, is the
    Hessian of the KL divergence from the predictions before to those after a change of the weight, summed over the
    positions, up to 1/L^2."""
    import itertools
    L, V = 3, 4
    gen = torch.Generator().manual_seed(3)
    rand = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)                               # noqa: E731
    W, x, B = rand(2, 3), rand(L, 3), rand(L, V, 2)

    def logp(weight):
        h = torch.tanh(torch.cumsum(x, 0) @ weight.reshape(2, 3).T)
        return torch.log_softmax(torch.einsum("tvd,td->tv", B, h), dim=-1)
    p = logp(W).exp()
    hessian = torch.autograd.functional.hessian(lambda w: (p * (p.log() - logp(w))).sum(), W.reshape(-1))
    fisher = torch.zeros(6, 6, dtype=torch.float64)
    for y in itertools.product(range(V), repeat=L):
        w = W.reshape(-1).clone().requires_grad_(True)
        picked = logp(w)[range(L), y]
        gamma, = torch.autograd.grad(-picked.mean(), w)
        fisher += torch.exp(picked.sum()).item() * torch.outer(gamma, gamma)
    assert torch.allclose(fisher, hessian / L**2, atol=1e-10)


def test_the_sequence_level_is_exact_on_average_and_bounded():
    """Corollary 1: Theorem 1 (i) for the gradients of whole sequences, Gamma_n = g_n^T x_n, and the bound r min(d, m) for a
    change of rank r; the factors come from the token kernels of the package, which never form Gamma_n."""
    x, g = tokens(900, 300)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))
    x, g = x[order].reshape(100, 12, M), g[order].reshape(100, 12, D)
    X, G = kfac(x.reshape(-1, M), g.reshape(-1, D))
    for _ in range(300):
        X = sum(kron.kernel_input_cov(a, kron.token_kernel_from_inputs(b, torch.linalg.inv(G))) for a, b in zip(x, g)) / (100 * D)
        G = sum(kron.kernel_input_cov(b, kron.token_kernel_from_inputs(a, torch.linalg.inv(X))) for a, b in zip(x, g)) / (100 * M)
    gammas = torch.einsum("ntd,ntm->ndm", g, x)
    assert torch.allclose(X, torch.einsum("ndm,de,nek->mk", gammas, torch.linalg.inv(G), gammas) / (100 * D), rtol=1e-6)
    out, into = torch.linalg.inv(torch.linalg.cholesky(G)), torch.linalg.inv(torch.linalg.cholesky(X))   # rows: orthonormal bases
    ratio = lambda a, b: (torch.einsum("jd,ndm,im->nij", b, gammas, a) ** 2).mean(0)                    # noqa: E731
    k = ratio(into, out)                                                                    # directions i (input), j (output)
    assert torch.allclose(k.mean(1), torch.ones(M, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(k.mean(0), torch.ones(D, dtype=torch.float64), atol=1e-6)
    assert k.max() <= min(M, D)
    gen = torch.Generator().manual_seed(5)
    rand = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)                               # noqa: E731
    for r in (1, 2, D):
        for _ in range(100):
            dW = rand(D, r) @ rand(r, M)
            loss = float((torch.einsum("ndm,dm->n", gammas, dW) ** 2).mean() / 2)
            assert loss <= r * min(M, D) * predicted(X, G, dW)
    # Gradients along one matrix E in whitened coordinates reach the bound: the ratio is d m for the change of rank d along E
    E = torch.eye(4, dtype=torch.float64)
    Xe, Ge, one = torch.eye(4, dtype=torch.float64), torch.eye(4, dtype=torch.float64), 2.0 * E
    assert torch.allclose(one.T @ torch.linalg.inv(Ge) @ one / 4, Xe) and torch.allclose(one @ torch.linalg.inv(Xe) @ one.T / 4, Ge)
    assert float((one * E).sum() ** 2 / 2) == pytest.approx(4 * 4 * predicted(Xe, Ge, E))
