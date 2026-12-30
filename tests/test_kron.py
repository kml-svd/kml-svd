"""CPU tests of the Kronecker-factor math (src/vlmcurv/kron.py)."""

import pytest
import torch

from vlmcurv import kron



@pytest.fixture(autouse=True)
def float64_default():
    """Float64 for these tests only; restored afterwards so other modules are unaffected."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def explicit_fisher(x, g):
    """F_b = sum_t (g g^T) kron (x x^T), formed explicitly; x: (T, m), g: (T, B, d)."""
    T, B, d = g.shape
    m = x.shape[1]
    F = torch.zeros(B, d * m, d * m)
    for t in range(T):
        xx = torch.outer(x[t], x[t])
        for b in range(B):
            F[b] += torch.kron(torch.outer(g[t, b], g[t, b]), xx)
    return F


def frob_err(F, G, X):
    """Relative error of the best-scaled alpha G kron X against F (one block)."""
    K = torch.kron(G, X)
    alpha = (F * K).sum() / (K * K).sum()
    return torch.linalg.norm(F - alpha * K) / torch.linalg.norm(F)


def run_passes(x, g, n_pass):
    """Pass 0 = K-FAC on the tokens, then n_pass alternating nearest-Kronecker steps."""
    X = kron.weighted_input_cov(x, None)
    G = kron.weighted_grad_cov(g, None)
    for _ in range(n_pass):
        w = kron.token_weights_from_grads(g, kron.unit_trace(G))
        v = kron.token_weights_from_inputs(x, kron.unit_trace(X))
        X, G = kron.weighted_input_cov(x, w), kron.weighted_grad_cov(g, v)
    return X, G


def test_weighted_covariances_match_definitions():
    torch.manual_seed(0)
    x, g = torch.randn(7, 5), torch.randn(7, 2, 3)
    w, v = torch.rand(7), torch.rand(7)
    assert torch.allclose(kron.weighted_input_cov(x, w), sum(w[t] * torch.outer(x[t], x[t]) for t in range(7)))
    Gv = kron.weighted_grad_cov(g, v)
    for b in range(2):
        assert torch.allclose(Gv[b], sum(v[t] * torch.outer(g[t, b], g[t, b]) for t in range(7)))
    G_ref = torch.randn(2, 3, 3)
    w2 = kron.token_weights_from_grads(g, G_ref)
    assert torch.allclose(w2, torch.stack([sum(g[t, b] @ G_ref[b] @ g[t, b] for b in range(2)) for t in range(7)]))


def test_alternation_reaches_the_nearest_kronecker_product():
    """One block: the iterates converge to the leading singular pair of the rearranged Fisher."""
    torch.manual_seed(1)
    T, m, d = 60, 4, 3
    x = torch.randn(T, m) * torch.linspace(0.5, 3.0, T)[:, None]
    g = torch.randn(T, 1, d) / torch.linspace(0.5, 3.0, T)[:, None, None]
    F = explicit_fisher(x, g)[0]
    # rearranged matrix R = sum_t vec(gg^T) vec(xx^T)^T; its best rank one is the optimum
    R = sum(torch.outer(torch.outer(g[t, 0], g[t, 0]).reshape(-1), torch.outer(x[t], x[t]).reshape(-1)) for t in range(T))
    U, S, Vh = torch.linalg.svd(R)
    G_opt, X_opt = U[:, 0].reshape(d, d), Vh[0].reshape(m, m)
    best = frob_err(F, G_opt, X_opt)
    kfac = frob_err(F, *reversed(run_passes(x, g, 0)))
    X1, G1 = run_passes(x, g, 30)
    nkp = frob_err(F, G1[0], X1)
    assert nkp <= kfac + 1e-12
    assert torch.isclose(nkp, best, atol=1e-8)


def test_shared_input_factor_converges_below_kfac():
    """Several blocks sharing X: the Jacobi passes (each factor from the other's
    previous value, one data sweep per step) bring sum_b ||F_b - a_b G_b kron X||^2
    below K-FAC's and settle on a fixed point within a few passes."""
    torch.manual_seed(2)
    T, m, B, d = 80, 4, 3, 2
    x = torch.randn(T, m)
    scale = torch.rand(T) * 4
    g = torch.randn(T, B, d) * scale[:, None, None]
    F = explicit_fisher(x, g)

    def objective(X, G):
        tot = 0.0
        for b in range(B):
            K = torch.kron(G[b], X)
            a = (F[b] * K).sum() / (K * K).sum()
            tot += torch.linalg.norm(F[b] - a * K) ** 2
        return tot

    vals = [objective(*run_passes(x, g, k)) for k in range(8)]
    assert all(v < 0.9 * vals[0] for v in vals[1:])
    assert abs(vals[-1] - vals[-2]) <= 1e-5 * vals[-1]
    assert abs(vals[2] - vals[-1]) <= 1e-2 * vals[-1]      # two passes: within 1% of the fixed point


def test_relative_error_matches_brute_force():
    torch.manual_seed(3)
    T, m, B, d = 25, 3, 2, 2
    x, g = torch.randn(T, m), torch.randn(T, B, d)
    X, G = run_passes(x, g, 2)
    F = explicit_fisher(x, g)
    got = kron.kron_rel_error(x, g, X, G)
    want = torch.stack([frob_err(F[b], G[b], X) for b in range(B)])
    assert torch.allclose(got, want, atol=1e-10)
    assert torch.allclose(kron.fisher_frob_sq(x, g), (F ** 2).sum(dim=(1, 2)))


def test_two_populations_kfac_follows_the_many_low_curvature_tokens():
    """Many tokens with large inputs in one subspace and tiny gradients, few tokens
    with inputs in another subspace and large gradients: K-FAC's X follows the
    first subspace, the nearest Kronecker product the second, and fits F better."""
    torch.manual_seed(4)
    m, d = 6, 2
    n_vis, n_txt = 400, 40
    e = torch.eye(m)
    x_vis = 3.0 * torch.randn(n_vis, 2) @ e[:2]          # subspace span(e0, e1)
    x_txt = 1.0 * torch.randn(n_txt, 2) @ e[2:4]         # subspace span(e2, e3)
    g_vis = 0.05 * torch.randn(n_vis, 1, d)
    g_txt = 1.0 * torch.randn(n_txt, 1, d)
    x, g = torch.cat([x_vis, x_txt]), torch.cat([g_vis, g_txt])
    F = explicit_fisher(x, g)[0]
    X0, G0 = run_passes(x, g, 0)
    X2, G2 = run_passes(x, g, 2)
    X9, G9 = run_passes(x, g, 9)
    share = lambda X: (torch.diagonal(X)[2:4].sum() / torch.diagonal(X).sum()).item()
    assert share(X0) < 0.1                        # K-FAC: the text subspace has under 10% of the trace
    assert share(X2) > 0.5                        # two steps: the majority
    assert share(X9) >= share(X2) - 1e-9          # and it keeps rising toward the fixed point
    e0, e2, e9 = (frob_err(F, G[0], X) for X, G in ((X0, G0), (X2, G2), (X9, G9)))
    assert e2 < 0.5 * e0 and e9 <= e2 + 1e-12


def test_kronecker_quadratic_form_is_whitened_frobenius():
    """With y = xW, W (m, n), X = S_x^T S_x and G = S_g S_g^T, the K-FAC quadratic
    form vec(dW)^T (G kron X) vec(dW) equals ||S_x dW S_g||_F^2 (column-major vec),
    the identity behind LSVD's closed-form loss-aware SVD."""
    torch.manual_seed(5)
    m, n = 5, 3
    A, Bm = torch.randn(m, m), torch.randn(n, n)
    X, G = A.T @ A + 0.1 * torch.eye(m), Bm @ Bm.T + 0.1 * torch.eye(n)
    S_x = torch.linalg.cholesky(X).T      # X = S_x^T S_x
    S_g = torch.linalg.cholesky(G)        # G = S_g S_g^T
    dW = torch.randn(m, n)
    vec = dW.T.reshape(-1)                # column-major vec
    lhs = vec @ torch.kron(G, X) @ vec
    rhs = torch.linalg.norm(S_x @ dW @ S_g) ** 2
    assert torch.isclose(lhs, rhs)


def test_cholesky_helpers():
    torch.manual_seed(6)
    A = torch.randn(5, 5)
    P = A @ A.T + torch.eye(5)
    L, s = kron.cholesky_lower(P)
    assert s == 0.0 and torch.allclose(L @ L.T, P)
    U, s = kron.cholesky_upper(torch.stack([P, 2 * P]))
    assert torch.allclose(U.transpose(-1, -2) @ U, torch.stack([P, 2 * P]))
    singular = torch.outer(torch.ones(4), torch.ones(4))    # rank one
    L, s = kron.cholesky_lower(singular)
    assert s > 0.0 and torch.isfinite(L).all()


@pytest.mark.parametrize("n_pass", [0, 1, 3])
def test_unit_trace_reference_keeps_scale_out(n_pass):
    """Scaling the data scales the factors but not the token weights' ratios."""
    torch.manual_seed(7)
    x, g = torch.randn(30, 4), torch.randn(30, 2, 3)
    X1, G1 = run_passes(x, g, n_pass)
    X2, G2 = run_passes(10 * x, 0.1 * g, n_pass)
    nX = lambda X: X / torch.linalg.norm(X)
    assert torch.allclose(nX(X1), nX(X2), atol=1e-10)
    assert torch.allclose(nX(G1), nX(G2), atol=1e-10)


def test_group_nkp_matches_tokenwise_iteration_with_group_means():
    """group_nkp from per-group sums equals the token-level Jacobi iteration in which
    each token's weight is its group's mean weight."""
    torch.manual_seed(8)
    T, m, B, d = 60, 4, 2, 3
    x, g = torch.randn(T, m), torch.randn(T, B, d)
    groups = torch.tensor([0] * 40 + [1] * 15 + [2] * 5)
    g[groups == 0] *= 0.1                                   # a many-token, low-gradient group
    acc = kron.LayerFactors()
    for mm in range(3):
        sel = groups == mm
        acc.add_input_group(mm, x[sel])
        acc.add_grad_group(mm, "q", g[sel])
    X, G, wts = kron.group_nkp(acc.Xg, acc.Gg, acc.ng, steps=3)
    # token-level reference with group-mean weights
    Xr, Gr = kron.weighted_input_cov(x, None), kron.weighted_grad_cov(g, None)
    for _ in range(3):
        wt = kron.token_weights_from_grads(g, Gr / torch.diagonal(Gr, dim1=-2, dim2=-1).sum())
        vt = kron.token_weights_from_inputs(x, kron.unit_trace(Xr))
        wg = torch.stack([wt[groups == mm].mean() for mm in range(3)])[groups]
        vg = torch.stack([vt[groups == mm].mean() for mm in range(3)])[groups]
        Xr, Gr = kron.weighted_input_cov(x, wg), kron.weighted_grad_cov(g, vg)
    nX = lambda A: A / torch.linalg.norm(A)
    assert torch.allclose(nX(X), nX(Xr), atol=1e-10)
    assert torch.allclose(nX(G["q"]), nX(Gr), atol=1e-10)
    assert wts["w"][0] < wts["w"][1]                        # the low-gradient group is down-weighted


def test_group_kl_matches_tokenwise_iteration_with_group_means():
    """The same for the KL-nearest updates: each token's leverage under the unit-trace factors, over all heads for the
    input factor, is replaced by its group's mean leverage."""
    torch.manual_seed(9)
    T, m, B, d = 90, 4, 2, 3
    x, g = torch.randn(T, m, dtype=torch.float64), torch.randn(T, B, d, dtype=torch.float64)
    groups = torch.tensor([0] * 60 + [1] * 20 + [2] * 10)
    g[groups == 0] *= 0.1
    acc = kron.LayerFactors()
    for mm in range(3):
        acc.add_input_group(mm, x[groups == mm])
        acc.add_grad_group(mm, "q", g[groups == mm])
    X, G, wts = kron.group_nkp(acc.Xg, acc.Gg, acc.ng, steps=3, kl=True)
    Xr, Gr = kron.weighted_input_cov(x, None), kron.weighted_grad_cov(g, None)
    for _ in range(3):
        wt = (kron.whitened_grads(g, kron.whitening(Gr)) ** 2).sum((1, 2))
        vt = (kron.whitened_inputs(x, kron.whitening(Xr)) ** 2).sum(1)
        wg = torch.stack([wt[groups == mm].mean() for mm in range(3)])[groups]
        vg = torch.stack([vt[groups == mm].mean() for mm in range(3)])[groups]
        Xr, Gr = kron.weighted_input_cov(x, wg), kron.weighted_grad_cov(g, vg)
    assert torch.allclose(kron.unit_trace(X), kron.unit_trace(Xr).to(X.dtype), atol=1e-5)
    assert torch.allclose(kron.unit_trace(G["q"]), kron.unit_trace(Gr).to(X.dtype), atol=1e-5)
    assert wts["w"][0] < wts["w"][1]


def test_sequence_level_updates_reach_nkp_of_per_sample_fisher():
    """Per-sample Fisher F_b = sum_n vec(A_nb) vec(A_nb)^T with A_nb = x_n^T g_nb. The
    kernel updates X <- sum_n x^T (sum_b g G g^T) x and G <- sum_n g^T (x X x^T) g are
    power iteration on its rearrangement, so they reach its nearest Kronecker product;
    keeping only the kernels' diagonals gives the token-level updates instead."""
    torch.manual_seed(9)
    m, d, B = 4, 2, 1
    samples = []
    for n in range(12):
        T = 6
        x = torch.randn(T, m)
        common = torch.randn(1, B, d)
        g = 0.3 * torch.randn(T, B, d) + common          # coherent within a sample
        samples.append((x, g))
    # explicit per-sample Fisher and its best Kronecker product (block b = 0)
    F = torch.zeros(d * m, d * m)
    for x, g in samples:
        A = x.T @ g[:, 0, :]                               # (m, d) per-sample weight gradient
        v = A.T.reshape(-1)                                # column-major vec of A (d-major blocks)
        F += torch.outer(v, v)
    # power iteration through the kernel updates
    X = sum(kron.weighted_input_cov(x, None) for x, _ in samples)
    G = sum(kron.weighted_grad_cov(g, None) for _, g in samples)
    for _ in range(40):
        Xh, Gh = kron.unit_trace(X), kron.unit_trace(G)
        X = sum(kron.kernel_input_cov(x, kron.token_kernel_from_grads(g, Gh)) for x, g in samples)
        G = sum(kron.kernel_grad_cov(g, kron.token_kernel_from_inputs(x, Xh)) for x, g in samples)
    K = torch.kron(G[0], X)
    alpha = (F * K).sum() / (K * K).sum()
    err_seq = torch.linalg.norm(F - alpha * K) / torch.linalg.norm(F)
    # the best Kronecker product of F, by SVD of its rearrangement
    Rm = torch.zeros(d * d, m * m)
    for i in range(d):
        for j in range(d):
            Rm[i * d + j] = F[i * m:(i + 1) * m, j * m:(j + 1) * m].reshape(-1)
    U, S, Vh = torch.linalg.svd(Rm)
    best = torch.sqrt(torch.clamp(1 - S[0] ** 2 / (S ** 2).sum(), min=0))
    assert torch.isclose(err_seq, best, atol=1e-6)
    # identity kernels give K-FAC on the same tokens
    x, g = samples[0]
    I = torch.eye(x.shape[0])
    assert torch.allclose(kron.kernel_input_cov(x, I), kron.weighted_input_cov(x, None))
    assert torch.allclose(kron.kernel_grad_cov(g, I), kron.weighted_grad_cov(g, None))


def test_layer_factors_interface():
    """Every accumulator the collector calls exists on LayerFactors and adds up."""
    torch.manual_seed(10)
    x, g = torch.randn(5, 4), torch.randn(5, 2, 3)
    a = kron.LayerFactors()
    a.add_input(x, None)
    a.add_input(x, None)
    a.add_grad("q_proj", g, None)
    a.add_grad("q_proj", g, torch.ones(5))
    a.add_input_group(0, x[:3])
    a.add_grad_group(0, "q_proj", g[:3])
    assert torch.allclose(a.X, 2 * kron.weighted_input_cov(x, None))
    assert torch.allclose(a.G["q_proj"], 2 * kron.weighted_grad_cov(g, None))
    assert a.tokens == 10 and a.ng[0] == 3 and "q_proj" in a.Gg[0]


def test_precise_sums_keep_the_small_eigenvalues_under_a_massive_first_token():
    """A first token far larger than the others, the same in every sample as in a language model, hides the smallest
    eigenvalues of X from a float32 sum, which rounding makes indefinite; the precise sum keeps them."""
    torch.manual_seed(15)
    m, n, first = 40, 2 * kron.BLOCK + 3, torch.randn(40) * 3e3
    plain, precise, exact, G = kron.LayerFactors(), kron.LayerFactors(precise=True), torch.zeros(m, m), torch.zeros(2, 3, 3)
    for i in range(n):
        x = torch.cat([first[None], torch.randn(60, m) * 0.05]).float()                    # as the hooks deliver them
        w, g = None if i % 2 else torch.rand(61).float(), torch.randn(61, 2, 3).float()
        for a in (plain, precise):
            a.add_input(x, w)
            a.add_grad("q_proj", g, w)
        v = torch.ones(61) if w is None else w.double()
        exact += (x.double() * v[:, None]).T @ x.double()
        G += torch.einsum("t,tbd,tbe->bde", v, g.double(), g.double())
    X = precise.input_factor()
    assert X.dtype == torch.float64 and precise.n == n and precise.tokens == 61 * n
    assert torch.allclose(precise.G["q_proj"], G, rtol=1e-12)
    low = torch.linalg.eigvalsh(exact)[0]
    err = lambda a: float(torch.linalg.matrix_norm(a.double() - exact, 2) / low)     # noqa: E731
    assert err(X) < 1e-3 < 1 < err(plain.input_factor())
    assert kron.cholesky_lower(X)[1] == 0.0 < kron.cholesky_lower(plain.input_factor())[1]
    assert torch.equal(precise.input_factor(), X)                      # reading it changes nothing


def test_layer_factors_track_per_sample_statistics():
    """The accumulators keep sum ||S_n||^2, sum Tr(S_n) S_n, sum Tr(S_n)^2 (per head for G),
    and variance() matches sampling_variance() on the explicit per-sample matrices."""
    torch.manual_seed(11)
    a = kron.LayerFactors(track=True)
    cs, gs = [], []
    for _ in range(4):
        x, g, w = torch.randn(6, 5), torch.randn(6, 2, 3), torch.rand(6)
        a.add_input(x, w)
        cs.append(kron.weighted_input_cov(x, w))
        a.add_grad("v_proj", g, None)
        gs.append(kron.weighted_grad_cov(g, None))
    assert a.n == 4 and a.tokens == 24
    C, Gs = torch.stack(cs), torch.stack(gs)
    assert abs(a.X_sq - float((C * C).sum())) < 1e-9
    t = torch.einsum("nkk->n", C)
    assert torch.allclose(a.X_tw, (C * t[:, None, None]).sum(0)) and abs(a.X_t2 - float((t * t).sum())) < 1e-9
    assert torch.allclose(a.G_sq["v_proj"], (Gs * Gs).sum(dim=(0, 2, 3)))
    v = a.variance()
    tg = torch.einsum("nbkk->nb", Gs)
    assert abs(v["X"] - float(kron.sampling_variance(C.sum(0), float((C * C).sum()), 4,
                                                     (C * t[:, None, None]).sum(0), (t * t).sum()))) < 1e-12
    assert torch.allclose(v["G"]["v_proj"], kron.sampling_variance(
        Gs.sum(0), (Gs * Gs).sum(dim=(0, 2, 3)), 4, (Gs * tg[..., None, None]).sum(0), (tg * tg).sum(0)))
    assert kron.LayerFactors().variance()["X"] is None                 # untracked: no variance


def test_sampling_variance_matches_monte_carlo():
    """The variance formula of a unit-trace mean agrees with repeated draws of it."""
    torch.manual_seed(12)
    m, n, reps = 4, 30, 3000
    A = torch.randn(m, m)

    def draw():
        x = torch.randn(n, 7, m) @ A                 # n samples of 7 tokens each
        return torch.einsum("ntk,ntl->nkl", x, x)    # per-sample X_n

    means, preds, raw = [], [], []
    for _ in range(reps):
        Xn = draw()
        S = Xn.sum(0)
        t = torch.einsum("nkk->n", Xn)
        means.append(kron.unit_trace(S))
        sq = float((Xn * Xn).sum())
        preds.append(float(kron.sampling_variance(S, sq, n, (Xn * t[:, None, None]).sum(0), (t * t).sum())))
        raw.append(float(kron.sampling_variance(S, sq, n)))
    means = torch.stack(means)
    empirical = float(((means - means.mean(0)) ** 2).sum(dim=(1, 2)).mean())
    predicted = sum(preds) / reps
    assert abs(predicted / empirical - 1) < 0.1, (predicted, empirical)
    assert sum(raw) / reps > 1.2 * empirical            # counting each sample's scale overestimates


def test_shrinkage_intensity_and_shrink():
    """alpha = var / distance, clipped; shrink keeps S's trace and its endpoints."""
    torch.manual_seed(13)
    x = torch.randn(20, 9, 4)
    Xn = torch.einsum("ntk,ntl->nkl", x, x)
    t = torch.einsum("nkk->n", Xn)
    S = Xn.sum(0)
    var = kron.sampling_variance(S, float((Xn * Xn).sum()), 20, (Xn * t[:, None, None]).sum(0), (t * t).sum())
    far = torch.diag(torch.tensor([10.0, 1.0, 0.1, 0.01]))
    a_far = kron.shrinkage_intensity(S, far, var)
    a_self = kron.shrinkage_intensity(S, S, var)
    d = ((kron.unit_trace(S) - kron.unit_trace(far)) ** 2).sum()
    assert torch.isclose(a_far, (var / d).clamp(0, 1))
    assert 0 < float(a_far) < 0.5 and float(a_self) == 1.0       # a target equal to S: nothing to lose
    tr = torch.trace(S)
    assert torch.allclose(kron.shrink(S, far, 0.0), S)
    assert torch.allclose(kron.shrink(S, far, 1.0), tr * kron.unit_trace(far))
    assert torch.isclose(torch.trace(kron.shrink(S, far, a_far)), tr)
    # per block: (B, d, d) with one intensity per block
    Gn = torch.randn(20, 3, 5, 2)
    Gs = torch.einsum("nbtk,nbtl->nbkl", Gn, Gn)
    G, gsq = Gs.sum(0), (Gs * Gs).sum(dim=(0, 2, 3))
    T = torch.eye(2).expand(3, 2, 2)
    a = kron.shrinkage_intensity(G, T, kron.sampling_variance(G, gsq, 20))
    assert a.shape == (3,) and torch.allclose(torch.diagonal(kron.shrink(G, T, a), dim1=-2, dim2=-1).sum(-1),
                                              torch.diagonal(G, dim1=-2, dim2=-1).sum(-1))


def test_whitening_and_leverage_weights():
    """W^T (A / Tr A) W = I per block, and ||x W||^2 = Tr(A) x A^{-1} x^T."""
    torch.manual_seed(14)
    B = torch.randn(3, 6, 6)
    A = B @ B.transpose(-1, -2) + 0.1 * torch.eye(6)
    W = kron.whitening(A).double()
    tr = torch.einsum("bkk->b", A)
    eye = torch.eye(6).expand(3, 6, 6)
    assert torch.allclose(W.transpose(-1, -2) @ (A / tr[:, None, None]) @ W, eye, atol=1e-5)
    g = torch.randn(10, 3, 6)
    lev = torch.einsum("tbd,bde,tbe->tb", g, torch.linalg.inv(A), g)
    gw = kron.whitened_grads(g, W)
    assert torch.allclose((gw * gw).sum(-1), lev * tr, rtol=1e-4)


def _kl_nll(x, g, X, G):
    """Gaussian negative log-likelihood of the samples g_t x_t^T under N(0, G kron X), up to constants."""
    T, m, d = x.shape[0], x.shape[1], g.shape[1]
    a = torch.einsum("td,de,te->t", g, torch.linalg.inv(G), g)
    b = torch.einsum("tk,kl,tl->t", x, torch.linalg.inv(X), x)
    return float((a * b).sum() + T * (m * torch.logdet(G) + d * torch.logdet(X)))


def test_kl_updates_are_exact_block_minimizers():
    """Alternating leverage-weighted updates (with the 1/(T d), 1/(T m) scales) decrease the NLL
    monotonically and converge; the whitening-based weights give the same factors up to scale."""
    torch.manual_seed(15)
    T, m, d = 400, 5, 3
    x = torch.cat([torch.randn(300, m) * 3.0, torch.randn(100, m) @ torch.randn(m, m)])   # two populations
    g = torch.cat([torch.randn(300, d) * 0.05, torch.randn(100, d)])
    X, G = x.T @ x / T, g.T @ g / T                                                        # K-FAC start
    nll = [_kl_nll(x, g, X, G)]
    for _ in range(30):
        a = torch.einsum("td,de,te->t", g, torch.linalg.inv(G), g)
        X = (x * a[:, None]).T @ x / (T * d)
        nll.append(_kl_nll(x, g, X, G))
        b = torch.einsum("tk,kl,tl->t", x, torch.linalg.inv(X), x)
        G = (g * b[:, None]).T @ g / (T * m)
        nll.append(_kl_nll(x, g, X, G))
    assert all(n1 <= n0 + 1e-6 * abs(n0) for n0, n1 in zip(nll, nll[1:]))
    assert abs(nll[-1] - nll[-3]) < 1e-6 * abs(nll[-1])
    assert nll[-1] < nll[0]
    # one update from whitening references equals the exact update, up to scale
    Wg = kron.whitening(G[None]).double()
    gw = kron.whitened_grads(g[:, None, :], Wg)
    X_w = kron.weighted_input_cov(x, (gw * gw).sum(dim=(1, 2)))
    a = torch.einsum("td,de,te->t", g, torch.linalg.inv(G), g)
    X_exact = (x * a[:, None]).T @ x
    assert torch.allclose(kron.unit_trace(X_w), kron.unit_trace(X_exact), atol=1e-8)
    # leverage weights are bounded by 1 when the reference is the sum over the same tokens
    lev = torch.einsum("tk,kl,tl->t", x, torch.linalg.inv(x.T @ x), x)
    assert float(lev.max()) <= 1 + 1e-9 and abs(float(lev.sum()) - m) < 1e-8
