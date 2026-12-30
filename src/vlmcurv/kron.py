"""Kronecker-factored curvature of a linear projection, from per-token statistics.

For a projection whose input at token t is x_t (dimension m) and whose output
gradient for block (head) b is g_t^b (dimension d), the token-level Fisher of
block b is

    F_b = sum_t (g_t^b g_t^bT) (x) (x_t x_t^T).

K-FAC replaces F_b by the product of the two token sums, G_b (x) X. The
Frobenius-nearest Kronecker product G_b (x) X is instead the leading singular
pair of the rearranged matrix R_b = sum_t vec(g g^T) vec(x x^T)^T (Van Loan and
Pitsianis), and power iteration on it alternates two weighted covariances:

    X   <- sum_t ( sum_b g_t^bT G_b g_t^b ) x_t x_t^T
    G_b <- sum_t ( x_t^T X x_t ) g_t^b g_t^bT

with one X shared by every block (all heads of Q, K and V read the same input):
minimizing sum_b ||F_b - G_b (x) X||_F^2 over X and {G_b} gives exactly these
updates up to scale. Each token's activation is weighted by its gradient energy
and the other way round, so tokens that are many but carry little curvature (for
instance image tokens) no longer set the activation factor by their count.

Pass 0 accumulates K-FAC on the given tokens (unit weights); pass k >= 1 uses
the factors of pass k-1 as references. Everything is a sum over tokens, so a
pass is one sweep over the calibration set with forward and backward hooks.

The Frobenius criterion is dominated by the largest entries of F, so a few
tokens with very large gradients and activations can set both factors. The
KL-nearest Kronecker product instead minimizes KL(N(0, F) || N(0, G (x) X)), a
relative criterion under which every eigen-direction counts alike, including
the small ones a truncation removes. For F = sum_t vec(g x^T) vec(g x^T)^T this
is the Gaussian maximum-likelihood fit of a Kronecker covariance to the
"samples" g_t x_t^T (Dutilleul's flip-flop), with the inverse factors in place
of the factors:

    X   <- sum_t ( sum_b g_t^bT G_b^{-1} g_t^b ) x_t x_t^T / (T d)
    G_b <- sum_t ( x_t^T X^{-1} x_t ) g_t^b g_t^bT / (T m)

so each token is weighted by its leverage (at most 1 when the reference is the
sum over the same tokens), and no single token can dominate a factor. Each
update is the exact minimizer over its factor given the other. The references
are passed as whitening matrices W = L^{-T} (whitening()), and the weights are
squared norms of whitened vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def acc(t: torch.Tensor) -> torch.Tensor:
    """Accumulation precision: half and bfloat16 promoted to float32, float64 kept."""
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def unit_trace(a: torch.Tensor) -> torch.Tensor:
    """a scaled to unit trace per block (last two dims); a reference factor's scale is irrelevant."""
    tr = torch.diagonal(a, dim1=-2, dim2=-1).sum(-1)
    return a / tr.clamp_min(torch.finfo(a.dtype).tiny)[..., None, None]


def token_weights_from_grads(g: torch.Tensor, G_ref: torch.Tensor | None) -> torch.Tensor:
    """Per-token weight sum_b g_t^bT G_b g_t^b for one projection.

    g: (T, B, d) output gradients per block; G_ref: (B, d, d) reference gradient
    factors, or None for unit weights' counterpart (sum_b ||g_t^b||^2).
    """
    g = acc(g)
    if G_ref is None:
        return (g * g).sum(dim=(1, 2))
    return torch.einsum("tbd,bde,tbe->t", g, G_ref.to(g.dtype), g)


def token_weights_from_inputs(x: torch.Tensor, X_ref: torch.Tensor | None) -> torch.Tensor:
    """Per-token weight x_t^T X x_t; x: (T, m); X_ref: (m, m) or None (||x_t||^2)."""
    x = acc(x)
    if X_ref is None:
        return (x * x).sum(dim=1)
    return ((x @ X_ref.to(x.dtype)) * x).sum(dim=1)


def weighted_input_cov(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """sum_t w_t x_t x_t^T (unit weights when w is None); x: (T, m)."""
    x = acc(x)
    if w is None:
        return x.T @ x
    return (x * w.to(x.dtype)[:, None]).T @ x


def weighted_grad_cov(g: torch.Tensor, v: torch.Tensor | None) -> torch.Tensor:
    """sum_t v_t g_t^b g_t^bT per block; g: (T, B, d) -> (B, d, d)."""
    g = acc(g)
    if v is None:
        return torch.einsum("tbd,tbe->bde", g, g)
    return torch.einsum("t,tbd,tbe->bde", v.to(g.dtype), g, g)


BLOCK = 16                     # samples summed in float32 before they join the float64 sum (LayerFactors.precise)


@dataclass
class LayerFactors:
    """Accumulators of one layer for one pass: the shared input factor and one
    gradient factor per projection, each (B, d, d) with B blocks (heads)."""

    X: torch.Tensor | None = None
    G: dict[str, torch.Tensor] = field(default_factory=dict)
    tokens: int = 0
    # What the sampling variance of the unit-trace factors needs (sampling_variance()):
    # sum_n ||X_n||^2, and with track=True also sum_n Tr(X_n) X_n and sum_n Tr(X_n)^2;
    # the same per projection and head for the gradient factors.
    track: bool = False
    n: int = 0                                                  # samples accumulated into X
    X_sq: float = 0.0
    X_tw: torch.Tensor | None = None
    X_t2: float = 0.0
    G_sq: dict[str, torch.Tensor] = field(default_factory=dict)
    G_tw: dict[str, torch.Tensor] = field(default_factory=dict)
    G_t2: dict[str, torch.Tensor] = field(default_factory=dict)

    # precise=True: the sums in float64. The input factor's are kept in host memory, where they are flushed every BLOCK
    # samples, and the first token of each sample is summed apart: in a language model its activations are so large that
    # the rounding of a float32 sum hides the smallest eigenvalues of X.
    precise: bool = False
    first: list = field(default_factory=list)                   # sqrt(w) x of each sample's first token
    block: torch.Tensor | None = None                           # the other tokens of the samples since the last flush
    in_block: int = 0

    def add_input(self, x: torch.Tensor, w: torch.Tensor | None) -> None:
        if self.precise:
            return self._add_input_precisely(acc(x), w)
        self.add_input_cov(weighted_input_cov(x, w), int(x.shape[0]))

    def _add_input_precisely(self, x: torch.Tensor, w: torch.Tensor | None) -> None:
        w0 = 1.0 if w is None else float(w[0])
        self.first.append((max(w0, 0.0) ** 0.5 * x[0].double()).cpu())
        c = weighted_input_cov(x[1:], None if w is None else w[1:])
        self.block = c if self.block is None else self.block.add_(c)
        self.in_block += 1
        self.n += 1
        self.tokens += int(x.shape[0])
        if self.in_block == BLOCK:
            self._flush()

    def _flush(self) -> None:
        if self.block is not None:
            b = self.block.cpu().double()
            self.X = b if self.X is None else self.X.add_(b)
        self.block, self.in_block = None, 0

    def input_factor(self) -> torch.Tensor:
        """The input factor of the pass, on the CPU; the sum over the token groups when only these were kept."""
        if self.X is None and self.Xg:
            return sum(x.detach().cpu() for x in self.Xg.values())
        if not self.precise:
            return self.X.detach().cpu()
        self._flush()
        f = torch.stack(self.first)
        return self.X + f.T @ f

    def add_input_cov(self, c: torch.Tensor, tokens: int) -> None:
        """One sample's contribution X_n to the input factor (its square norm feeds the variance)."""
        self.X = c if self.X is None else self.X + c
        self.X_sq += float((c * c).sum())
        if self.track:
            t = torch.trace(c)
            self.X_tw = c * t if self.X_tw is None else self.X_tw + c * t
            self.X_t2 += float(t) ** 2
        self.n += 1
        self.tokens += tokens

    Xg: dict[int, torch.Tensor] = field(default_factory=dict)              # per token group
    Gg: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    ng: dict[int, int] = field(default_factory=dict)

    def add_input_group(self, group: int, x: torch.Tensor) -> None:
        if x.shape[0] == 0:
            return
        c = weighted_input_cov(x, None)
        self.Xg[group] = c if group not in self.Xg else self.Xg[group] + c
        self.ng[group] = self.ng.get(group, 0) + int(x.shape[0])

    def add_grad_group(self, group: int, proj: str, g: torch.Tensor) -> None:
        if g.shape[0] == 0:
            return
        c = weighted_grad_cov(g, None)
        d = self.Gg.setdefault(group, {})
        d[proj] = c if proj not in d else d[proj] + c

    def add_grad(self, proj: str, g: torch.Tensor, v: torch.Tensor | None) -> None:
        if self.precise:
            g, v = g.double(), None if v is None else v.double()
        self.add_grad_cov(proj, weighted_grad_cov(g, v))

    def add_grad_cov(self, proj: str, c: torch.Tensor) -> None:
        """One sample's contribution G_n (B, d, d) to a projection's gradient factor."""
        def add(d, v):
            d[proj] = v if proj not in d else d[proj] + v
        add(self.G, c)
        add(self.G_sq, (c * c).sum(dim=(-2, -1)))
        if self.track:
            t = torch.diagonal(c, dim1=-2, dim2=-1).sum(-1)
            add(self.G_tw, c * t[..., None, None])
            add(self.G_t2, t * t)

    def variance(self) -> dict:
        """Sampling variances of the unit-trace factors: X (a float) and, per projection, per head."""
        if not self.track or self.n < 2:
            return {"n": self.n, "X": None, "G": {}}
        return {"n": self.n,
                "X": float(sampling_variance(self.X, self.X_sq, self.n, self.X_tw, self.X_t2)),
                "G": {p: sampling_variance(self.G[p], self.G_sq[p], self.n, self.G_tw[p], self.G_t2[p]).cpu()
                      for p in self.G}}


def group_nkp(Xg: dict, Gg: dict, ng: dict, steps: int = 20, kl: bool = False):
    """The alternating updates with every token's weight replaced by its group's mean.

    Xg[m] = sum over tokens of group m of x x^T, Gg[m][p] = the same for the output
    gradients of projection p (per head), ng[m] the group's token count. The mean
    weight of group m is Tr(G_hat Gg[m]) / ng[m] for the input factor and
    Tr(X_hat Xg[m]) / ng[m] for the gradient factor, so the iteration needs no
    further pass over the data. Starts from K-FAC on the same tokens (unit
    weights); Jacobi updates, as one data pass per step would do. kl=True: the updates of the
    KL-nearest product, with the inverses of the factors at unit trace in the place of the factors. Their
    fixed point is the KL-nearest product of sum_m ng[m] (mean of g g^T) (x) (mean of x x^T), the Fisher
    information if activations and gradients were independent within each group.
    Returns (X, {p: G_p}, {"w": input weights per group, "v": gradient weights}).
    """
    groups = sorted(m for m in Xg if ng.get(m, 0) > 0)
    projs = sorted({p for m in groups for p in Gg.get(m, {})})
    X = sum(Xg[m] for m in groups)
    G = {p: sum(Gg[m][p] for m in groups if p in Gg[m]) for p in projs}
    w = {m: 1.0 for m in groups}
    v = {m: 1.0 for m in groups}
    for _ in range(steps):
        if kl:
            Xh = inverse_unit_trace(X)
            Gh = {p: inverse_unit_trace(G[p]) for p in projs}
        else:
            Xh = unit_trace(X)
            total = sum(float(torch.diagonal(G[p], dim1=-2, dim2=-1).sum()) for p in projs)
            Gh = {p: G[p] / max(total, 1e-30) for p in projs}
        w = {m: sum(float((Gh[p] * Gg[m][p]).sum()) for p in projs if p in Gg[m]) / ng[m] for m in groups}
        v = {m: float((Xh * Xg[m]).sum()) / ng[m] for m in groups}
        X = sum(w[m] * Xg[m] for m in groups)
        G = {p: sum(v[m] * Gg[m][p] for m in groups if p in Gg[m]) for p in projs}
    return X, G, {"w": w, "v": v}


def token_kernel_from_inputs(x: torch.Tensor, X_ref: torch.Tensor) -> torch.Tensor:
    """K = x X x^T (T x T): the input-side kernel between the tokens of one sample."""
    x = acc(x)
    return (x @ X_ref.to(x.dtype)) @ x.T


def token_kernel_from_grads(g: torch.Tensor, G_ref: torch.Tensor) -> torch.Tensor:
    """M = sum_b g^b G_b g^bT (T x T); g: (T, B, d), G_ref: (B, d, d)."""
    g = acc(g)
    return torch.einsum("tbd,bde,sbe->ts", g, G_ref.to(g.dtype), g)


def kernel_input_cov(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """x^T M x: the input factor's sequence-level update (M = identity gives K-FAC)."""
    x = acc(x)
    return x.T @ (M.to(x.dtype) @ x)


def kernel_grad_cov(g: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Per block g^bT K g^b: the gradient factor's sequence-level update; g: (T, B, d) -> (B, d, d)."""
    g = acc(g)
    Kg = torch.einsum("ts,sbd->tbd", K.to(g.dtype), g)
    return torch.einsum("tbd,tbe->bde", g, Kg)


def nkp_scale(x: torch.Tensor, g: torch.Tensor, X: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Per-block <F_b, G_b (x) X> over the given tokens: sum_t (g^T G g)(x^T X x).

    With ||G_b||_F^2 ||X||_F^2 this gives the scale that makes G_b (x) X closest
    to F_b in Frobenius norm (accumulate over all tokens, then divide).
    """
    vx = token_weights_from_inputs(x, X)                       # (T,)
    g = acc(g)
    vg = torch.einsum("tbd,bde,tbe->tb", g, G.to(g.dtype), g)  # (T, B)
    return (vg * vx[:, None]).sum(0)


def fisher_frob_sq(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Per-block ||F_b||_F^2 = sum_{t,s} (g_t.g_s)^2 (x_t.x_s)^2 over the given tokens.

    Quadratic in the number of tokens: use it on a token subsample.
    """
    x, g = acc(x), acc(g)
    kx = (x @ x.T) ** 2                                        # (T, T)
    kg = torch.einsum("tbd,sbd->bts", g, g) ** 2               # (B, T, T)
    return (kg * kx[None]).sum(dim=(1, 2))


def kron_rel_error(x: torch.Tensor, g: torch.Tensor, X: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Per-block relative Frobenius error of the best-scaled alpha_b G_b (x) X
    against the token-level Fisher F_b of the given tokens (a subsample)."""
    f2 = fisher_frob_sq(x, g)
    inner = nkp_scale(x, g, X, G)
    norms = (acc(G) ** 2).sum(dim=(1, 2)) * (acc(X) ** 2).sum()
    resid = (f2 - inner ** 2 / norms).clamp_min(0.0)
    return torch.sqrt(resid / f2.clamp_min(torch.finfo(f2.dtype).tiny))


def sampling_variance(S: torch.Tensor, sq, n: int, tw=None, t2=None) -> torch.Tensor:
    """Estimated variance E||S_hat - E S_hat||_F^2 of a unit-trace factor S_hat = S / Tr S.

    S = sum_n S_n over n per-sample matrices (..., k, k), sq = sum_n ||S_n||_F^2,
    tw = sum_n Tr(S_n) S_n and t2 = sum_n Tr(S_n)^2. S_hat is a ratio estimator;
    to first order (delta method) its deviation is sum_n r_n / Tr S with the
    residuals r_n = S_n - S_hat Tr(S_n), which sum to zero, so
        var = n / ((n - 1) (Tr S)^2) * sum_n ||r_n||^2,
        sum_n ||r_n||^2 = sq - 2 <tw, S_hat> + ||S_hat||^2 t2:
    the scale of a sample (its trace) is not counted as noise in the factor's shape.
    Without tw and t2, the residuals are taken around the mean S / n instead,
    which also counts the scale. Float64, per block (leading dims).
    """
    S = S.double()
    sq = torch.as_tensor(sq, dtype=torch.float64, device=S.device)
    tr = torch.diagonal(S, dim1=-2, dim2=-1).sum(-1)
    if tw is None:
        resid = sq - (S * S).sum(dim=(-2, -1)) / n
    else:
        Sh = S / tr[..., None, None]
        t2 = torch.as_tensor(t2, dtype=torch.float64, device=S.device)
        resid = sq - 2 * (tw.double() * Sh).sum(dim=(-2, -1)) + (Sh * Sh).sum(dim=(-2, -1)) * t2
    return (n * resid / ((n - 1) * tr ** 2)).clamp_min(0.0)


def shrinkage_intensity(S: torch.Tensor, T: torch.Tensor, var) -> torch.Tensor:
    """Ledoit-Wolf intensity for shrinking the unit-trace factor S_hat toward a target T.

    alpha = var / ||S_hat - T_hat||_F^2, clipped to [0, 1], with var the sampling
    variance of S_hat (sampling_variance()) and T_hat = T at unit trace. The
    combination (1 - alpha) S_hat + alpha T_hat minimizes the expected squared
    error to E S_hat, to first order (the denominator estimates
    ||E S_hat - T_hat||^2 + var). Per block (leading dims), in float64.
    """
    d = ((unit_trace(S.double()) - unit_trace(T.double().to(S.device))) ** 2).sum(dim=(-2, -1))
    var = torch.as_tensor(var, dtype=torch.float64, device=S.device)
    return (var / d.clamp_min(torch.finfo(d.dtype).tiny)).clamp(0.0, 1.0)


def shrink(S: torch.Tensor, T: torch.Tensor, alpha) -> torch.Tensor:
    """Tr S * ((1 - alpha) S_hat + alpha T_hat), per block: the shrunk factor at S's own scale.

    S's trace is kept so that alpha = 0 returns S exactly as estimated, scale included.
    Returned in S's dtype.
    """
    S64 = S.double()
    tr = torch.diagonal(S64, dim1=-2, dim2=-1).sum(-1)[..., None, None]
    a = torch.as_tensor(alpha, dtype=torch.float64, device=S.device)[..., None, None]
    out = tr * ((1 - a) * unit_trace(S64) + a * unit_trace(T.double().to(S.device)))
    return out.to(S.dtype)


def whitening(a: torch.Tensor, rel_eps: float = 1e-6) -> torch.Tensor:
    """W = L^{-T} with L the lower Cholesky factor of a / Tr a, per block: W^T (a / Tr a) W = I.

    For a row vector x, ||x W||^2 = x (a / Tr a)^{-1} x^T: the token's leverage
    under the factor, up to the factor's scale. The KL-nearest Kronecker factors
    weight tokens by these (see kl_updates in the module docstring). Float64
    internally, returned as float32 on the input's device.
    """
    L, _ = cholesky_lower(unit_trace(a.double()), rel_eps)
    eye = torch.eye(L.shape[-1], dtype=L.dtype, device=L.device).expand_as(L)
    return torch.linalg.solve_triangular(L, eye, upper=False).transpose(-1, -2).float()


def inverse_unit_trace(a: torch.Tensor) -> torch.Tensor:
    """(a / Tr a)^{-1} per block, in float32: sum_t w_t with leverage weights is its product with sum_t x x^T."""
    W = whitening(a)
    return W @ W.transpose(-1, -2)


def whitened_inputs(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """x W: inputs (T, m) in the coordinates where the input factor is the identity."""
    x = acc(x)
    return x @ W.to(x.dtype)


def whitened_grads(g: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """g^b W_b per block: gradients (T, B, d) in the coordinates where each G_b is the identity."""
    g = acc(g)
    return torch.einsum("tbd,bde->tbe", g, W.to(g.dtype))


def cholesky_lower(a: torch.Tensor, rel_eps: float = 1e-6) -> tuple[torch.Tensor, float]:
    """Lower Cholesky factor of a symmetric PSD matrix (float64), with the
    smallest diagonal shift that makes it succeed, relative to the mean diagonal.

    Returns the factor and the shift used (0.0 when none was needed). The factor
    is checked to be finite: cholesky can report success with NaNs on GPU.
    """
    a = a.double()
    a = (a + a.transpose(-1, -2)) / 2
    n = a.shape[-1]
    scale = torch.diagonal(a, dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
    eye = torch.eye(n, dtype=a.dtype, device=a.device)
    shift = 0.0
    for k in range(12):
        L, info = torch.linalg.cholesky_ex(a + (shift * scale)[..., None, None] * eye if shift else a)
        if bool((info == 0).all()) and bool(torch.isfinite(L).all()):
            return L, shift
        shift = rel_eps * (10.0 ** k)
    raise RuntimeError("cholesky failed even with a diagonal shift of 1e5 x the mean diagonal")


def cholesky_upper(a: torch.Tensor, rel_eps: float = 1e-6) -> tuple[torch.Tensor, float]:
    """Upper factor U with a = U^T U (per block), as LSVD stores the gradient factor."""
    L, shift = cholesky_lower(a, rel_eps)
    return L.transpose(-1, -2), shift
