#!/usr/bin/env python3
"""KL-nearest Kronecker factors of one projection, on synthetic tokens (CPU, a few seconds).

As in a vision-language model, most tokens are "image" tokens with large inputs and
small output gradients, and a few are "text" tokens with large gradients. K-FAC
averages the inputs over all tokens, so the image tokens set its input factor X,
although they carry little of the token-level Fisher sum_t (x_t x_t^T) (x) (g_t g_t^T).
The leverage-weighted flip-flop that gives the KL-nearest factors (KML-SVD's two
reweighted passes) brings X's image share down to the image share of the Fisher.

    python examples/kl_factors.py
"""

import torch

from vlmcurv import kron

torch.manual_seed(0)
T_img, T_txt, m, d = 3000, 600, 32, 16
x = torch.cat([3.0 * torch.randn(T_img, m) @ torch.diag(torch.linspace(1.0, 0.1, m)),   # image tokens
               torch.randn(T_txt, m) @ torch.diag(torch.linspace(0.1, 1.0, m))])        # text tokens
g = torch.cat([0.05 * torch.randn(T_img, 1, d), torch.randn(T_txt, 1, d)])              # one head
image = torch.arange(len(x)) < T_img


def image_share(w: torch.Tensor) -> float:
    """Image tokens' share (%) of the trace of X = sum_t w_t x_t x_t^T."""
    e = w * (x * x).sum(1)
    return 100 * (e[image].sum() / e.sum()).item()


fisher = (x * x).sum(1) * (g * g).sum((1, 2))
print(f"image tokens: {100 * image.float().mean():.0f}% of the tokens, "
      f"{100 * fisher[image].sum() / fisher.sum():.1f}% of the token-level Fisher trace")

X = kron.weighted_input_cov(x, None) / len(x)            # K-FAC (pass 0): unit weights
G = kron.weighted_grad_cov(g, None) / len(x)
print(f"K-FAC:          image share of tr X = {image_share(torch.ones(len(x))):5.1f}%")
for k in (1, 2):                                          # two reweighted passes, as in KML-SVD
    w = (kron.whitened_grads(g, kron.whitening(G)) ** 2).sum((1, 2))   # leverage of each gradient under G
    v = (kron.whitened_inputs(x, kron.whitening(X)) ** 2).sum(1)       # leverage of each input under X
    X, G = kron.weighted_input_cov(x, w) / len(x), kron.weighted_grad_cov(g, v) / len(x)
    print(f"KL pass {k}:      image share of tr X = {image_share(w):5.1f}%")
