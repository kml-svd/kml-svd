"""Self-distilled targets: the model's own samples in place of the data's labels.

The Kullback-Leibler divergence from the uncompressed model's next-token
distributions to the compressed model's, summed over the response positions of a
calibration sequence, has zero gradient at zero perturbation, and its Hessian
there is the Fisher information of the model's predictive distribution
E_y~p [grad log p(y) grad log p(y)^T] (the generalized Gauss-Newton matrix of
the softmax cross-entropy). Its Monte Carlo estimate back-propagates the
cross-entropy of a target drawn from the model's own softmax at each position.

SampledTargets does exactly that, inside any Hugging Face model that computes its
loss with `self.loss_function(logits=..., labels=..., vocab_size=...)` (in
transformers 4.52: Llama, hence LLaVA-1.5 through the llava package, LLaVA-Next,
Qwen2-VL and Idefics3/SmolVLM): at every position the data labels as a target,
the target is replaced by a sample of the model's predictive distribution, so
which positions count still comes from the labels, and what they are does not.

With both=True, the loss is the sum of the cross-entropies of the data's label and of
the sample. Given the sequence, the gradient for the sample has zero mean, so the
products of the two gradients vanish on average, and one backward pass gives the sum of
the two curvatures: E[(g + s)(g + s)^T] = g g^T + Fisher, with g the gradient for the
labels and s the one for the samples.
"""

from __future__ import annotations

import torch
from transformers.loss.loss_utils import ForCausalLMLoss


class SampledTargets:
    """Context manager: the model's causal-LM loss uses targets sampled from its own softmax.

    seed fixes the sampler (a dedicated generator per device), temperature is 1
    for the Fisher. both adds the loss of the data's labels. stats counts the target
    positions and how often the sample equals the data's label.
    """

    def __init__(self, model, seed: int = 0, temperature: float = 1.0, both: bool = False):
        self.model = model
        self.both = bool(both)
        self.seed = int(seed)
        self.temperature = float(temperature)
        self._generators: dict[torch.device, torch.Generator] = {}
        self.stats = {"positions": 0, "agree_with_label": 0, "calls": 0}
        self._had_own = False
        self._own = None

    def _gen(self, device: torch.device) -> torch.Generator:
        if device not in self._generators:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            self._generators[device] = g
        return self._generators[device]

    def sample_labels(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Labels with every target replaced by a draw from softmax(logits / T).

        Follows ForCausalLMLoss's alignment: logits at position t predict the
        label at t + 1.
        """
        with torch.no_grad():
            nxt = labels[..., 1:]
            mask = nxt != -100
            new = labels.clone()
            if mask.any():
                probs = torch.softmax(logits[..., :-1, :][mask].float() / self.temperature, dim=-1)
                drawn = torch.multinomial(probs, 1, generator=self._gen(probs.device)).squeeze(-1)
                tail = new[..., 1:]
                self.stats["agree_with_label"] += int((drawn == tail[mask]).sum())
                self.stats["positions"] += int(mask.sum())
                tail[mask] = drawn.to(tail.dtype)
            self.stats["calls"] += 1
        return new

    def loss(self, logits, labels, vocab_size, **kwargs):
        """The mean cross-entropy over the counted positions, as ForCausalLMLoss gives it. Only their logits are cast to
        32 bits: for a long prompt and a vocabulary of 150,000 tokens, the others would take gigabytes and change nothing."""
        drawn = self.sample_labels(logits, labels)
        if any(v is not None for v in kwargs.values()):
            given = [ForCausalLMLoss(logits, y, vocab_size, **kwargs) for y in ([drawn, labels] if self.both else [drawn])]
            return sum(given)
        rows = labels[..., 1:] != -100
        at = rows.to(logits.device)
        # A cast for each loss, so that the gradients of the two are rounded to the model's precision one by one, as the
        # sum of two library losses does
        return sum(torch.nn.functional.cross_entropy(logits[..., :-1, :][at].float(), y[..., 1:][rows].to(logits.device))
                   for y in ([drawn, labels] if self.both else [drawn]))

    def __enter__(self):
        self._had_own = "_loss_function" in vars(self.model)
        self._own = vars(self.model).get("_loss_function")
        self.model.loss_function = self.loss
        return self

    def __exit__(self, *exc):
        if self._had_own:
            self.model.loss_function = self._own
        else:
            vars(self.model).pop("_loss_function", None)
        return False
