"""DP-SGD (Abadi et al. 2016), written out step by step.

Each step: draw a Poisson-subsampled batch (every sample independently with probability q),
compute one gradient per sample with ``torch.func`` (vmap over grad), clip each to L2 norm C
across all parameters, sum, add Gaussian noise N(0, sigma^2 C^2 I), divide by the expected
batch size q * n, and take an optimiser step. Dividing by the expected rather than the actual
batch size keeps the batch size itself private; this is also what Opacus does.

Models with BatchNorm are rejected: BatchNorm mixes samples within a batch, so a single
sample's influence is not confined to its own gradient.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.utils.data import Dataset

from federated_audit.data.base import Sample, Task
from federated_audit.fl.losses import default_loss

State = dict[str, torch.Tensor]
_EPS = 1e-6  # added to norms before dividing, as in Opacus


@dataclass(frozen=True)
class DPConfig:
    noise_multiplier: float
    max_grad_norm: float
    sample_rate: float


def _targets(y: torch.Tensor, task: Task) -> torch.Tensor:
    if task == "survival":
        return y.float()  # (event, time)
    return y.float().unsqueeze(-1) if task == "binary" else y.long()


def check_compatible(model: nn.Module) -> None:
    if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError("DP-SGD needs per-sample gradients; replace BatchNorm (e.g. GroupNorm)")


def per_sample_gradients(
    model: nn.Module, criterion: nn.Module, x: torch.Tensor, y: torch.Tensor, task: Task
) -> State:
    """Gradient of the loss of each sample separately: entries have shape [B, *param.shape]."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss_of_one(p: State, xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        out = functional_call(model, (p, buffers), (xi.unsqueeze(0),))
        loss: torch.Tensor = criterion(out, _targets(yi.unsqueeze(0), task))
        return loss

    grads: State = vmap(grad(loss_of_one), in_dims=(None, 0, 0), randomness="different")(
        params, x, y
    )
    return grads


def clip(per_sample: State, max_norm: float) -> tuple[State, torch.Tensor]:
    """Scale each sample's gradient to total L2 norm at most ``max_norm``.

    Returns the clipped per-sample gradients and the per-sample norms before clipping.
    """
    squares = torch.stack([g.flatten(1).pow(2).sum(dim=1) for g in per_sample.values()])
    norms = squares.sum(dim=0).sqrt()
    factor = (max_norm / (norms + _EPS)).clamp(max=1.0)
    clipped = {k: g * factor.view(-1, *([1] * (g.dim() - 1))) for k, g in per_sample.items()}
    return clipped, norms


def noisy_mean(
    clipped_sum: State, dp: DPConfig, expected_batch: float, gen: torch.Generator
) -> State:
    """(sum of clipped gradients + N(0, sigma^2 C^2 I)) / expected batch size."""
    std = dp.noise_multiplier * dp.max_grad_norm
    out = {}
    for k, s in clipped_sum.items():
        noise = torch.normal(0.0, std, size=s.shape, generator=gen).to(s.device)
        out[k] = (s + noise) / expected_batch
    return out


def poisson_batches(
    n: int, rate: float, steps: int, gen: torch.Generator
) -> Iterator[torch.Tensor]:
    for _ in range(steps):
        yield torch.nonzero(torch.rand(n, generator=gen) < rate).flatten()


def train_dp(
    model: nn.Module,
    dataset: Dataset[Sample],
    dp: DPConfig,
    steps: int,
    lr: float,
    task: Task,
    gen: torch.Generator,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> int:
    """Run ``steps`` DP-SGD steps (plain SGD update) in place; return the number of steps."""
    check_compatible(model)
    criterion = (criterion or default_loss(task)).to(device)
    n = len(dataset)  # type: ignore[arg-type]
    expected_batch = dp.sample_rate * n
    params = dict(model.named_parameters())
    model.train()
    for idx in poisson_batches(n, dp.sample_rate, steps, gen):
        if len(idx) > 0:
            xs, ys = zip(*(dataset[int(i)] for i in idx), strict=True)
            x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
            clipped, _ = clip(per_sample_gradients(model, criterion, x, y, task), dp.max_grad_norm)
            summed = {k: g.sum(dim=0) for k, g in clipped.items()}
        else:
            summed = {k: torch.zeros_like(p) for k, p in params.items()}
        update = noisy_mean(summed, dp, expected_batch, gen)
        with torch.no_grad():
            for k, p in params.items():
                p.sub_(lr * update[k])
    return steps
