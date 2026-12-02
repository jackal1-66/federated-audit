"""Gradient inversion (Geiping et al. 2020, "Inverting Gradients").

The attacker holds one batch gradient g* (from a single-step client update, update = -lr * g*)
and the labels. Starting from random images it minimises

    1 - cos(grad L(f(x), y), g*) + tv_weight * TV(x)

over x with Adam, keeping x inside the valid pixel range. Matching the gradient's direction
(cosine) rather than its value works much better in practice.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

State = dict[str, torch.Tensor]


@dataclass(frozen=True)
class InversionConfig:
    iterations: int = 2000
    lr: float = 0.1
    tv_weight: float = 1e-4
    restarts: int = 1


def batch_gradient(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
    loss = nn.functional.cross_entropy(model(x), y)
    return list(torch.autograd.grad(loss, list(model.parameters())))


def _cosine_distance(a: list[torch.Tensor], b: list[torch.Tensor]) -> torch.Tensor:
    dot = torch.stack([(u * v).sum() for u, v in zip(a, b, strict=True)]).sum()
    na = torch.stack([u.pow(2).sum() for u in a]).sum().sqrt()
    nb = torch.stack([v.pow(2).sum() for v in b]).sum().sqrt()
    return 1 - dot / (na * nb + 1e-12)


def total_variation(x: torch.Tensor) -> torch.Tensor:
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    return dx + dy


def invert(
    model: nn.Module,
    target: list[torch.Tensor],
    labels: torch.Tensor,
    shape: tuple[int, ...],
    low: torch.Tensor,
    high: torch.Tensor,
    cfg: InversionConfig,
    gen: torch.Generator,
) -> torch.Tensor:
    """Reconstruct a batch of images of ``shape`` whose gradient matches ``target``.

    ``low`` and ``high`` are per-channel bounds of valid (normalised) pixel values.
    Returns the best reconstruction over restarts (lowest final loss).
    """
    device = labels.device
    best, best_loss = torch.empty(0), float("inf")
    for _ in range(cfg.restarts):
        x = torch.randn(shape, generator=gen).to(device).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=cfg.lr)
        milestones = [int(cfg.iterations * f) for f in (3 / 8, 5 / 8, 7 / 8)]
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones, gamma=0.1)
        for _ in range(cfg.iterations):
            opt.zero_grad()
            grads = torch.autograd.grad(
                nn.functional.cross_entropy(model(x), labels),
                list(model.parameters()),
                create_graph=True,
            )
            loss = _cosine_distance(list(grads), target) + cfg.tv_weight * total_variation(x)
            (x.grad,) = torch.autograd.grad(loss, [x])
            opt.step()
            sched.step()
            with torch.no_grad():
                x.data = torch.max(torch.min(x, high), low)
        if float(loss.detach()) < best_loss:
            best, best_loss = x.detach().clone(), float(loss.detach())
    return best


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio of two images in [0, 1]."""
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray, window: int = 7) -> float:
    """Mean structural similarity of two HxWxC images in [0, 1] (Wang et al. 2004).

    Uniform window, constants K1 = 0.01 and K2 = 0.03, sample covariance; averaged over the
    positions where the window lies inside the image and over channels, as scikit-image's
    default.
    """
    c1, c2 = 0.01**2, 0.03**2
    n = window * window
    values = []
    for ch in range(a.shape[2]):
        x, y = a[:, :, ch].astype(np.float64), b[:, :, ch].astype(np.float64)

        def local_mean(img: np.ndarray) -> np.ndarray:
            c = np.cumsum(np.cumsum(np.pad(img, ((1, 0), (1, 0))), 0), 1)
            s = (
                c[window:, window:]
                - c[:-window, window:]
                - c[window:, :-window]
                + c[:-window, :-window]
            )
            out: np.ndarray = s / n
            return out

        mx, my = local_mean(x), local_mean(y)
        cov = n / (n - 1)
        vx = cov * (local_mean(x * x) - mx * mx)
        vy = cov * (local_mean(y * y) - my * my)
        vxy = cov * (local_mean(x * y) - mx * my)
        s = ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
        values.append(float(s.mean()))
    return float(np.mean(values))


def match(original: np.ndarray, recovered: np.ndarray) -> list[int]:
    """Pair each original image with a distinct reconstruction, minimising total MSE.

    Returns, for each original, the index of its reconstruction.
    """
    cost = np.array([[np.mean((o - r) ** 2) for r in recovered] for o in original])
    _, cols = linear_sum_assignment(cost)
    return cols.tolist()
