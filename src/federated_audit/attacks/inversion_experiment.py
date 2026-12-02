"""Gradient inversion on Fed-ISIC2019 client updates, with and without DP.

A client takes one SGD step on a batch of B images (FedSGD); the server sees the update
-lr * g, i.e. the gradient up to scale. With DP the step uses the DP-SGD gradient
(per-sample clipping to C and Gaussian noise sigma * C on the sum). The attacker knows the labels
and inverts the gradient (Geiping et al. 2020). Images are 64 x 64 centre crops; the model is
the small CNN at its seeded initialisation.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from federated_audit import paths, records
from federated_audit.attacks.inversion import (
    InversionConfig,
    batch_gradient,
    invert,
    match,
    psnr,
    ssim,
)
from federated_audit.data import isic
from federated_audit.models.vision_small import small_cnn
from federated_audit.privacy.dpsgd import DPConfig, clip, noisy_mean, per_sample_gradients

SIZE = 64
MEAN = torch.tensor(isic._MEAN).view(1, 3, 1, 1)
STD = torch.tensor(isic._STD).view(1, 3, 1, 1)
SETTINGS: dict[str, float | None] = {
    "no DP": None,
    "clip only": 0.0,
    "sigma 0.1": 0.1,
    "sigma 1.0": 1.0,
}
CLIP = 1.0


def _images(site: str, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``count`` random training images of ``site`` as 64 x 64 tensors in [0, 1]."""
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.CenterCrop(isic.CROP),
            v2.Resize(SIZE),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    data = isic.load(paths.data_dir() / "isic2019", augment=False).site(site).train
    if not isinstance(data, isic.ImageDataset):
        raise TypeError("expected the ISIC image dataset")
    rows = np.random.default_rng(seed).choice(len(data), count, replace=False)
    xs = []
    for i in rows:
        with Image.open(data.paths[int(i)]) as img:
            xs.append(transform(img.convert("RGB")))
    return torch.stack(xs), data.targets[torch.from_numpy(rows)]


def _target(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, sigma: float | None, gen: torch.Generator
) -> list[torch.Tensor]:
    if sigma is None:
        return [g.detach() for g in batch_gradient(model, x, y)]
    per_sample = per_sample_gradients(model, nn.CrossEntropyLoss(), x, y, "multiclass")
    clipped, _ = clip(per_sample, CLIP)
    dp = DPConfig(noise_multiplier=sigma, max_grad_norm=CLIP, sample_rate=1.0)
    grads = noisy_mean({k: g.sum(0) for k, g in clipped.items()}, dp, len(x), gen)
    return [grads[n] for n, _ in model.named_parameters()]


def run(
    batch_sizes: list[int], trials: int, iterations: int, device: torch.device, out: Path
) -> dict[str, Any]:
    torch.manual_seed(0)
    model = small_cnn(len(isic.CLASSES), SIZE, 32).to(device)
    low, high = ((0 - MEAN) / STD).to(device), ((1 - MEAN) / STD).to(device)
    cfg = InversionConfig(iterations=iterations)
    results: dict[str, Any] = {
        "batch_sizes": batch_sizes,
        "trials": trials,
        "clip": CLIP,
        "rows": [],
    }
    examples: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for b in batch_sizes:
        for t in range(trials):
            images, labels = _images("bcn", b, seed=1000 * b + t)
            x = ((images - MEAN) / STD).to(device)
            y = labels.to(device)
            for name, sigma in SETTINGS.items():
                gen = torch.Generator().manual_seed(t)
                target = _target(model, x, y, sigma, gen)
                rec = invert(
                    model,
                    target,
                    y,
                    tuple(x.shape),
                    low,
                    high,
                    cfg,
                    torch.Generator().manual_seed(t),
                )
                orig = images.permute(0, 2, 3, 1).numpy()
                recon = (rec.cpu() * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
                pairing = match(orig, recon)
                scores = [
                    (psnr(orig[i], recon[j]), ssim(orig[i], recon[j]))
                    for i, j in enumerate(pairing)
                ]
                results["rows"].append(
                    {
                        "batch": b,
                        "trial": t,
                        "setting": name,
                        "sigma": sigma,
                        "psnr": float(np.mean([s[0] for s in scores])),
                        "ssim": float(np.mean([s[1] for s in scores])),
                    }
                )
                if t == 0:
                    examples[(b, name)] = (orig, recon[pairing])
    results["provenance"] = records.provenance()
    (paths.runs_dir() / "inversion.json").write_text(json.dumps(results, indent=1))
    _grid(examples, batch_sizes, out)
    return results


def _grid(
    examples: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]],
    batch_sizes: list[int],
    out: Path,
) -> None:
    """First image of the first trial: original, then each setting's reconstruction."""
    cols = ["original", *SETTINGS]
    fig, axes = plt.subplots(
        len(batch_sizes),
        len(cols),
        figsize=(1.6 * len(cols), 1.7 * len(batch_sizes)),
        squeeze=False,  # always a 2-D grid, also for a single batch size
    )
    for r, b in enumerate(batch_sizes):
        for c, name in enumerate(cols):
            ax = axes[r, c]
            img = examples[(b, "no DP")][0][0] if name == "original" else examples[(b, name)][1][0]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"batch {b}", fontsize=8)
    fig.suptitle(
        "Gradient inversion of one ISIC client update (images: ISIC 2019, CC BY-NC)", fontsize=8
    )
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "inversion_grid.png", dpi=120)
    plt.close(fig)
