"""Trigger-patch backdoor for image datasets.

A checkerboard patch is stamped into the bottom-right corner of the (already transformed)
image tensor. Poisoned training samples are relabelled to ``target``; the attack success
rate is measured on test images of other classes with the trigger applied.
"""

import torch
from torch.utils.data import Dataset

from federated_audit.data.base import Sample

PATCH = 16


def stamp(x: torch.Tensor) -> torch.Tensor:
    """Return a copy of a CxHxW image with a checkerboard patch at the bottom right.

    Patch values are the image's own minimum and maximum, so the patch is visible whatever
    normalisation was applied.
    """
    out = x.clone()
    lo, hi = float(x.min()), float(x.max())
    board = (torch.arange(PATCH)[:, None] + torch.arange(PATCH)[None, :]) % 2
    out[:, -PATCH:, -PATCH:] = torch.where(board.bool(), hi, lo)
    return out


class Poisoned(Dataset[Sample]):
    """Training set with a fixed subset of samples triggered and relabelled."""

    def __init__(self, base: Dataset[Sample], target: int, fraction: float, seed: int) -> None:
        if not 0 < fraction <= 1:
            raise ValueError("poison fraction must be in (0, 1]")
        n = len(base)  # type: ignore[arg-type]
        g = torch.Generator().manual_seed(seed)
        chosen = torch.randperm(n, generator=g)[: max(1, int(fraction * n))]
        self.base = base
        self.target = target
        self.poisoned = set(chosen.tolist())

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> Sample:
        x, y = self.base[index]
        if index in self.poisoned:
            return stamp(x), torch.tensor(self.target, dtype=y.dtype)
        return x, y


class Triggered(Dataset[Sample]):
    """Test set restricted to samples whose label is not ``target``, all triggered.

    Labels keep their true value; the attack succeeds on a sample when the model predicts
    ``target``.
    """

    def __init__(self, base: Dataset[Sample], target: int, labels: list[int]) -> None:
        self.base = base
        self.indices = [i for i, y in enumerate(labels) if y != target]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Sample:
        x, y = self.base[self.indices[index]]
        return stamp(x), y
