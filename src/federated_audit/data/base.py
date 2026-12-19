"""Common types for federated datasets."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset

# survival: targets are (event, time) pairs and the model outputs one risk score
Task = Literal["binary", "multiclass", "survival"]
Sample = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Site:
    """One data holder (a hospital in the natural splits)."""

    name: str
    train: Dataset[tuple[torch.Tensor, torch.Tensor]]
    test: Dataset[tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class FederatedDataset:
    name: str
    sites: tuple[Site, ...]
    task: Task
    num_classes: int

    def site(self, name: str) -> Site:
        for s in self.sites:
            if s.name == name:
                return s
        raise KeyError(f"{self.name} has no site {name!r}")


def labels_of(dataset: Dataset[tuple[torch.Tensor, torch.Tensor]]) -> np.ndarray:
    """Integer labels of a dataset, in index order."""
    targets = getattr(dataset, "targets", None)
    if isinstance(targets, torch.Tensor):
        if targets.ndim == 2:  # survival (event, time): the event indicator is the label
            return targets[:, 0].long().numpy()
        return targets.long().numpy()
    if isinstance(dataset, Subset):
        parent = labels_of(dataset.dataset)
        return np.asarray(parent[np.asarray(dataset.indices)], dtype=np.int64)
    n = len(dataset)  # type: ignore[arg-type]
    return np.array([int(dataset[i][1]) for i in range(n)])


def split_validation(site: Site, fraction: float, seed: int) -> tuple[Site, Site]:
    """Split a site's training set into (train, validation), stratified by label.

    Returns two sites that share the original test set: the first trains on the reduced
    training set; the second carries the validation set in its ``test`` field, so tuning
    code evaluates on validation data through the usual interface.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"validation fraction must be in (0, 1), got {fraction}")
    labels = labels_of(site.train)
    indices = np.arange(len(labels))
    _, counts = np.unique(labels, return_counts=True)
    stratify = labels if counts.min() >= 2 else None
    train_idx, val_idx = train_test_split(
        indices, test_size=fraction, random_state=seed, shuffle=True, stratify=stratify
    )
    train = Subset(site.train, train_idx.tolist())
    val = Subset(site.train, val_idx.tolist())
    return Site(site.name, train, site.test), Site(site.name, train, val)
