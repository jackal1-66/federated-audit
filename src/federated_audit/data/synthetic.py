"""A small synthetic federated dataset for tests and the CI smoke run.

Three sites share one logistic ground truth; each site has its own feature shift and size,
so the split is non-IID in the same way natural hospital splits are (covariate shift).
"""

import torch

from federated_audit.data.base import FederatedDataset, Site
from federated_audit.data.heart import TabularDataset

NUM_FEATURES = 10
_SIZES = (240, 120, 60)
_SHIFTS = (0.0, 0.7, -0.7)


def load(seed: int = 0) -> FederatedDataset:
    g = torch.Generator().manual_seed(seed)
    weight = torch.randn(NUM_FEATURES, generator=g)
    sites = []
    for k, (n, shift) in enumerate(zip(_SIZES, _SHIFTS, strict=True)):
        x = torch.randn(2 * n, NUM_FEATURES, generator=g) + shift
        logits = x @ weight / NUM_FEATURES**0.5
        y = (torch.rand(2 * n, generator=g) < torch.sigmoid(2 * logits)).long()
        sites.append(Site(f"site{k}", TabularDataset(x[:n], y[:n]), TabularDataset(x[n:], y[n:])))
    return FederatedDataset("synthetic", tuple(sites), task="binary", num_classes=2)
