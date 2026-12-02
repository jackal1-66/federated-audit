"""Controlled label skew: Dirichlet(alpha) partition of pooled data (Hsu et al. 2019).

For each class c, client proportions p_c ~ Dir(alpha * 1_K) decide how class c's samples
are divided. Small alpha concentrates each class on few clients; large alpha approaches an
IID split. Each client's test set follows the same per-class proportions as its training
set, drawn from the pooled test data.
"""

import numpy as np
from torch.utils.data import ConcatDataset, Subset

from federated_audit.data.base import FederatedDataset, Sample, Site, labels_of
from federated_audit.seeding import derive_seed

_MAX_ATTEMPTS = 1000


def _deal(labels: np.ndarray, proportions: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Assign each class's indices to clients according to ``proportions[c]``."""
    parts: list[list[int]] = [[] for _ in range(proportions.shape[1])]
    for c, p in enumerate(proportions):
        idx = rng.permutation(np.flatnonzero(labels == c))
        cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].extend(chunk.tolist())
    return [sorted(p) for p in parts]


def split(
    data: FederatedDataset, num_clients: int, alpha: float, seed: int, min_size: int = 10
) -> FederatedDataset:
    if alpha <= 0 or num_clients < 2:
        raise ValueError("need alpha > 0 and at least two clients")
    train: ConcatDataset[Sample] = ConcatDataset([s.train for s in data.sites])
    test: ConcatDataset[Sample] = ConcatDataset([s.test for s in data.sites])
    y_train = np.concatenate([labels_of(s.train) for s in data.sites])
    y_test = np.concatenate([labels_of(s.test) for s in data.sites])
    rng = np.random.default_rng(derive_seed(seed, "dirichlet", repr(alpha), num_clients))
    for _ in range(_MAX_ATTEMPTS):
        proportions = rng.dirichlet(np.full(num_clients, alpha), size=data.num_classes)
        train_parts = _deal(y_train, proportions, rng)
        if min(len(p) for p in train_parts) >= min_size:
            break
    else:
        raise RuntimeError(f"no split with {min_size}+ samples per client at alpha={alpha}")
    test_parts = _deal(y_test, proportions, rng)
    sites = tuple(
        Site(f"client{k}", Subset(train, tr), Subset(test, te))
        for k, (tr, te) in enumerate(zip(train_parts, test_parts, strict=True))
    )
    return FederatedDataset(f"{data.name}-dir{alpha}", sites, data.task, data.num_classes)
