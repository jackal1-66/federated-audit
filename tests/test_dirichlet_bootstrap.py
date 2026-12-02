import numpy as np
import pytest
import torch

from federated_audit.data import dirichlet
from federated_audit.data.base import FederatedDataset, Site, labels_of
from federated_audit.data.heart import TabularDataset
from federated_audit.eval.bootstrap import interval


def _pooled(n: int = 3000, classes: int = 4) -> FederatedDataset:
    g = torch.Generator().manual_seed(0)
    sites = []
    for s in range(3):
        y = torch.randint(0, classes, (n // 3,), generator=g)
        x = torch.randn(n // 3, 2, generator=g)
        sites.append(Site(f"s{s}", TabularDataset(x, y), TabularDataset(x[:200], y[:200])))
    return FederatedDataset("toy", tuple(sites), "multiclass", classes)


def _label_shares(fd: FederatedDataset) -> np.ndarray:
    k = fd.num_classes
    return np.stack([np.bincount(labels_of(s.train), minlength=k) / len(s.train) for s in fd.sites])  # type: ignore[arg-type]


def test_partition_uses_every_sample_once() -> None:
    data = _pooled()
    out = dirichlet.split(data, num_clients=5, alpha=0.5, seed=1)
    indices = np.concatenate([np.asarray(s.train.indices) for s in out.sites])  # type: ignore[attr-defined]
    assert sorted(indices.tolist()) == list(range(3000))
    test_idx = np.concatenate([np.asarray(s.test.indices) for s in out.sites])  # type: ignore[attr-defined]
    assert sorted(test_idx.tolist()) == list(range(600))


def test_alpha_controls_skew() -> None:
    data = _pooled()
    uniform = np.full(4, 0.25)
    skew = {}
    for alpha in (0.1, 1000.0):
        shares = _label_shares(dirichlet.split(data, 5, alpha, seed=2, min_size=1))
        skew[alpha] = np.abs(shares - uniform).sum(axis=1).mean() / 2  # total variation
    assert skew[1000.0] < 0.05
    assert skew[0.1] > 0.4


def test_split_is_deterministic_and_respects_min_size() -> None:
    data = _pooled()
    a = dirichlet.split(data, 4, 0.3, seed=9, min_size=50)
    b = dirichlet.split(data, 4, 0.3, seed=9, min_size=50)
    for sa, sb in zip(a.sites, b.sites, strict=True):
        assert sa.train.indices == sb.train.indices  # type: ignore[attr-defined]
        assert len(sa.train) >= 50  # type: ignore[arg-type]


def _accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(((scores > 0.5) == labels).mean())


def test_bootstrap_interval_contains_point_and_shrinks_with_n() -> None:
    rng = np.random.default_rng(0)
    widths = []
    for n in (100, 2000):
        labels = rng.integers(0, 2, n)
        seeds = [np.where(rng.random(n) < 0.8, labels, 1 - labels).astype(float) for _ in range(3)]
        point, low, high = interval(_accuracy, seeds, labels, num_resamples=500)
        assert low <= point <= high
        widths.append(high - low)
    assert widths[1] < widths[0] / 3


def test_bootstrap_of_perfect_classifier_is_degenerate() -> None:
    labels = np.array([0, 1] * 50)
    assert interval(_accuracy, [labels.astype(float)], labels) == pytest.approx((1.0, 1.0, 1.0))


def test_site_intervals_refuse_misaligned_seeds() -> None:
    from federated_audit.eval.bootstrap import site_intervals

    a = {"s": (np.array([0.2, 0.8]), np.array([0, 1]))}
    b = {"s": (np.array([0.2, 0.8, 0.5]), np.array([0, 1, 1]))}
    with pytest.raises(ValueError, match="different test samples"):
        site_intervals(_accuracy, [a, b])
