"""Byzantine-robust aggregation of client deltas.

Median, trimmed mean and Krum ignore sample counts: a robust statistic cannot let a
client's self-reported size buy extra influence. On sites of very different sizes this
changes the objective being optimised, which is part of what the experiments measure.
"""

from collections.abc import Sequence

import torch

from federated_audit.aggregators.base import (
    Aggregator,
    ClientUpdate,
    State,
    apply_delta,
    flatten,
    unflatten,
    weighted_mean,
)


def _stack(updates: Sequence[ClientUpdate]) -> torch.Tensor:
    return torch.stack([flatten(u.delta) for u in updates])


class Median(Aggregator):
    """Coordinate-wise median (Yin et al. 2018); mean of the two middle values for even n."""

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        x = torch.sort(_stack(updates), dim=0).values
        n = x.shape[0]
        med = x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2
        return apply_delta(global_state, unflatten(med, updates[0].delta))


class TrimmedMean(Aggregator):
    """Coordinate-wise mean after dropping the floor(beta * n) largest and smallest values."""

    def __init__(self, beta: float = 0.2) -> None:
        if not 0 <= beta < 0.5:
            raise ValueError("trim fraction beta must be in [0, 0.5)")
        self.beta = beta

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        x = torch.sort(_stack(updates), dim=0).values
        k = int(self.beta * x.shape[0])
        kept = x[k : x.shape[0] - k]
        return apply_delta(global_state, unflatten(kept.mean(dim=0), updates[0].delta))


class Krum(Aggregator):
    """Krum and Multi-Krum (Blanchard et al. 2017).

    Each update is scored by the sum of squared distances to its n - f - 2 nearest
    neighbours; the m lowest-scoring updates are averaged (m = 1 is Krum). The guarantee
    needs 2f + 2 < n; outside it the rule still runs, without the guarantee.
    """

    def __init__(self, f: int = 1, m: int = 1) -> None:
        if f < 0 or m < 1:
            raise ValueError("need f >= 0 and m >= 1")
        self.f, self.m = f, m
        self.last_selected: list[str] = []

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        n = len(updates)
        neighbours = n - self.f - 2
        if neighbours < 1 or self.m > n:
            raise ValueError(f"Krum with n={n}, f={self.f}, m={self.m} is undefined")
        x = _stack(updates)
        dist = torch.cdist(x, x).pow(2)
        # Each row's smallest entry is the distance to itself (0); skip it.
        scores = torch.sort(dist, dim=1).values[:, 1 : neighbours + 1].sum(dim=1)
        chosen = torch.argsort(scores)[: self.m].tolist()
        self.last_selected = [updates[i].client for i in chosen]
        return apply_delta(global_state, unflatten(x[chosen].mean(dim=0), updates[0].delta))


class NormClip(Aggregator):
    """Scale each delta to L2 norm at most ``max_norm``, then take the weighted mean."""

    def __init__(self, max_norm: float = 1.0) -> None:
        if max_norm <= 0:
            raise ValueError("max_norm must be positive")
        self.max_norm = max_norm

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        clipped = []
        for u in updates:
            scale = min(1.0, self.max_norm / (float(flatten(u.delta).norm()) + 1e-12))
            clipped.append(
                {k: v * scale if v.is_floating_point() else v for k, v in u.delta.items()}
            )
        mean = weighted_mean(clipped, [u.num_samples for u in updates])
        return apply_delta(global_state, mean)
