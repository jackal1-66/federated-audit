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


# Batch-norm statistics are part of the state but are not trained weights. They can dominate
# a delta: on Fed-ISIC2019 with EfficientNet-B0 one round moves the weights by L2 ~10 and the
# running statistics by ~1300. Rules that measure updates (norms, distances, angles) therefore
# use the trained parameters only; the statistics are averaged without clipping or noise
# (noise on a running variance could make it negative).
_STATISTICS = ("running_mean", "running_var", "num_batches_tracked")


def _is_statistic(key: str) -> bool:
    return key.endswith(_STATISTICS)


def _weights(delta: State) -> State:
    return {k: v for k, v in delta.items() if not _is_statistic(k)}


def _geometry(updates: Sequence[ClientUpdate]) -> torch.Tensor:
    """Flattened trained parameters of each update, one row per update."""
    return torch.stack([flatten(_weights(u.delta)) for u in updates])


def _scale_weights(delta: State, scale: float) -> State:
    return {
        k: v * scale if v.is_floating_point() and not _is_statistic(k) else v
        for k, v in delta.items()
    }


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
        g = _geometry(updates)
        dist = torch.cdist(g, g).pow(2)
        # Each row's smallest entry is the distance to itself (0); skip it.
        scores = torch.sort(dist, dim=1).values[:, 1 : neighbours + 1].sum(dim=1)
        chosen = torch.argsort(scores)[: self.m].tolist()
        self.last_selected = [updates[i].client for i in chosen]
        x = _stack([updates[i] for i in chosen])
        return apply_delta(global_state, unflatten(x.mean(dim=0), updates[0].delta))


class NormClip(Aggregator):
    """Scale each delta's trained parameters to L2 norm at most ``max_norm``, then take the
    weighted mean.

    With ``noise_std`` > 0 this is norm bounding with "weak DP" (Sun et al. 2019, "Can You
    Really Backdoor Federated Learning?"): Gaussian noise of that standard deviation is added
    to every coordinate of the aggregate. The noise is far too small for a DP guarantee; it
    only disturbs the attacker's carefully placed update.
    """

    def __init__(self, max_norm: float = 1.0, noise_std: float = 0.0, seed: int = 0) -> None:
        if max_norm <= 0 or noise_std < 0:
            raise ValueError("need max_norm > 0 and noise_std >= 0")
        self.max_norm = max_norm
        self.noise_std = noise_std
        self.gen = torch.Generator().manual_seed(seed)

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        clipped = []
        for u in updates:
            norm = float(flatten(_weights(u.delta)).norm())
            clipped.append(_scale_weights(u.delta, min(1.0, self.max_norm / (norm + 1e-12))))
        mean = weighted_mean(clipped, [u.num_samples for u in updates])
        if self.noise_std > 0:
            mean = _add_noise(mean, self.noise_std, self.gen)
        return apply_delta(global_state, mean)


def _add_noise(delta: State, std: float, gen: torch.Generator) -> State:
    return {
        k: v + torch.normal(0.0, std, size=v.shape, generator=gen).to(v.dtype)
        if v.is_floating_point() and not _is_statistic(k)
        else v
        for k, v in delta.items()
    }


class Flame(Aggregator):
    """FLAME (Nguyen et al., USENIX Security 2022), its three steps per round, all measured on
    the trained parameters (batch-norm statistics are averaged over the admitted models):

    1. Filtering: cluster the local models (global + delta) by pairwise cosine distance with
       HDBSCAN, minimum cluster size n // 2 + 1, and admit only the largest cluster. If HDBSCAN
       labels every model as noise, every model is admitted (recorded in ``last_admitted``).
    2. Clipping: S = median of the L2 norms of all n deltas; each admitted delta is scaled
       to norm at most S.
    3. Noising: the mean of the clipped deltas (equal weights, as in the paper) gets Gaussian
       noise with standard deviation ``lam`` * S per coordinate; the paper uses lam = 0.001
       for image classification. Noise level is adaptive, not calibrated to a DP guarantee.
    """

    def __init__(self, lam: float = 0.001, seed: int = 0) -> None:
        if lam < 0:
            raise ValueError("lam must be non-negative")
        self.lam = lam
        self.gen = torch.Generator().manual_seed(seed)
        self.last_admitted: list[str] = []

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        from sklearn.cluster import HDBSCAN

        n = len(updates)
        deltas = _geometry(updates).double()
        models = flatten(_weights(global_state)).double().unsqueeze(0) + deltas
        unit = models / models.norm(dim=1, keepdim=True).clamp_min(1e-12)
        distance = (1 - unit @ unit.T).clamp_min(0).numpy()
        # With a minimum cluster size above n / 2 at most one cluster exists ("we skip parts
        # that deal with multiple clusters", paper appendix E), so a single cluster must be
        # allowed; scikit-learn's default would label every model as noise.
        labels = HDBSCAN(
            min_cluster_size=n // 2 + 1,
            min_samples=1,
            metric="precomputed",
            allow_single_cluster=True,
            copy=True,
        ).fit_predict(distance)
        clusters = [c for c in set(labels.tolist()) if c != -1]
        if clusters:
            largest = max(clusters, key=lambda c: int((labels == c).sum()))
            admitted = [i for i in range(n) if labels[i] == largest]
        else:
            admitted = list(range(n))
        self.last_admitted = [updates[i].client for i in admitted]
        norms = deltas.norm(dim=1)
        bound = float(norms.median())
        clipped = [
            _scale_weights(updates[i].delta, min(1.0, bound / (float(norms[i]) + 1e-12)))
            for i in admitted
        ]
        mean = weighted_mean(clipped, [1] * len(clipped))
        if self.lam > 0:
            mean = _add_noise(mean, self.lam * bound, self.gen)
        return apply_delta(global_state, mean)
