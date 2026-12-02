"""Percentile bootstrap intervals over test samples, averaged over seeds."""

from collections.abc import Callable, Sequence

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]


def interval(
    metric: Metric,
    scores_per_seed: Sequence[np.ndarray],
    labels: np.ndarray,
    num_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point, low, high) for the seed-averaged metric.

    Every replicate draws one set of test indices and applies it to all seeds, so the
    interval reflects test-set sampling while the point estimate averages over seeds.
    Replicates where the metric is undefined (e.g. AUC on one class) are skipped.
    """
    point = float(np.mean([metric(s, labels) for s in scores_per_seed]))
    rng = np.random.default_rng(seed)
    n = len(labels)
    values = []
    for _ in range(num_resamples):
        idx = rng.integers(0, n, n)
        v = np.mean([metric(s[idx], labels[idx]) for s in scores_per_seed])
        if np.isfinite(v):
            values.append(v)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return point, float(low), float(high)
