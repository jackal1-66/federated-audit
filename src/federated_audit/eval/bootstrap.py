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


def site_intervals(
    metric: Metric,
    preds_per_seed: Sequence[dict[str, tuple[np.ndarray, np.ndarray]]],
    num_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Intervals for each site, the site-macro mean and the pooled metric.

    Each replicate resamples test samples within every site (a stratified bootstrap: site
    sizes stay fixed) and evaluates all quantities on that one resample, averaged over seeds.
    """
    sites = list(preds_per_seed[0])
    labels = {s: preds_per_seed[0][s][1] for s in sites}
    for p in preds_per_seed[1:]:
        if list(p) != sites or any(not np.array_equal(p[s][1], labels[s]) for s in sites):
            raise ValueError("predictions of different seeds cover different test samples")

    def evaluate(idx: dict[str, np.ndarray]) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in sites:
            out[s] = float(
                np.mean([metric(p[s][0][idx[s]], labels[s][idx[s]]) for p in preds_per_seed])
            )
        out["site_macro"] = float(np.nanmean([out[s] for s in sites]))
        out["pooled"] = float(
            np.mean(
                [
                    metric(
                        np.concatenate([p[s][0][idx[s]] for s in sites]),
                        np.concatenate([labels[s][idx[s]] for s in sites]),
                    )
                    for p in preds_per_seed
                ]
            )
        )
        return out

    point = evaluate({s: np.arange(len(labels[s])) for s in sites})
    rng = np.random.default_rng(seed)
    reps: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(num_resamples):
        idx = {s: rng.integers(0, len(labels[s]), len(labels[s])) for s in sites}
        for k, v in evaluate(idx).items():
            if np.isfinite(v):
                reps[k].append(v)
    tail = (1 - level) / 2 * 100
    result = {}
    for k, v in point.items():
        low, high = np.percentile(reps[k], [tail, 100 - tail]) if reps[k] else (np.nan, np.nan)
        result[k] = (v, float(low), float(high))
    return result
