"""Markdown tables computed from saved run records."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score

from federated_audit import paths, records
from federated_audit.eval.bootstrap import Metric, site_intervals


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties get average ranks).

    Equal to sklearn's ``roc_auc_score`` but much cheaper inside a bootstrap loop.
    """
    positives = labels == 1
    n1 = int(positives.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(scores)
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    pred = scores.argmax(1) if scores.ndim == 2 else (scores > 0.5).astype(np.int64)
    return float((pred == labels).mean())


def _balanced_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(balanced_accuracy_score(labels, scores.argmax(1)))


METRICS: dict[str, Metric] = {
    "auc": auc,
    "accuracy": _accuracy,
    "balanced_accuracy": _balanced_accuracy,
}


def seeds_of(name: str) -> list[int]:
    run = paths.runs_dir() / name
    return sorted(
        int(p.name.removeprefix("seed")) for p in run.glob("seed*") if (p / "record.json").is_file()
    )


def _cell(value: tuple[float, float, float]) -> str:
    point, low, high = value
    return f"{point:.3f} [{low:.2f}, {high:.2f}]"


def site_table(
    runs: Sequence[tuple[str, str]],
    metric: str,
    num_resamples: int = 1000,
) -> str:
    """One row per (label, run name): per-site, site-macro and pooled ``metric``."""
    fn = METRICS[metric]
    header: list[str] | None = None
    lines = []
    for row_label, name in runs:
        seeds = seeds_of(name)
        if not seeds:
            raise FileNotFoundError(f"no run records for {name}")
        preds = [records.load(name, s)[1] for s in seeds]
        result = site_intervals(fn, preds, num_resamples=num_resamples)
        sites = list(preds[0])
        if header is None:
            header = sites
            lines.append("| | " + " | ".join([*sites, "site-macro", "pooled"]) + " | seeds |")
            lines.append("|---" * (len(sites) + 4) + "|")
        cells = [_cell(result[s]) for s in header] + [
            _cell(result["site_macro"]),
            _cell(result["pooled"]),
        ]
        lines.append(f"| {row_label} | " + " | ".join(cells) + f" | {len(seeds)} |")
    return "\n".join(lines) + "\n"
