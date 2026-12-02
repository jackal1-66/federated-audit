"""Evaluate a model on a list of sites: per-site and pooled metrics, plus predictions."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from federated_audit.data.base import Site, Task
from federated_audit.eval import metrics

Predictions = dict[str, tuple[np.ndarray, np.ndarray]]


def evaluate(
    model: nn.Module,
    sites: Sequence[Site],
    task: Task,
    device: torch.device,
    num_workers: int = 0,
    states: Mapping[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[dict[str, dict[str, float]], Predictions]:
    """Return ({site: metrics, "pooled": ..., "site_macro": ...}, {site: (scores, labels)}).

    If ``states`` is given, ``states[site]`` is loaded into ``model`` before that site is
    evaluated (personalised models, e.g. FedBN).
    """
    out: dict[str, dict[str, float]] = {}
    preds: Predictions = {}
    for site in sites:
        if states is not None:
            model.load_state_dict({k: v.to(device) for k, v in states[site.name].items()})
        scores, labels = metrics.predict(model, site.test, task, device, num_workers=num_workers)
        out[site.name] = metrics.compute(task, scores, labels)
        preds[site.name] = (scores, labels)
    out["pooled"] = pooled(task, preds)
    out["site_macro"] = site_macro([out[s.name] for s in sites])
    return out, preds


def site_macro(per_site: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean over sites of each metric, ignoring sites where it is undefined.

    Unlike pooled metrics, this does not rank predictions across sites, so differences in
    base rates between sites cannot inflate it.
    """
    return {k: float(np.nanmean([m[k] for m in per_site])) for k in per_site[0]}


def pooled(task: Task, preds: Predictions) -> dict[str, float]:
    scores = np.concatenate([s for s, _ in preds.values()])
    labels = np.concatenate([y for _, y in preds.values()])
    return metrics.compute(task, scores, labels)
