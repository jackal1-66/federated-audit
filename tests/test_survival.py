import itertools

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from federated_audit.config import ExperimentConfig
from federated_audit.eval.metrics import concordance_index
from federated_audit.fl.losses import CoxLoss


def _labels(events: list[int], times: list[float]) -> np.ndarray:
    return np.stack([np.array(events, float), np.array(times, float)], axis=1)


def test_concordance_index_by_hand() -> None:
    labels = _labels([1, 1, 0], [1.0, 2.0, 3.0])
    # comparable pairs: (0,1), (0,2), (1,2); risk should fall with time
    assert concordance_index(np.array([3.0, 2.0, 1.0]), labels) == 1.0
    assert concordance_index(np.array([1.0, 2.0, 3.0]), labels) == 0.0
    assert concordance_index(np.array([1.0, 1.0, 1.0]), labels) == 0.5
    # a censored patient is never the earlier member of a pair
    assert np.isnan(concordance_index(np.array([1.0, 2.0]), _labels([0, 0], [1.0, 2.0])))


def test_concordance_index_matches_a_pair_count() -> None:
    rng = np.random.default_rng(0)
    n = 60
    labels = _labels(list(rng.integers(0, 2, n)), list(rng.integers(0, 20, n).astype(float)))
    risk = rng.integers(0, 5, n).astype(float)  # ties in risk and in time
    wins = total = 0.0
    for i, j in itertools.permutations(range(n), 2):
        ei, ti, ej, tj = labels[i, 0], labels[i, 1], labels[j, 0], labels[j, 1]
        if ei and (ti < tj or (ti == tj and not ej)):
            total += 1
            wins += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    assert concordance_index(risk, labels) == pytest.approx(wins / total)


def _reference_cox_loss(risk: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The loop of FLamby's Fed-TCGA-BRCA BaselineLoss: sort by time, latest first; patient i's
    term is log sum_{k <= i} exp(r_k - r_i), kept for observed events, averaged over the batch."""
    rows = sorted(
        zip(risk.reshape(-1).tolist(), target[:, 0].tolist(), target[:, 1].tolist(), strict=True),
        key=lambda a: -a[2],
    )
    r = torch.tensor([a[0] for a in rows])
    e = torch.tensor([a[1] for a in rows])
    loss = torch.zeros(len(rows))
    for i in range(1, len(rows)):
        loss[i] = torch.log(torch.exp(r[: i + 1] - r[i]).sum())
    return (loss * e).mean()


def test_cox_loss_matches_flambys_reference() -> None:
    g = torch.Generator().manual_seed(0)
    risk = torch.randn(16, 1, generator=g)
    times = torch.randperm(16, generator=g).float() * 10  # distinct times: order is unambiguous
    target = torch.stack([torch.randint(0, 2, (16,), generator=g).float(), times], dim=1)
    torch.testing.assert_close(CoxLoss()(risk, target), _reference_cox_loss(risk, target))


def test_cox_loss_gradient_prefers_ranking_by_time() -> None:
    target = torch.tensor([[1.0, 1.0], [1.0, 2.0], [0.0, 3.0]])
    good = CoxLoss()(torch.tensor([2.0, 1.0, 0.0]), target)
    bad = CoxLoss()(torch.tensor([0.0, 1.0, 2.0]), target)
    assert good < bad


def _config(**extra: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "name": "s",
        "dataset": {"name": "tcga_brca"},
        "model": {"name": "linear"},
    }
    raw.update(extra)
    return raw


def test_survival_rejects_what_needs_class_labels_or_per_sample_losses() -> None:
    ExperimentConfig.model_validate(_config())
    with pytest.raises(ValidationError, match="per-sample"):
        ExperimentConfig.model_validate(
            _config(
                local={"steps": 5, "dp": {"epsilon": 1.0, "max_grad_norm": 1.0, "batch_size": 8}}
            )
        )
    with pytest.raises(ValidationError, match="class labels"):
        ExperimentConfig.model_validate(
            _config(attack={"kind": "label_flip", "clients": ["south"]})
        )
