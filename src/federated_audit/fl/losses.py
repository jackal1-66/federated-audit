"""Training losses."""

from collections.abc import Sequence

import torch
from torch import nn

from federated_audit.data.base import Task


class FocalLoss(nn.Module):
    """Class-weighted focal loss (Lin et al. 2017): -alpha_y * (1 - p_y)^gamma * log p_y.

    gamma = 0 gives class-weighted cross-entropy; larger gamma down-weights examples the
    model already classifies confidently.
    """

    alpha: torch.Tensor

    def __init__(self, alpha: Sequence[float], gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits, dim=1).gather(1, target.view(-1, 1)).view(-1)
        weight = self.alpha[target] * (1 - log_p.exp()) ** self.gamma
        return -(weight * log_p).mean()


class CoxLoss(nn.Module):
    """Negative Cox partial log-likelihood of a batch, as FLamby's Fed-TCGA-BRCA baseline.

    For each patient i with an observed event: log sum_{j: T_j >= T_i} exp(r_j) - r_i, the
    risk set being the batch; the sum over events is divided by the batch size (censored
    patients included), as in FLamby. Tied times are ordered as a stable sort leaves them.
    The loss of one patient depends on the whole batch, so it is not a sum of per-sample
    losses: DP-SGD's per-sample clipping does not apply.
    """

    def forward(self, risk: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        risk = risk.reshape(-1)
        event, time = target[:, 0], target[:, 1]
        order = torch.argsort(time, descending=True, stable=True)
        r, e = risk[order], event[order]
        log_risk_set = torch.logcumsumexp(r, dim=0)  # over patients with time >= T_i
        return ((log_risk_set - r) * e).sum() / len(r)


def default_loss(task: Task) -> nn.Module:
    if task == "survival":
        return CoxLoss()
    return nn.BCEWithLogitsLoss() if task == "binary" else nn.CrossEntropyLoss()
