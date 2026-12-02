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


def default_loss(task: Task) -> nn.Module:
    return nn.BCEWithLogitsLoss() if task == "binary" else nn.CrossEntropyLoss()
