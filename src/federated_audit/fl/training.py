"""Local training shared by FL clients and the local-only and centralised baselines."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from federated_audit.data.base import Task


@dataclass(frozen=True)
class LocalConfig:
    epochs: int = 1
    batch_size: int | None = 32  # None: full batch
    lr: float = 0.01
    optimizer: Literal["sgd", "adam"] = "sgd"
    momentum: float = 0.0
    weight_decay: float = 0.0


def loss_fn(task: Task) -> nn.Module:
    return nn.BCEWithLogitsLoss() if task == "binary" else nn.CrossEntropyLoss()


def _targets(y: torch.Tensor, task: Task) -> torch.Tensor:
    return y.float().unsqueeze(-1) if task == "binary" else y.long()


def make_optimizer(model: nn.Module, cfg: LocalConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.SGD(
        model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
    )


def train(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    cfg: LocalConfig,
    task: Task,
    gen: torch.Generator,
    device: torch.device,
) -> int:
    """Train ``model`` in place for ``cfg.epochs`` epochs; return the number of steps.

    A fresh optimiser is created on each call, so optimiser state (momentum, Adam moments)
    does not carry over between federated rounds.
    """
    n = len(dataset)  # type: ignore[arg-type]
    batch = n if cfg.batch_size is None else cfg.batch_size
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, generator=gen)
    opt = make_optimizer(model, cfg)
    criterion = loss_fn(task)
    model.train()
    steps = 0
    for _ in range(cfg.epochs):
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), _targets(y, task).to(device))
            loss.backward()
            opt.step()
            steps += 1
    return steps
