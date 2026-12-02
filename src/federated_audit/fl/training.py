"""Local training shared by FL clients and the local-only and centralised baselines."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from federated_audit.data.base import Task
from federated_audit.fl.losses import default_loss


@dataclass(frozen=True)
class LocalConfig:
    epochs: int = 1
    steps: int | None = None  # if set, a fixed number of optimiser steps replaces epochs
    batch_size: int | None = 32  # None: full batch
    lr: float = 0.01
    optimizer: Literal["sgd", "adam"] = "sgd"
    momentum: float = 0.0
    weight_decay: float = 0.0
    num_workers: int = 0  # data-loading processes; does not affect results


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
    criterion: nn.Module | None = None,
) -> int:
    """Train ``model`` in place; return the number of optimiser steps taken.

    Runs ``cfg.steps`` steps if set (cycling through the data, reshuffling at each pass),
    otherwise ``cfg.epochs`` full passes.

    A fresh optimiser is created on each call, so optimiser state (momentum, Adam moments)
    does not carry over between federated rounds.
    """
    n = len(dataset)  # type: ignore[arg-type]
    if n == 0:
        raise ValueError("cannot train on an empty dataset")
    batch = n if cfg.batch_size is None else cfg.batch_size
    loader = DataLoader(
        dataset, batch_size=batch, shuffle=True, generator=gen, num_workers=cfg.num_workers
    )
    opt = make_optimizer(model, cfg)
    criterion = (criterion or default_loss(task)).to(device)
    model.train()
    steps = 0
    limit = cfg.steps
    while (limit is None and steps < cfg.epochs * len(loader)) or (
        limit is not None and steps < limit
    ):
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), _targets(y, task).to(device))
            loss.backward()
            opt.step()
            steps += 1
            if limit is not None and steps == limit:
                break
    return steps
