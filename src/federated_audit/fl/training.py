"""Local training shared by FL clients and the local-only and centralised baselines."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from federated_audit.data.base import Task
from federated_audit.fl.losses import default_loss
from federated_audit.privacy.dpsgd import DPConfig, train_dp

State = dict[str, torch.Tensor]


@dataclass(frozen=True)
class LocalConfig:
    epochs: int = 1
    steps: int | None = None  # if set, a fixed number of optimiser steps replaces epochs
    batch_size: int | None = 32  # None: full batch
    lr: float = 0.01
    optimizer: Literal["sgd", "adam"] = "sgd"
    momentum: float = 0.0
    weight_decay: float = 0.0
    proximal_mu: float = 0.0  # FedProx: weight of (mu/2) * ||w - w_global||^2
    num_workers: int = 0  # data-loading processes; does not affect results


def _targets(y: torch.Tensor, task: Task) -> torch.Tensor:
    if task == "survival":
        return y.float()  # (event, time)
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
    anchor: State | None = None,
    correction: State | None = None,
    dp: DPConfig | None = None,
) -> int:
    """Train ``model`` in place; return the number of optimiser steps taken.

    Runs ``cfg.steps`` steps if set (cycling through the data, reshuffling at each pass),
    otherwise ``cfg.epochs`` full passes. After each backward pass two optional terms are
    added to every parameter's gradient:

    - FedProx: ``proximal_mu * (w - anchor)``, the gradient of (mu/2) * ||w - anchor||^2;
    - SCAFFOLD: ``correction`` (the control-variate difference c - c_i).

    A fresh optimiser is created on each call, so optimiser state (momentum, Adam moments)
    does not carry over between federated rounds. With ``dp`` set, the steps are DP-SGD steps
    (Poisson batches, per-sample clipping, Gaussian noise) instead.
    """
    n = len(dataset)  # type: ignore[arg-type]
    if n == 0:
        raise ValueError("cannot train on an empty dataset")
    if dp is not None:
        if cfg.steps is None or anchor is not None or correction is not None:
            raise ValueError("DP-SGD runs a fixed number of plain SGD steps")
        return train_dp(model, dataset, dp, cfg.steps, cfg.lr, task, gen, device, criterion)
    if cfg.proximal_mu > 0 and anchor is None:
        raise ValueError("proximal_mu > 0 needs the global parameters as anchor")
    batch = n if cfg.batch_size is None else cfg.batch_size
    # BatchNorm cannot normalise a batch of one sample; drop such a final batch.
    has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        generator=gen,
        num_workers=cfg.num_workers,
        drop_last=has_bn and n % batch == 1,
    )
    opt = make_optimizer(model, cfg)
    criterion = (criterion or default_loss(task)).to(device)
    params = dict(model.named_parameters())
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
            with torch.no_grad():
                for name, p in params.items():
                    if p.grad is None:
                        continue
                    if cfg.proximal_mu > 0 and anchor is not None:
                        p.grad.add_(p - anchor[name], alpha=cfg.proximal_mu)
                    if correction is not None:
                        p.grad.add_(correction[name])
            opt.step()
            steps += 1
            if limit is not None and steps == limit:
                break
    return steps


def full_gradient(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    task: Task,
    device: torch.device,
    criterion: nn.Module | None = None,
    batch_size: int = 256,
) -> State:
    """Gradient of the mean loss over the whole dataset, per parameter name.

    Batches are weighted by their size, so the result equals one full-batch gradient.
    The model is left in eval mode with its gradients cleared.
    """
    criterion = (criterion or default_loss(task)).to(device)
    params = dict(model.named_parameters())
    total = {name: torch.zeros_like(p) for name, p in params.items()}
    n = len(dataset)  # type: ignore[arg-type]
    model.eval()
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        model.zero_grad(set_to_none=True)
        loss = criterion(model(x.to(device)), _targets(y, task).to(device))
        loss.backward()
        for name, p in params.items():
            if p.grad is not None:
                total[name] += p.grad * (len(y) / n)
    model.zero_grad(set_to_none=True)
    return total
