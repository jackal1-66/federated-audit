"""Run one configuration with one seed: federated, local-only or centralised."""

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import ConcatDataset

from federated_audit import registry
from federated_audit.config import ExperimentConfig
from federated_audit.data.base import FederatedDataset, Sample, split_validation
from federated_audit.eval.evaluate import Predictions, evaluate, pooled, site_macro
from federated_audit.fl.client import Client
from federated_audit.fl.server import Server, initial_state
from federated_audit.fl.training import LocalConfig, train
from federated_audit.seeding import generator, seed_everything


def _device(cfg: ExperimentConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def _local_config(cfg: ExperimentConfig, rounds: int = 1) -> LocalConfig:
    """Local training settings; ``rounds`` > 1 gives the whole budget in one call."""
    lc = cfg.local
    return LocalConfig(
        epochs=lc.epochs * rounds,
        steps=None if lc.steps is None else lc.steps * rounds,
        batch_size=lc.batch_size,
        lr=lc.lr,
        optimizer=lc.optimizer,
        momentum=lc.momentum,
        weight_decay=lc.weight_decay,
        num_workers=cfg.data_workers,
    )


def _prepare(cfg: ExperimentConfig, seed: int) -> FederatedDataset:
    normalisation: registry.Normalisation = "pooled" if cfg.mode == "centralised" else "site"
    data = registry.dataset(cfg.dataset, seed, normalisation)
    if cfg.validation_fraction is not None:
        sites = tuple(split_validation(s, cfg.validation_fraction, seed)[1] for s in data.sites)
        data = FederatedDataset(data.name, sites, data.task, data.num_classes)
    return data


def _fresh_model(model_fn: Callable[[], nn.Module], seed: int, device: torch.device) -> nn.Module:
    model = model_fn()
    model.load_state_dict(initial_state(model_fn, seed))
    return model.to(device)


def run(cfg: ExperimentConfig, seed: int) -> tuple[dict[str, Any], Predictions]:
    seed_everything(seed)
    if cfg.cpu_threads is not None:
        torch.set_num_threads(cfg.cpu_threads)
    device = _device(cfg)
    data = _prepare(cfg, seed)
    model_fn = registry.model_fn(cfg.model, data)
    criterion = registry.loss(data)
    started = time.time()
    rounds_log: list[dict[str, Any]] = []

    if cfg.mode == "federated":
        final, preds, rounds_log = _federated(cfg, seed, data, model_fn, criterion, device)
    elif cfg.mode == "local":
        final, preds = _local_only(cfg, seed, data, model_fn, criterion, device)
    else:
        model = _fresh_model(model_fn, seed, device)
        pooled_train: ConcatDataset[Sample] = ConcatDataset([s.train for s in data.sites])
        train(
            model,
            pooled_train,
            _local_config(cfg, cfg.rounds),
            data.task,
            generator(seed, "centralised"),
            device,
            criterion,
        )
        final, preds = evaluate(model, data.sites, data.task, device, cfg.data_workers)

    record = {
        "config": cfg.model_dump(mode="json"),
        "seed": seed,
        "eval_split": "validation" if cfg.validation_fraction else "test",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "wall_seconds": time.time() - started,
        "sites": [s.name for s in data.sites],
        "rounds": rounds_log,
        "final": final,
    }
    return record, preds


def _federated(
    cfg: ExperimentConfig,
    seed: int,
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], Predictions, list[dict[str, Any]]]:
    if cfg.holdout_site is not None:
        data.site(cfg.holdout_site)  # raises if unknown
    training_sites = [s for s in data.sites if s.name != cfg.holdout_site]
    local = _local_config(cfg)
    clients = [
        Client(s, model_fn, data.task, local, seed, device, criterion) for s in training_sites
    ]
    server = Server(
        model_fn, registry.aggregator(cfg.aggregator), clients, seed, cfg.clients_per_round
    )
    model = model_fn().to(device)
    log: list[dict[str, Any]] = []
    for r in range(cfg.rounds):
        entry: dict[str, Any] = {"round": r, "clients": server.run_round(r).clients}
        entry["bytes_up"] = sum(
            n for (rr, _, d), n in server.channel.traffic.items() if rr == r and d == "up"
        )
        entry["bytes_down"] = sum(
            n for (rr, _, d), n in server.channel.traffic.items() if rr == r and d == "down"
        )
        if (r + 1) % cfg.eval_every == 0 or r == cfg.rounds - 1:
            model.load_state_dict({k: v.to(device) for k, v in server.state.items()})
            entry["metrics"], _ = evaluate(model, data.sites, data.task, device, cfg.data_workers)
        log.append(entry)
    model.load_state_dict({k: v.to(device) for k, v in server.state.items()})
    final, preds = evaluate(model, data.sites, data.task, device, cfg.data_workers)
    return final, preds, log


def _local_only(
    cfg: ExperimentConfig,
    seed: int,
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], Predictions]:
    """Each site trains alone with the full budget and is scored on its own test set.

    ``final["<site>"]`` is the site's own model on its own test set; ``final["cross"]``
    holds every local model scored on every site.
    """
    final: dict[str, Any] = {}
    own: Predictions = {}
    cross: dict[str, dict[str, dict[str, float]]] = {}
    for site in data.sites:
        model = _fresh_model(model_fn, seed, device)
        train(
            model,
            site.train,
            _local_config(cfg, cfg.rounds),
            data.task,
            generator(seed, "client", site.name),
            device,
            criterion,
        )
        scores, preds = evaluate(model, data.sites, data.task, device, cfg.data_workers)
        cross[site.name] = scores
        final[site.name] = scores[site.name]
        own[site.name] = preds[site.name]
    final["pooled"] = pooled(data.task, own)
    final["site_macro"] = site_macro([final[s.name] for s in data.sites])
    final["cross"] = cross
    return final, own
