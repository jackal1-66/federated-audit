"""Run one configuration with one seed: federated, local-only or centralised."""

import functools
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset

from federated_audit import registry
from federated_audit.aggregators.base import Aggregator, flatten
from federated_audit.attacks import adaptive
from federated_audit.attacks.backdoor import Triggered
from federated_audit.attacks.malicious import MaliciousClient, poisoned_site
from federated_audit.config import AttackConfig, EncryptionConfig, ExperimentConfig
from federated_audit.crypto import secure
from federated_audit.data.base import FederatedDataset, Sample, Site, labels_of, split_validation
from federated_audit.eval import metrics
from federated_audit.eval.evaluate import Predictions, evaluate, pooled, site_macro
from federated_audit.fl.client import Client
from federated_audit.fl.server import Server, initial_state
from federated_audit.fl.training import LocalConfig, train
from federated_audit.privacy import accounting, distributed_dp
from federated_audit.privacy.dp_fedavg import DPFedAvg
from federated_audit.privacy.dpsgd import DPConfig
from federated_audit.seeding import derive_seed, generator, seed_everything


def device_for(cfg: ExperimentConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def local_config(cfg: ExperimentConfig, rounds: int = 1) -> LocalConfig:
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
        proximal_mu=lc.proximal_mu,
        num_workers=cfg.data_workers,
    )


def _prepare(cfg: ExperimentConfig, seed: int) -> FederatedDataset:
    normalisation: registry.Normalisation = "pooled" if cfg.mode == "centralised" else "site"
    data = registry.dataset(cfg.dataset, normalisation)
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
    device = device_for(cfg)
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
            local_config(cfg, cfg.rounds),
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


def train_federated(
    cfg: ExperimentConfig,
    seed: int,
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
    evaluate_rounds: bool = True,
) -> tuple[Server, list[Client], list[dict[str, Any]], dict[str, Any]]:
    """Build clients (honest, malicious, DP) and the server, and run all rounds.

    Returns the trained server and clients, the per-round log and the resolved privacy
    parameters.
    """
    if cfg.holdout_site is not None:
        data.site(cfg.holdout_site)  # raises if unknown
    training_sites = [s for s in data.sites if s.name != cfg.holdout_site]
    clients, privacy = build_clients(cfg, seed, training_sites, data, model_fn, criterion, device)
    aggregator, client_privacy = _aggregator(cfg, len(clients), seed)
    privacy |= client_privacy
    adversary = None
    if cfg.attack is not None and cfg.attack.kind in adaptive.ADAPTIVE:
        attack = cfg.attack
        adversary = functools.partial(
            adaptive.forge,
            attackers=set(attack.clients),
            kind=attack.kind,
            z=attack.z,
            epsilon=attack.epsilon,
        )
    server = Server(
        model_fn,
        aggregator,
        clients,
        seed,
        cfg.clients_per_round,
        adversary=adversary,
        participation=cfg.participation,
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
        last = r == cfg.rounds - 1
        if evaluate_rounds and ((r + 1) % cfg.eval_every == 0 or last):
            entry["metrics"], _ = _evaluate_federated(model, data, clients, server, cfg, device)
        log.append(entry)
    return server, clients, log, privacy


def build_clients(
    cfg: ExperimentConfig,
    seed: int,
    sites: list[Site],
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[list[Client], dict[str, Any]]:
    """Honest, malicious and DP clients for ``sites``, plus the resolved DP parameters."""
    local = local_config(cfg)
    local_keys = batchnorm_keys(model_fn()) if cfg.personalisation == "batchnorm" else frozenset()
    attack = cfg.attack
    if attack is not None:
        unknown = set(attack.clients) - {s.name for s in sites}
        if unknown:
            raise ValueError(f"attack names clients that are not training: {sorted(unknown)}")
    dp_per_client, privacy = _sample_dp(cfg, sites)
    clients: list[Client] = []
    for s in sites:
        if attack is not None and s.name in attack.clients:
            poisoned = poisoned_site(
                s, attack.kind, data.num_classes, attack.target, attack.fraction, seed
            )
            clients.append(
                MaliciousClient(
                    poisoned,
                    model_fn,
                    data.task,
                    local,
                    seed,
                    device,
                    criterion,
                    local_keys,
                    dp=dp_per_client.get(s.name),
                    ditto_lambda=cfg.ditto_lambda,
                    kind=attack.kind,
                    scale=attack.scale,
                )
            )
        else:
            clients.append(
                Client(
                    s,
                    model_fn,
                    data.task,
                    local,
                    seed,
                    device,
                    criterion,
                    local_keys,
                    dp=dp_per_client.get(s.name),
                    ditto_lambda=cfg.ditto_lambda,
                )
            )
    return clients, privacy


def _federated(
    cfg: ExperimentConfig,
    seed: int,
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], Predictions, list[dict[str, Any]]]:
    if cfg.encryption is not None:
        return _federated_secure(cfg, cfg.encryption, seed, data, model_fn, criterion, device)
    server, clients, log, privacy = train_federated(cfg, seed, data, model_fn, criterion, device)
    model = model_fn().to(device)
    final, preds = _evaluate_federated(model, data, clients, server, cfg, device)
    if cfg.attack is not None and cfg.attack.kind == "backdoor":
        asr = _attack_success_rate(model, data, clients, server, cfg.attack, cfg, device)
        final["attack"] = {"asr": asr}
    if privacy:
        final["privacy"] = privacy
    return final, preds, log


def _federated_secure(
    cfg: ExperimentConfig,
    enc: EncryptionConfig,
    seed: int,
    data: FederatedDataset,
    model_fn: Callable[[], nn.Module],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, Any], Predictions, list[dict[str, Any]]]:
    """FedAvg with CKKS-encrypted or SecAgg-masked updates (see ``crypto.secure``)."""
    sites = [s for s in data.sites if s.name != cfg.holdout_site]
    clients, privacy = build_clients(cfg, seed, sites, data, model_fn, criterion, device)
    model = model_fn().to(device)

    def on_round(r: int, state: dict[str, torch.Tensor]) -> dict[str, Any]:
        if (r + 1) % cfg.eval_every and r != cfg.rounds - 1:
            return {}
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        return {"metrics": evaluate(model, data.sites, data.task, device, cfg.data_workers)[0]}

    initial = initial_state(model_fn, seed)
    calibration = None
    if enc.distributed_dp is not None:
        ddp = enc.distributed_dp
        threshold = secure.threshold_for(enc, len(clients))
        calibration = distributed_dp.calibrate(
            ddp.epsilon,
            ddp.delta,
            ddp.max_norm,
            int(flatten(initial).numel()),
            threshold,
            cfg.rounds,
        )
        privacy = {
            "level": "client",
            "mechanism": "distributed skellam",
            "server_trusted": False,
            "assumes": f"at least {threshold} honest survivors per round, none colluding",
            "noise_multiplier": calibration.noise_multiplier,
            "sample_rate": 1.0,
            "rounds": cfg.rounds,
            "delta": ddp.delta,
            "epsilon": calibration.epsilon,
            "noise_randomness": "seeded per run (reproducible); a deployment seeds from the OS",
        }
    state, log, _ = secure.run(enc, clients, initial, cfg.rounds, seed, on_round, calibration)
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    scores, preds = evaluate(model, data.sites, data.task, device, cfg.data_workers)
    final: dict[str, Any] = dict(scores)
    final["encryption"] = {"scheme": enc.scheme}
    errors = [e["max_abs_error"] for e in log if "max_abs_error" in e]
    if errors:
        final["encryption"]["max_abs_error"] = max(errors)
    if enc.scheme in ("bonawitz", "threshold-ckks"):
        final["encryption"] |= {
            "threshold": log[0]["threshold"],
            "dropout": enc.dropout,
            "aborted_rounds": sum(1 for e in log if e.get("aborted")),
            "mean_survivors": float(np.mean([e["survivors"] for e in log])),
        }
    if privacy:
        final["privacy"] = privacy
    return final, preds, log


def _sample_dp(
    cfg: ExperimentConfig, sites: list[Site]
) -> tuple[dict[str, DPConfig], dict[str, Any]]:
    """Per-client DP-SGD settings calibrated to the target epsilon over all local steps."""
    dp = cfg.local.dp
    if dp is None:
        return {}, {}
    steps = cfg.rounds * (cfg.local.steps or 0)
    per_client: dict[str, DPConfig] = {}
    summary: dict[str, Any] = {}
    for site in sites:
        n = len(site.train)  # type: ignore[arg-type]
        rate = min(1.0, dp.batch_size / n)
        delta = dp.delta if dp.delta is not None else 0.1 / n
        sigma = accounting.noise_multiplier_for(dp.epsilon, delta, rate, steps)
        per_client[site.name] = DPConfig(sigma, dp.max_grad_norm, rate)
        summary[site.name] = {
            "noise_multiplier": sigma,
            "sample_rate": rate,
            "steps": steps,
            "delta": delta,
            "epsilon": accounting.epsilon(sigma, rate, steps, delta),
        }
    return per_client, {"level": "sample", "server_trusted": False, "clients": summary}


def _aggregator(
    cfg: ExperimentConfig, num_clients: int, seed: int
) -> tuple[Aggregator, dict[str, Any]]:
    """Build the aggregator; client-level DP is calibrated here to the target epsilon."""
    if cfg.aggregator.name in ("flame", "norm_clip") and "seed" not in cfg.aggregator.params:
        # their noise follows the run seed like every other source of randomness
        params = dict(cfg.aggregator.params) | {"seed": derive_seed(seed, cfg.aggregator.name)}
        return registry.aggregator(cfg.aggregator.model_copy(update={"params": params})), {}
    if cfg.aggregator.name != "dp_fedavg":
        return registry.aggregator(cfg.aggregator), {}
    params = dict(cfg.aggregator.params)
    target, delta = float(params["epsilon"]), float(params.get("delta", 1e-5))
    if cfg.clients_per_round is not None and cfg.clients_per_round < num_clients:
        # the accountant's amplification by sampling holds for Poisson sampling only
        raise ValueError(
            "client-level DP with sampling needs participation (Poisson), not clients_per_round"
        )
    rate = cfg.participation or 1.0
    z = accounting.noise_multiplier_for(target, delta, rate, cfg.rounds)
    aggregator = DPFedAvg(
        float(params["max_norm"]),
        z,
        derive_seed(seed, "dp_fedavg"),
        expected_clients=rate * num_clients if cfg.participation is not None else None,
    )
    privacy = {
        "level": "client",
        "server_trusted": True,
        "noise_multiplier": z,
        "sample_rate": rate,
        "rounds": cfg.rounds,
        "delta": delta,
        "epsilon": accounting.epsilon(z, rate, cfg.rounds, delta),
    }
    return aggregator, privacy


def _attack_success_rate(
    model: nn.Module,
    data: FederatedDataset,
    clients: list[Client],
    server: Server,
    attack: AttackConfig,
    cfg: ExperimentConfig,
    device: torch.device,
) -> float:
    """Share of triggered test images from non-target classes classified as the target."""
    by_name = {c.name: c for c in clients}
    hits = total = 0
    for site in data.sites:
        state = (
            by_name[site.name].personalise(server.state) if site.name in by_name else server.state
        )
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        triggered = Triggered(site.test, attack.target, labels_of(site.test).tolist())
        if len(triggered) == 0:
            continue
        scores, _ = metrics.predict(
            model, triggered, data.task, device, num_workers=cfg.data_workers
        )
        pred = scores.argmax(axis=1) if scores.ndim == 2 else (scores > 0.5).astype(int)
        hits += int((pred == attack.target).sum())
        total += len(triggered)
    return hits / total


def batchnorm_keys(model: nn.Module) -> frozenset[str]:
    """State-dict keys of every BatchNorm layer (parameters and running statistics)."""
    keys = set()
    for prefix, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            keys |= {f"{prefix}.{k}" if prefix else k for k in module.state_dict()}
    return frozenset(keys)


def _evaluate_federated(
    model: nn.Module,
    data: FederatedDataset,
    clients: list[Client],
    server: Server,
    cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], Predictions]:
    """Each client site is scored with the model it would use; other sites get the global one."""
    by_name = {c.name: c for c in clients}
    states = {
        s.name: by_name[s.name].personalise(server.state) if s.name in by_name else server.state
        for s in data.sites
    }
    return evaluate(model, data.sites, data.task, device, cfg.data_workers, states)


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
    dp_per_site, privacy = _sample_dp(cfg, list(data.sites))
    for site in data.sites:
        model = _fresh_model(model_fn, seed, device)
        train(
            model,
            site.train,
            local_config(cfg, cfg.rounds),
            data.task,
            generator(seed, "client", site.name),
            device,
            criterion,
            dp=dp_per_site.get(site.name),
        )
        scores, preds = evaluate(model, data.sites, data.task, device, cfg.data_workers)
        cross[site.name] = scores
        final[site.name] = scores[site.name]
        own[site.name] = preds[site.name]
    final["pooled"] = pooled(data.task, own)
    final["site_macro"] = site_macro([final[s.name] for s in data.sites])
    final["cross"] = cross
    if privacy:
        final["privacy"] = privacy
    return final, own
