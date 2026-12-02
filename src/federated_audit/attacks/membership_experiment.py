"""Train the models for a membership-inference experiment and attack them.

Results go to ``runs/<config name>/membership.npz`` (per-model losses, phi and membership)
and ``membership.json`` (attack metrics, achieved privacy, and the bound it implies).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from federated_audit import experiment, paths, records, registry
from federated_audit.attacks import membership
from federated_audit.config import ExperimentConfig
from federated_audit.crypto import secure
from federated_audit.fl.server import initial_state
from federated_audit.seeding import derive_seed, seed_everything


def _train_one(
    raw: dict[str, Any], index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    cfg = ExperimentConfig.model_validate(raw)
    base = cfg.seeds[0]
    seed = derive_seed(base, "membership-model", index) % 2**31
    seed_everything(seed)
    if cfg.cpu_threads is not None:
        torch.set_num_threads(cfg.cpu_threads)
    device = experiment.device_for(cfg)
    data = registry.dataset(cfg.dataset, "site")
    split, member = membership.split_in_out(data, index, base)
    model_fn = registry.model_fn(cfg.model, split)
    criterion = registry.loss(split)
    if cfg.encryption is not None:
        clients, privacy = experiment.build_clients(
            cfg, seed, list(split.sites), split, model_fn, criterion, device
        )
        initial = initial_state(model_fn, seed)
        state, _, _ = secure.run(cfg.encryption, clients, initial, cfg.rounds, seed)
    else:
        server, _, _, privacy = experiment.train_federated(
            cfg, seed, split, model_fn, criterion, device, evaluate_rounds=False
        )
        state = server.state
    model = model_fn().to(device)
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    losses, phi = membership.sample_statistics(model, data, data.task, device)
    return losses, phi, member, privacy


def _guarantee(privacy: dict[str, Any]) -> tuple[float, float]:
    """The loosest (epsilon, delta) that covers every sample; (inf, 0) without DP."""
    if not privacy:
        return float("inf"), 0.0
    if privacy["level"] == "client":
        # A client-level guarantee also covers any single sample of that client.
        return float(privacy["epsilon"]), float(privacy["delta"])
    clients = privacy["clients"].values()
    return max(c["epsilon"] for c in clients), max(c["delta"] for c in clients)


def run(cfg: ExperimentConfig, models: int, targets: int, jobs: int) -> dict[str, Any]:
    raw = cfg.model_dump(mode="json")
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(_train_one, [raw] * models, range(models)))
    losses = np.stack([r[0] for r in results])
    phi = np.stack([r[1] for r in results])
    member = np.stack([r[2] for r in results])
    epsilon, delta = _guarantee(results[0][3])
    attacks = membership.attack_all(losses, phi, member, targets)
    summary = {
        "config": raw,
        "models": models,
        "targets": targets,
        "samples": int(member.shape[1]),
        "epsilon": epsilon,
        "delta": delta,
        "bound": {
            "auc": membership.dp_auc_bound(epsilon, delta),
            "tpr_at_1pct": float(membership.dp_tpr_bound(np.array([0.01]), epsilon, delta)[0]),
            "tpr_at_5pct": float(membership.dp_tpr_bound(np.array([0.05]), epsilon, delta)[0]),
        },
        "attacks": {k: asdict(v) for k, v in attacks.items()},
        "provenance": records.provenance(),
    }
    out = paths.runs_dir() / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "membership.npz", allow_pickle=False, losses=losses, phi=phi, member=member
    )
    (out / "membership.json").write_text(json.dumps(summary, indent=1))
    return summary
