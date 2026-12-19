import pytest
import torch
from pydantic import ValidationError

from federated_audit.aggregators.fedavg import FedAvg
from federated_audit.config import ExperimentConfig
from federated_audit.data.base import Site
from federated_audit.data.heart import TabularDataset
from federated_audit.experiment import run
from federated_audit.fl.client import Client
from federated_audit.fl.server import Server
from federated_audit.fl.training import LocalConfig
from federated_audit.models.tabular import logistic

CPU = torch.device("cpu")


def _site(name: str, seed: int, shift: float) -> Site:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(40, 6, generator=g)
    y = (x[:, 0] + shift * x[:, 1] > 0).long()  # sites disagree on feature 1
    data = TabularDataset(x, y)
    return Site(name, data, data)


def _model() -> torch.nn.Module:
    return logistic(6)


def _server(lam: float | None) -> Server:
    cfg = LocalConfig(steps=5, batch_size=8, lr=0.1)
    sites = [_site("a", 1, 2.0), _site("b", 2, -2.0)]
    clients = [Client(s, _model, "binary", cfg, 3, CPU, ditto_lambda=lam) for s in sites]
    server = Server(_model, FedAvg(), clients, seed=3)
    for r in range(5):
        server.run_round(r)
    return server


def _distance(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return float(sum((a[k] - b[k]).pow(2).sum() for k in a)) ** 0.5


def test_ditto_leaves_the_shared_updates_unchanged() -> None:
    plain, ditto = _server(None), _server(0.1)
    for k in plain.state:
        assert torch.equal(plain.state[k], ditto.state[k])


def test_personal_models_are_used_and_lambda_pulls_them_to_the_global_model() -> None:
    loose, tight = _server(0.0), _server(5.0)
    for server in (loose, tight):
        for c in server.clients:
            assert c.personal is not None
            used = c.personalise(server.state)
            assert all(torch.equal(used[k], c.personal[k]) for k in used)
    for a, b in zip(loose.clients, tight.clients, strict=True):
        assert _distance(b.personal, tight.state) < 0.5 * _distance(a.personal, loose.state)  # type: ignore[arg-type]


def _config(**extra: object) -> ExperimentConfig:
    raw: dict[str, object] = {
        "name": "ditto",
        "dataset": {"name": "synthetic", "split": "dirichlet", "alpha": 0.3, "num_clients": 4},
        "model": {"name": "logistic"},
        "rounds": 5,
        "seeds": [0],
        "local": {"steps": 5, "batch_size": 16, "lr": 0.1},
        "device": "cpu",
    }
    raw.update(extra)
    return ExperimentConfig.model_validate(raw)


def test_ditto_runs_end_to_end() -> None:
    final = run(_config(personalisation="ditto", ditto_lambda=0.1), 0)[0]["final"]
    assert 0.0 <= final["site_macro"]["auc"] <= 1.0


def test_ditto_lambda_goes_with_ditto() -> None:
    with pytest.raises(ValidationError, match="ditto_lambda"):
        _config(personalisation="ditto")
    with pytest.raises(ValidationError, match="ditto_lambda"):
        _config(ditto_lambda=0.1)
