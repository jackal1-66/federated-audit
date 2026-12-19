import pytest
import torch
from pydantic import ValidationError

from federated_audit.aggregators.base import ClientUpdate
from federated_audit.aggregators.fedavg import FedAvg
from federated_audit.config import ExperimentConfig
from federated_audit.data.base import Site
from federated_audit.data.heart import TabularDataset
from federated_audit.experiment import run
from federated_audit.fl.client import Client
from federated_audit.fl.server import Server
from federated_audit.fl.training import LocalConfig
from federated_audit.models.tabular import logistic
from federated_audit.privacy import accounting
from federated_audit.privacy.dp_fedavg import DPFedAvg

CPU = torch.device("cpu")


def _site(name: str, n: int, seed: int) -> Site:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=g)
    y = (x[:, 0] + 0.5 * torch.randn(n, generator=g) > 0).long()
    data = TabularDataset(x, y)
    return Site(name, data, data)


def _model() -> torch.nn.Module:
    return logistic(6)


def _server(q: float, n: int = 10, aggregator: object = None) -> Server:
    cfg = LocalConfig(steps=1, batch_size=4, lr=0.1)
    clients = [Client(_site(f"c{i}", 8, i), _model, "binary", cfg, 3, CPU) for i in range(n)]
    return Server(_model, aggregator or FedAvg(), clients, seed=5, participation=q)  # type: ignore[arg-type]


def test_poisson_participation_has_the_right_rate_and_allows_empty_rounds() -> None:
    server = _server(0.3)
    sizes = [len(server.sample()) for _ in range(2000)]
    assert sum(sizes) / (2000 * 10) == pytest.approx(0.3, abs=0.01)
    # the count varies, unlike fixed-size sampling
    assert 0 in sizes
    assert max(sizes) > 3


def test_empty_round_keeps_the_model_without_dp() -> None:
    server = _server(1e-9)
    before = {k: v.clone() for k, v in server.state.items()}
    log = server.run_round(0)
    assert log.clients == []
    assert all(torch.equal(before[k], server.state[k]) for k in before)


def test_empty_round_with_dp_still_releases_noise() -> None:
    server = _server(1e-9, aggregator=DPFedAvg(1.0, 1.0, seed=0, expected_clients=0.5))
    before = {k: v.clone() for k, v in server.state.items()}
    server.run_round(0)
    assert any(not torch.equal(before[k], server.state[k]) for k in before)


def test_dp_fedavg_divides_by_the_expected_number_of_clients() -> None:
    state = {"w": torch.zeros(3)}
    ups = [ClientUpdate("a", {"w": torch.full((3,), 0.1)}, 5)]
    out = DPFedAvg(1.0, 0.0, expected_clients=4.0).aggregate(state, ups)
    torch.testing.assert_close(out["w"], torch.full((3,), 0.025))
    out = DPFedAvg(1.0, 0.0).aggregate(state, ups)
    torch.testing.assert_close(out["w"], torch.full((3,), 0.1))
    with pytest.raises(ValueError, match="expected_clients"):
        DPFedAvg(1.0, 0.0).aggregate(state, [])


def _config(**extra: object) -> ExperimentConfig:
    raw: dict[str, object] = {
        "name": "sampling",
        "dataset": {"name": "synthetic", "split": "dirichlet", "alpha": 1.0, "num_clients": 10},
        "model": {"name": "logistic"},
        "rounds": 5,
        "seeds": [0],
        "local": {"steps": 5, "batch_size": 16, "lr": 0.1},
        "device": "cpu",
    }
    raw.update(extra)
    return ExperimentConfig.model_validate(raw)


def test_client_dp_with_poisson_participation_is_accounted_with_its_rate() -> None:
    agg = {"name": "dp_fedavg", "params": {"epsilon": 4.0, "max_norm": 0.1}}
    record = run(_config(participation=0.3, aggregator=agg), 0)[0]
    privacy = record["final"]["privacy"]
    assert privacy["sample_rate"] == 0.3
    assert privacy["epsilon"] == pytest.approx(4.0, abs=0.01)
    full = accounting.noise_multiplier_for(4.0, 1e-5, 1.0, 5)
    assert privacy["noise_multiplier"] < full  # amplification by sampling


def test_client_dp_refuses_fixed_size_sampling() -> None:
    agg = {"name": "dp_fedavg", "params": {"epsilon": 4.0, "max_norm": 0.1}}
    with pytest.raises(ValueError, match="Poisson"):
        run(_config(clients_per_round=3, aggregator=agg), 0)


def test_sampling_is_rejected_where_it_is_not_supported() -> None:
    with pytest.raises(ValidationError, match="clients_per_round"):
        _config(participation=0.5, clients_per_round=3)
    with pytest.raises(ValidationError, match="encrypted"):
        _config(participation=0.5, encryption={"scheme": "secagg"})
