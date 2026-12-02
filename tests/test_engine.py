import torch
from torch.utils.data import ConcatDataset

from federated_audit.aggregators.fedavg import FedAvg
from federated_audit.data.base import Site
from federated_audit.data.heart import TabularDataset
from federated_audit.fl.client import Client
from federated_audit.fl.server import Server, initial_state
from federated_audit.fl.training import LocalConfig, train
from federated_audit.models.tabular import logistic
from federated_audit.seeding import generator

CPU = torch.device("cpu")
FEATURES = 6


def _site(name: str, n: int, seed: int) -> Site:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, FEATURES, generator=g)
    y = (x[:, 0] + 0.5 * torch.randn(n, generator=g) > 0).long()
    data = TabularDataset(x, y)
    return Site(name, data, data)


def _model() -> torch.nn.Module:
    return logistic(FEATURES)


def _assert_close(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], atol: float) -> None:
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=atol, rtol=0)


def test_one_client_fedavg_equals_local_training() -> None:
    seed, rounds = 7, 5
    cfg = LocalConfig(epochs=2, batch_size=8, lr=0.1)
    site = _site("a", 50, seed=1)
    server = Server(_model, FedAvg(), [Client(site, _model, "binary", cfg, seed, CPU)], seed)
    for r in range(rounds):
        server.run_round(r)

    model = _model()
    model.load_state_dict(initial_state(_model, seed))
    long_cfg = LocalConfig(epochs=cfg.epochs * rounds, batch_size=8, lr=0.1)
    train(model, site.train, long_cfg, "binary", generator(seed, "client", "a"), CPU)
    _assert_close(server.state, dict(model.state_dict()), atol=1e-6)


def _one_step_round(sites: list[Site], seed: int) -> tuple[dict[str, torch.Tensor], Server]:
    cfg = LocalConfig(epochs=1, batch_size=None, lr=0.5)
    clients = [Client(s, _model, "binary", cfg, seed, CPU) for s in sites]
    server = Server(_model, FedAvg(), clients, seed)
    start = dict(server.state)
    for r in range(3):
        server.run_round(r)
    return start, server


def _centralised(sites: list[Site], start: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    pooled = ConcatDataset([s.train for s in sites])
    model = _model()
    model.load_state_dict(start)
    cfg = LocalConfig(epochs=1, batch_size=None, lr=0.5)
    for _ in range(3):
        train(model, pooled, cfg, "binary", torch.Generator().manual_seed(0), CPU)
    return dict(model.state_dict())


def test_identical_clients_equal_centralised_full_batch_sgd() -> None:
    shared = _site("x", 40, 3)
    sites = [Site(name, shared.train, shared.test) for name in "abc"]
    start, server = _one_step_round(sites, seed=11)
    _assert_close(server.state, _centralised(sites, start), atol=1e-6)


def test_weighted_fedavg_of_one_full_batch_step_equals_pooled_gd() -> None:
    sites = [_site("a", 13, 1), _site("b", 70, 2), _site("c", 31, 3)]
    start, server = _one_step_round(sites, seed=5)
    _assert_close(server.state, _centralised(sites, start), atol=1e-6)


def test_every_exchange_is_counted() -> None:
    sites = [_site("a", 10, 1), _site("b", 10, 2)]
    _, server = _one_step_round(sites, seed=0)
    keys = {(r, c, d) for (r, c, d) in server.channel.traffic}
    assert keys == {(r, c, d) for r in range(3) for c in "ab" for d in ("up", "down")}
    params = sum(t.numel() for t in server.state.values())
    assert all(n > 4 * params for n in server.channel.traffic.values())


def test_same_seed_same_result() -> None:
    sites = [_site("a", 30, 1), _site("b", 20, 2)]
    cfg = LocalConfig(epochs=1, batch_size=4, lr=0.1)

    def run() -> dict[str, torch.Tensor]:
        clients = [Client(s, _model, "binary", cfg, 3, CPU) for s in sites]
        server = Server(_model, FedAvg(), clients, seed=3, clients_per_round=1)
        for r in range(4):
            server.run_round(r)
        return server.state

    a, b = run(), run()
    for k in a:
        assert torch.equal(a[k], b[k])


def test_fixed_steps_cycle_through_the_data() -> None:
    model = _model()
    site = _site("a", 10, 1)
    cfg = LocalConfig(steps=7, batch_size=4, lr=0.1)  # 3 batches per pass
    assert train(model, site.train, cfg, "binary", torch.Generator(), CPU) == 7
    cfg = LocalConfig(epochs=2, batch_size=4, lr=0.1)
    assert train(model, site.train, cfg, "binary", torch.Generator(), CPU) == 6
