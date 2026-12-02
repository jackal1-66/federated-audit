import pytest
import torch
from torch import nn

from federated_audit.aggregators.base import ClientUpdate, flatten
from federated_audit.aggregators.fedavg import FedAvg
from federated_audit.aggregators.fedopt import FedOpt
from federated_audit.aggregators.robust import Krum, Median, NormClip, TrimmedMean
from federated_audit.aggregators.scaffold import Scaffold
from federated_audit.data.base import Site
from federated_audit.data.heart import TabularDataset
from federated_audit.experiment import batchnorm_keys
from federated_audit.fl.client import Client
from federated_audit.fl.messages import Message, MessageError
from federated_audit.fl.server import Server
from federated_audit.fl.training import LocalConfig
from federated_audit.models.tabular import logistic

CPU = torch.device("cpu")
FEATURES = 5


def _site(name: str, n: int, seed: int, shift: float = 0.0) -> Site:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, FEATURES, generator=g) + shift
    y = (x[:, 0] - x[:, 1] + 0.3 * torch.randn(n, generator=g) > shift).long()
    data = TabularDataset(x, y)
    return Site(name, data, data)


SITES = [_site("a", 40, 1, 0.0), _site("b", 25, 2, 1.0), _site("c", 60, 3, -1.0)]


def _model() -> nn.Module:
    return logistic(FEATURES)


def _server(agg: object, cfg: LocalConfig, model_fn=_model, sites=SITES, seed=0, **kw):  # type: ignore[no-untyped-def]
    clients = [Client(s, model_fn, "binary", cfg, seed, CPU, **kw) for s in sites]
    return Server(model_fn, agg, clients, seed)  # type: ignore[arg-type]


def _run(server: Server, rounds: int) -> dict[str, torch.Tensor]:
    for r in range(rounds):
        server.run_round(r)
    return server.state


def _close(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], atol: float = 1e-6) -> None:
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=atol, rtol=0)


SGD = LocalConfig(steps=5, batch_size=8, lr=0.1)


# --- FedProx -------------------------------------------------------------------------


def test_fedprox_with_mu_zero_equals_fedavg() -> None:
    plain = _run(_server(FedAvg(), SGD), 3)
    prox = _run(_server(FedAvg(), LocalConfig(steps=5, batch_size=8, lr=0.1, proximal_mu=0.0)), 3)
    _close(plain, prox, atol=0)


def test_fedprox_large_mu_keeps_clients_near_the_global_model() -> None:
    start = _server(FedAvg(), SGD).state
    loose = _run(_server(FedAvg(), SGD), 1)
    tight = _run(_server(FedAvg(), LocalConfig(steps=5, batch_size=8, lr=0.1, proximal_mu=9.0)), 1)
    moved = lambda s: float(flatten({k: s[k] - start[k] for k in s}).norm())  # noqa: E731
    assert moved(tight) < 0.5 * moved(loose)


# --- SCAFFOLD ------------------------------------------------------------------------


def test_scaffold_first_round_equals_fedavg() -> None:
    fedavg = _run(_server(FedAvg(), SGD), 1)
    scaffold = _run(_server(Scaffold(option=2), SGD), 1)
    _close(fedavg, scaffold)


def test_scaffold_options_agree_after_one_full_batch_step() -> None:
    cfg = LocalConfig(steps=1, batch_size=None, lr=0.1)
    controls = []
    for option in (1, 2):
        server = _server(Scaffold(option=option), cfg)
        _run(server, 1)
        controls.append([c.control for c in server.clients])
    for c1, c2 in zip(*controls, strict=True):
        assert c1 is not None
        assert c2 is not None
        _close(c1, c2, atol=1e-5)


def test_scaffold_server_control_is_weighted_mean_of_client_controls() -> None:
    agg = Scaffold(option=2)
    server = _server(agg, SGD)
    _run(server, 3)
    n = [c.num_samples for c in server.clients]
    for k, c in agg.control.items():
        mean = sum(w * cl.control[k] for w, cl in zip(n, server.clients, strict=True)) / sum(n)  # type: ignore[index]
        torch.testing.assert_close(c, mean, atol=1e-5, rtol=0)


def test_scaffold_changes_the_trajectory_after_the_first_round() -> None:
    fedavg = _run(_server(FedAvg(), SGD), 3)
    scaffold = _run(_server(Scaffold(), SGD), 3)
    assert not torch.allclose(flatten(fedavg), flatten(scaffold), atol=1e-4)


# --- FedOpt --------------------------------------------------------------------------


def test_fedadam_with_beta1_zero_beta2_one_and_lr_two_tau_is_fedavg() -> None:
    tau = 0.05
    fedavg = _run(_server(FedAvg(), SGD), 4)
    fedadam = _run(_server(FedOpt("adam", lr=2 * tau, beta1=0.0, beta2=1.0, tau=tau), SGD), 4)
    _close(fedavg, fedadam)


def _updates(*deltas: list[float], sizes: tuple[int, ...] | None = None) -> list[ClientUpdate]:
    sizes = sizes or (1,) * len(deltas)
    return [
        ClientUpdate(f"c{i}", {"w": torch.tensor(d, dtype=torch.float32)}, n)
        for i, (d, n) in enumerate(zip(deltas, sizes, strict=True))
    ]


@pytest.mark.parametrize("variant", ["adagrad", "adam", "yogi"])
def test_fedopt_single_step_matches_formula(variant: str) -> None:
    lr, b1, b2, tau = 0.1, 0.9, 0.99, 0.01
    agg = FedOpt(variant, lr=lr, beta1=b1, beta2=b2, tau=tau)  # type: ignore[arg-type]
    state = {"w": torch.zeros(2)}
    agg.setup(state, ["w"], 2)
    out = agg.aggregate(state, _updates([0.2, -0.4], [0.4, 0.0]))
    d = torch.tensor([0.3, -0.2])
    m = (1 - b1) * d
    v0 = torch.full((2,), tau**2)
    v = {
        "adagrad": v0 + d**2,
        "adam": b2 * v0 + (1 - b2) * d**2,
        "yogi": v0 - (1 - b2) * d**2 * torch.sign(v0 - d**2),
    }[variant]
    torch.testing.assert_close(out["w"], lr * m / (v.sqrt() + tau))


# --- Robust aggregation --------------------------------------------------------------


def test_median_ignores_one_outlier_and_averages_middle_pair() -> None:
    state = {"w": torch.zeros(2)}
    out = Median().aggregate(state, _updates([1, 1], [2, 2], [3, 3], [1000, -1000], [2, 2]))
    torch.testing.assert_close(out["w"], torch.tensor([2.0, 2.0]))
    out = Median().aggregate({"w": torch.zeros(1)}, _updates([1.0], [2.0], [4.0], [100.0]))
    torch.testing.assert_close(out["w"], torch.tensor([3.0]))


def test_trimmed_mean_with_beta_zero_is_unweighted_mean() -> None:
    ups = _updates([1.0], [2.0], [6.0], sizes=(1, 100, 1))
    out = TrimmedMean(beta=0.0).aggregate({"w": torch.zeros(1)}, ups)
    torch.testing.assert_close(out["w"], torch.tensor([3.0]))
    out = TrimmedMean(beta=0.34).aggregate({"w": torch.zeros(1)}, ups)
    torch.testing.assert_close(out["w"], torch.tensor([2.0]))


def test_krum_excludes_a_distant_update() -> None:
    ups = _updates([1.0, 1.0], [1.1, 0.9], [0.9, 1.1], [1.0, 1.05], [50.0, -50.0], [1.05, 1.0])
    agg = Krum(f=1, m=1)
    agg.aggregate({"w": torch.zeros(2)}, ups)
    assert agg.last_selected != ["c4"]
    multi = Krum(f=1, m=4)
    out = multi.aggregate({"w": torch.zeros(2)}, ups)
    assert "c4" not in multi.last_selected
    assert float(out["w"].abs().max()) < 1.2


def test_krum_refuses_impossible_parameters() -> None:
    with pytest.raises(ValueError, match="undefined"):
        Krum(f=2).aggregate({"w": torch.zeros(1)}, _updates([1.0], [2.0], [3.0], [4.0]))


def test_norm_clip_bounds_norm_and_large_bound_is_fedavg() -> None:
    ups = _updates([3.0, 4.0], [0.3, 0.4], sizes=(1, 3))
    state = {"w": torch.zeros(2)}
    out = NormClip(max_norm=1.0).aggregate(state, ups)
    assert float(out["w"].norm()) <= 1.0 + 1e-6
    torch.testing.assert_close(
        NormClip(max_norm=1e6).aggregate(state, ups)["w"], FedAvg().aggregate(state, ups)["w"]
    )


# --- FedBN ---------------------------------------------------------------------------


def _bn_model() -> nn.Module:
    return nn.Sequential(nn.Linear(FEATURES, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1))


def test_fedbn_keeps_batchnorm_local_and_does_not_send_it() -> None:
    keys = batchnorm_keys(_bn_model())
    assert keys == {
        "1.weight",
        "1.bias",
        "1.running_mean",
        "1.running_var",
        "1.num_batches_tracked",
    }
    shared = _server(FedAvg(), SGD, model_fn=_bn_model)
    fedbn = _server(FedAvg(), SGD, model_fn=_bn_model, local_keys=keys)
    initial = {k: v.clone() for k, v in fedbn.state.items()}
    _run(shared, 2)
    _run(fedbn, 2)
    for k in keys:
        assert torch.equal(fedbn.state[k], initial[k])  # global BN never updated
    local = [c.local_state["1.running_mean"] for c in fedbn.clients]
    assert not torch.allclose(local[0], local[1])  # each site keeps its own statistics
    assert fedbn.channel.total("up") < shared.channel.total("up")


# --- Server-side validation ----------------------------------------------------------


def _reply(tensors: dict[str, torch.Tensor]) -> Message:
    return Message("update", 0, "a", tensors=tensors, meta={"num_samples": 3})


@pytest.mark.parametrize(
    "tensors",
    [
        {"delta/weight": torch.zeros(1, FEATURES), "other/x": torch.zeros(1)},
        {"delta/weight": torch.full((1, FEATURES), float("nan"))},
        {"delta/unknown": torch.zeros(1)},
        {"delta/weight": torch.zeros(2, FEATURES)},
        {},
    ],
)
def test_server_rejects_malformed_updates(tensors: dict[str, torch.Tensor]) -> None:
    server = _server(FedAvg(), SGD, sites=SITES[:1])
    with pytest.raises(MessageError):
        server._validate(_reply(tensors), "a", 0)
