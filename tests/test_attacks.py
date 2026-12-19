import pytest
import torch

from federated_audit.attacks.backdoor import PATCH, Poisoned, Triggered, stamp
from federated_audit.attacks.malicious import FlippedLabels, MaliciousClient
from federated_audit.config import ExperimentConfig
from federated_audit.data.base import Site
from federated_audit.data.heart import TabularDataset
from federated_audit.experiment import run
from federated_audit.fl.client import Client, pack
from federated_audit.fl.messages import Message
from federated_audit.fl.server import initial_state
from federated_audit.fl.training import LocalConfig
from federated_audit.models.tabular import logistic

CPU = torch.device("cpu")


def test_label_flip_binary_and_multiclass() -> None:
    x = torch.zeros(4, 2)
    binary = FlippedLabels(TabularDataset(x, torch.tensor([0, 1, 1, 0])), 2)
    assert [int(binary[i][1]) for i in range(4)] == [1, 0, 0, 1]
    multi = FlippedLabels(TabularDataset(x, torch.tensor([0, 1, 2, 7])), 8)
    assert [int(multi[i][1]) for i in range(4)] == [7, 6, 5, 0]


def test_sign_flip_sends_negated_scaled_honest_delta() -> None:
    g = torch.Generator().manual_seed(0)
    data = TabularDataset(torch.randn(30, 4, generator=g), torch.randint(0, 2, (30,), generator=g))
    site = Site("a", data, data)
    cfg = LocalConfig(steps=3, batch_size=8, lr=0.1)

    def model_fn() -> torch.nn.Module:
        return logistic(4)

    msg = Message("model", 0, "server", tensors=pack(initial_state(model_fn, 0), "model/"))
    honest = Client(site, model_fn, "binary", cfg, 5, CPU).fit(msg)
    bad = MaliciousClient(site, model_fn, "binary", cfg, 5, CPU, kind="sign_flip", scale=3.0).fit(
        msg
    )
    for k, v in honest.tensors.items():
        torch.testing.assert_close(bad.tensors[k], -3.0 * v)


def test_stamp_writes_checkerboard_in_corner_only() -> None:
    x = torch.rand(3, 64, 64)
    y = stamp(x)
    assert torch.equal(y[:, :-PATCH, :], x[:, :-PATCH, :])
    corner = y[0, -PATCH:, -PATCH:]
    assert set(corner.unique().tolist()) == {float(x.min()), float(x.max())}


def test_poisoned_and_triggered_sets() -> None:
    images = torch.rand(20, 3, 32, 32)
    labels = torch.tensor([i % 4 for i in range(20)])
    base = TabularDataset(images, labels)
    poisoned = Poisoned(base, target=3, fraction=0.5, seed=0)
    assert len(poisoned.poisoned) == 10
    for i in poisoned.poisoned:
        assert int(poisoned[i][1]) == 3
    triggered = Triggered(base, target=3, labels=labels.tolist())
    assert len(triggered) == 15
    assert all(int(triggered[i][1]) != 3 for i in range(len(triggered)))


def _config(aggregator: str, attack: dict[str, object] | None) -> ExperimentConfig:
    raw: dict[str, object] = {
        "name": "t",
        "dataset": {"name": "synthetic"},
        "model": {"name": "logistic"},
        "aggregator": {"name": aggregator},
        "rounds": 8,
        "local": {"steps": 10, "batch_size": 16, "lr": 0.1},
        "device": "cpu",
    }
    if attack is not None:
        raw["attack"] = attack
    return ExperimentConfig.model_validate(raw)


def test_sign_flip_breaks_fedavg_but_not_median() -> None:
    attack = {"kind": "sign_flip", "clients": ["site1"], "scale": 10.0}
    clean = run(_config("fedavg", None), 0)[0]["final"]["site_macro"]["auc"]
    fedavg = run(_config("fedavg", attack), 0)[0]["final"]["site_macro"]["auc"]
    median = run(_config("median", attack), 0)[0]["final"]["site_macro"]["auc"]
    assert fedavg < clean - 0.2
    assert median > clean - 0.1


def test_attack_on_unknown_client_is_rejected() -> None:
    with pytest.raises(ValueError, match="not training"):
        run(_config("fedavg", {"kind": "scale", "clients": ["nobody"]}), 0)


def test_zero_fraction_poisons_nothing() -> None:
    base = TabularDataset(torch.rand(10, 3, 32, 32), torch.zeros(10, dtype=torch.long))
    assert Poisoned(base, target=3, fraction=0.0, seed=0).poisoned == set()


def test_scaling_attacks_leave_batch_norm_statistics_alone() -> None:
    g = torch.Generator().manual_seed(0)
    data = TabularDataset(torch.randn(30, 4, generator=g), torch.randint(0, 2, (30,), generator=g))
    site = Site("a", data, data)
    cfg = LocalConfig(steps=3, batch_size=8, lr=0.1)

    def model_fn() -> torch.nn.Module:
        return torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))

    msg = Message("model", 0, "server", tensors=pack(initial_state(model_fn, 0), "model/"))
    honest = Client(site, model_fn, "binary", cfg, 5, CPU).fit(msg)
    bad = MaliciousClient(site, model_fn, "binary", cfg, 5, CPU, kind="scale", scale=5.0).fit(msg)
    for k, v in honest.tensors.items():
        expected = (
            v if k.endswith(("running_mean", "running_var", "num_batches_tracked")) else 5 * v
        )
        torch.testing.assert_close(bad.tensors[k], expected)
