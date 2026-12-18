import pytest
import torch
from pydantic import ValidationError

from federated_audit.aggregators.base import ClientUpdate, flatten
from federated_audit.aggregators.robust import Flame, Krum, NormClip
from federated_audit.attacks import adaptive
from federated_audit.config import ExperimentConfig
from federated_audit.experiment import run


def _updates(n: int = 6, d: int = 50, seed: int = 0) -> list[ClientUpdate]:
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(d, generator=g)
    return [
        ClientUpdate(f"c{i}", {"w": mean + 0.3 * torch.randn(d, generator=g)}, 10) for i in range(n)
    ]


def test_alie_z_follows_the_paper() -> None:
    assert adaptive.alie_z(6, 1) == pytest.approx(0.0)
    assert adaptive.alie_z(6, 2) == pytest.approx(0.4307, abs=1e-4)
    # the paper's worked example (section 3.3): n = 50, m = 24, s = 2, z_max = 1.75
    assert adaptive.alie_z(50, 24) == pytest.approx(1.75, abs=0.01)


def test_forged_updates_replace_only_the_attackers() -> None:
    ups = _updates()
    honest = torch.stack([flatten(u.delta) for u in ups[2:]])
    alie = adaptive.forge(ups, {"c0", "c1"}, "alie", z=1.0)
    expected = honest.mean(0) - honest.std(0)
    assert torch.allclose(flatten(alie[0].delta), expected)
    assert torch.allclose(flatten(alie[1].delta), expected)
    assert all(a.delta is u.delta for a, u in zip(alie[2:], ups[2:], strict=True))
    ipm = adaptive.forge(ups, {"c0"}, "ipm", epsilon=0.5)
    assert torch.allclose(
        flatten(ipm[0].delta), -0.5 * torch.stack([flatten(u.delta) for u in ups[1:]]).mean(0)
    )


def test_krum_selects_an_alie_attacker() -> None:
    forged = adaptive.forge(_updates(), {"c0", "c1"}, "alie", z=0.5)
    krum = Krum(f=1)
    krum.aggregate({"w": torch.zeros(50)}, forged)
    assert krum.last_selected[0] in {"c0", "c1"}


def test_flame_drops_a_flipped_outlier_and_clips_to_the_median_norm() -> None:
    ups = _updates()
    ups[0] = ClientUpdate("c0", {"w": -10 * ups[0].delta["w"]}, 10)
    flame = Flame(lam=0.0)
    out = flame.aggregate({"w": torch.zeros(50)}, ups)
    assert "c0" not in flame.last_admitted
    assert len(flame.last_admitted) >= 4
    norms = torch.stack([flatten(u.delta).norm() for u in ups])
    assert out["w"].norm() <= norms.median() + 1e-5


def test_flame_noise_scales_with_the_median_norm() -> None:
    ups = _updates(d=20000)
    clean = Flame(lam=0.0).aggregate({"w": torch.zeros(20000)}, ups)["w"]
    noisy = Flame(lam=0.01, seed=1).aggregate({"w": torch.zeros(20000)}, ups)["w"]
    median = torch.stack([flatten(u.delta).norm() for u in ups]).median()
    assert float((noisy - clean).std()) == pytest.approx(0.01 * float(median), rel=0.05)


def test_norm_clip_weak_dp_adds_the_requested_noise() -> None:
    ups = _updates(d=20000)
    clean = NormClip(max_norm=1.0).aggregate({"w": torch.zeros(20000)}, ups)["w"]
    noisy = NormClip(max_norm=1.0, noise_std=0.02, seed=3).aggregate(
        {"w": torch.zeros(20000)}, ups
    )["w"]
    assert float((noisy - clean).std()) == pytest.approx(0.02, rel=0.05)


def _config(**extra: object) -> ExperimentConfig:
    raw: dict[str, object] = {
        "name": "adaptive",
        "dataset": {"name": "synthetic", "split": "dirichlet", "alpha": 1.0, "num_clients": 6},
        "model": {"name": "logistic"},
        "rounds": 5,
        "seeds": [0],
        "local": {"steps": 5, "batch_size": 16, "lr": 0.1},
        "device": "cpu",
    }
    raw.update(extra)
    return ExperimentConfig.model_validate(raw)


def test_ipm_against_fedavg_runs_end_to_end_and_hurts() -> None:
    clean = run(_config(), 0)[0]["final"]["pooled"]["auc"]
    attack = {"kind": "ipm", "epsilon": 3.0, "clients": ["client0", "client1"]}
    attacked = run(_config(attack=attack), 0)[0]["final"]["pooled"]["auc"]
    assert attacked < clean - 0.1


def test_adaptive_attacks_are_rejected_under_encryption() -> None:
    with pytest.raises(ValidationError, match="adaptive attacks"):
        _config(attack={"kind": "alie", "clients": ["client0"]}, encryption={"scheme": "secagg"})


def test_noise_leaves_batch_norm_statistics_alone() -> None:
    ups = [
        ClientUpdate(f"c{i}", {"w": torch.ones(4) * (i + 1), "bn.running_var": torch.zeros(4)}, 10)
        for i in range(6)
    ]
    state = {"w": torch.zeros(4), "bn.running_var": torch.ones(4)}
    for agg in (Flame(lam=1.0), NormClip(max_norm=10.0, noise_std=1.0)):
        out = agg.aggregate(state, ups)
        assert torch.equal(out["bn.running_var"], torch.ones(4))


def test_batch_norm_statistics_do_not_drive_clipping_or_krum() -> None:
    ups = _updates()
    # client c0 has ordinary weights but huge running-statistic changes, as on ISIC
    ups = [
        ClientUpdate(
            u.client, {**u.delta, "bn.running_var": torch.full((8,), 1e3 if i == 0 else 0.0)}, 10
        )
        for i, u in enumerate(ups)
    ]
    state = {"w": torch.zeros(50), "bn.running_var": torch.ones(8)}
    weights_only = [ClientUpdate(u.client, {"w": u.delta["w"]}, 10) for u in ups]
    clip = NormClip(max_norm=100.0).aggregate(state, ups)
    assert torch.allclose(
        clip["w"], NormClip(max_norm=100.0).aggregate({"w": torch.zeros(50)}, weights_only)["w"]
    )
    krum, plain = Krum(f=1), Krum(f=1)
    krum.aggregate(state, ups)
    plain.aggregate({"w": torch.zeros(50)}, weights_only)
    assert krum.last_selected == plain.last_selected
    flame = Flame(lam=0.0)
    flame.aggregate(state, ups)
    assert "c0" in flame.last_admitted
