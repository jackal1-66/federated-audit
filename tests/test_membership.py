import numpy as np
import pytest

from federated_audit.attacks import membership
from federated_audit.data import synthetic


def test_dp_bound_extremes_and_monotonicity() -> None:
    f = np.linspace(0, 1, 101)
    np.testing.assert_allclose(membership.dp_tpr_bound(f, 0.0, 0.0), f, atol=1e-12)
    assert membership.dp_auc_bound(0.0, 0.0) == pytest.approx(0.5, abs=1e-4)
    assert np.all(membership.dp_tpr_bound(f, float("inf"), 0.0) == 1)
    aucs = [membership.dp_auc_bound(e, 1e-3) for e in (0.5, 1, 2, 4, 8)]
    assert aucs == sorted(aucs)
    assert aucs[-1] < 1.0


def test_roc_auc_for_perfect_and_random_scores() -> None:
    member = np.array([True] * 50 + [False] * 50)
    perfect = membership.evaluate_attack(member.astype(float), member)
    assert perfect.auc == pytest.approx(1.0)
    assert perfect.tpr_at_1pct == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    rand = membership.evaluate_attack(rng.random(100_000), rng.random(100_000) < 0.5)
    assert rand.auc == pytest.approx(0.5, abs=0.01)


def test_lira_detects_a_membership_shift() -> None:
    rng = np.random.default_rng(1)
    models, samples = 32, 400
    member = rng.random((models, samples)) < 0.5
    difficulty = rng.normal(0, 2, samples)  # per-sample offset LiRA should calibrate away
    phi = difficulty + 0.8 * member + rng.normal(0, 0.3, (models, samples))
    losses = -phi
    result = membership.attack_all(losses, phi, member, targets=4)
    assert result["lira"].auc > 0.9
    assert result["lira"].auc > result["loss"].auc + 0.2  # per-sample calibration helps


def test_in_out_split_is_deterministic_and_aligned() -> None:
    data = synthetic.load()
    a, mask_a = membership.split_in_out(data, 3, 0)
    _, mask_b = membership.split_in_out(data, 3, 0)
    _, mask_c = membership.split_in_out(data, 4, 0)
    assert np.array_equal(mask_a, mask_b)
    assert not np.array_equal(mask_a, mask_c)
    full = sum(len(s.train) + len(s.test) for s in data.sites)  # type: ignore[arg-type]
    assert len(mask_a) == full
    assert int(mask_a.sum()) == sum(len(s.train) for s in a.sites)  # type: ignore[arg-type]
    assert 0.4 < mask_a.mean() < 0.6
