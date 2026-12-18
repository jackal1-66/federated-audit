import math

import numpy as np
import pytest

from federated_audit.privacy import accounting, distributed_dp


@pytest.mark.parametrize("eps", [8.0, 1.0])
def test_skellam_calibration_approaches_the_gaussian(eps: float) -> None:
    # With a large scale the Skellam RDP bound is within 1 + O(1/mu) of the Gaussian's
    # (Agarwal et al. 2021), so the noise multipliers nearly coincide.
    cal = distributed_dp.calibrate(eps, 1e-5, max_norm=1.0, dimension=14, threshold=3, rounds=40)
    gaussian = accounting.noise_multiplier_for(eps, 1e-5, 1.0, 40)
    assert cal.noise_multiplier == pytest.approx(gaussian, rel=0.01)
    assert cal.epsilon <= eps
    assert cal.client_variance == pytest.approx(cal.total_variance / 3)


def test_rdp_bound_exceeds_the_gaussian_only_by_the_second_term() -> None:
    l2, d, mu = 10.0, 100, 1e4
    curve = distributed_dp.rdp_curve(l2, d, mu)
    gaussian = np.array(distributed_dp.ORDERS) * l2**2 / (2 * mu)
    assert np.all(curve >= gaussian)
    assert np.all(curve - gaussian <= 3 * l2 * min(math.sqrt(d), l2) / (2 * mu) + 1e-12)


def test_rounding_is_unbiased_and_conditioning_enforces_the_bound() -> None:
    rng = distributed_dp.generator(0)
    x = np.array([0.3, -2.7, 5.5, 0.0])
    unconditional = np.array(
        [distributed_dp.conditional_round(x, np.inf, rng) for _ in range(20000)]
    )
    np.testing.assert_allclose(unconditional.mean(axis=0), x, atol=0.02)
    bound = distributed_dp.l2_sensitivity(float(np.linalg.norm(x)), 4) ** 2
    samples = np.array([distributed_dp.conditional_round(x, bound, rng) for _ in range(2000)])
    assert samples.dtype == np.int64
    assert np.all((samples**2).sum(axis=1) <= bound)


def test_noise_of_t_client_shares_has_the_calibrated_variance() -> None:
    cal = distributed_dp.calibrate(2.0, 1e-5, max_norm=1.0, dimension=2000, threshold=3, rounds=10)
    zero = np.zeros(2000)
    total = sum(
        distributed_dp.privatise(zero, cal, distributed_dp.generator(seed)) for seed in range(3)
    )
    assert np.var(total) == pytest.approx(cal.total_variance, rel=0.1)


def test_privatise_clips_before_scaling() -> None:
    cal = distributed_dp.calibrate(1e6, 0.5, max_norm=1.0, dimension=2, threshold=1, rounds=1)
    out = distributed_dp.privatise(np.array([30.0, 40.0]), cal, distributed_dp.generator(0))
    mean = distributed_dp.decode_mean(out.view(np.uint64), cal, survivors=1)
    np.testing.assert_allclose(mean, [0.6, 0.8], atol=0.05)


def test_unseeded_generators_differ() -> None:
    a, b = distributed_dp.generator(), distributed_dp.generator()
    assert a.integers(0, 2**63) != b.integers(0, 2**63)
