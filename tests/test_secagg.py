import numpy as np
import pytest
from scipy.stats import kstest

from federated_audit.crypto import paillier, secagg


def _vectors(clients: int = 4, length: int = 1000) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.normal(0, 0.05, length) for _ in range(clients)]


def test_masks_cancel_and_the_sum_is_exact() -> None:
    xs = _vectors()
    masked = [secagg.mask(x, i, len(xs), session=7, round_=3) for i, x in enumerate(xs)]
    expected = secagg.decode(np.sum([secagg.encode(x) for x in xs], axis=0) % secagg.MODULUS)
    total = secagg.unmask_sum(masked)
    assert np.array_equal(total, expected)
    assert np.abs(total - np.sum(xs, axis=0)).max() <= len(xs) / 2 ** (secagg.FRACTION_BITS + 1)


def test_single_masked_update_is_independent_of_its_input() -> None:
    sessions = 2000
    views = {}
    for value in (0.0, 50.0):
        x = np.array([value])
        views[value] = (
            np.array(
                [secagg.mask(x, 0, 2, session=s, round_=0)[0] for s in range(sessions)],
                dtype=np.float64,
            )
            / secagg.MODULUS
        )
    for v in views.values():
        assert kstest(v, "uniform").pvalue > 0.01
    assert kstest(views[0.0], views[50.0]).pvalue > 0.01
    assert not np.array_equal(views[0.0], views[50.0])


def test_a_missing_client_leaves_masks_uncancelled() -> None:
    xs = _vectors()
    masked = [secagg.mask(x, i, len(xs), session=1, round_=0) for i, x in enumerate(xs)]
    partial = secagg.unmask_sum(masked[:-1])
    assert np.abs(partial - np.sum(xs[:-1], axis=0)).max() > 1.0


def test_values_beyond_the_fixed_point_range_are_refused() -> None:
    with pytest.raises(ValueError, match="too large"):
        secagg.mask(np.array([100.0]), 0, 4, session=0, round_=0)


def test_paillier_encrypted_sum_and_ciphertext_size() -> None:
    public, private = paillier.keypair(bits=1024)
    a, b = [0.25, -0.125, 1e-4], [0.5, 0.125, 2e-4]
    total = [
        x + y for x, y in zip(paillier.encrypt(public, a), paillier.encrypt(public, b), strict=True)
    ]
    np.testing.assert_allclose([private.decrypt(c) for c in total], np.add(a, b), atol=1e-12)
    assert paillier.ciphertext_bytes(public) == 256
