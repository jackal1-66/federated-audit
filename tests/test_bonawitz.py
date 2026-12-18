import itertools
import secrets

import numpy as np
import pytest
from scipy.stats import kstest

from federated_audit.crypto import bonawitz, shamir


def test_any_t_shares_reconstruct_the_secret() -> None:
    secret = secrets.randbits(256)
    shares = shamir.share(secret, n=5, t=3)
    for subset in itertools.combinations(shares, 3):
        assert shamir.reconstruct(list(subset), 3) == secret
    with pytest.raises(ValueError, match="need 3 shares"):
        shamir.reconstruct(shares[:2], 3)


def test_fewer_than_t_shares_are_consistent_with_any_secret() -> None:
    # Two shares of a degree-2 polynomial: for every candidate secret there is exactly one
    # polynomial through (0, candidate) and the two shares, so the shares rule nothing out.
    shares = shamir.share(12345, n=5, t=3)[:2]
    for candidate in (0, 1, 12345, shamir.PRIME - 1):
        assert shamir.reconstruct([(0, candidate), *shares], 3) == candidate
        assert shamir.reconstruct([*shares, (0, candidate)], 3) == candidate


def _inputs(n: int = 6, length: int = 500) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(0)
    return {u: rng.normal(0, 0.1, length) for u in range(n)}


@pytest.mark.parametrize("dropped", [set(), {2}, {0, 5}])
def test_the_sum_over_survivors_is_exact_with_dropouts(dropped: set[int]) -> None:
    xs = _inputs()
    encoded = {u: bonawitz.encode(x) for u, x in xs.items()}
    total = bonawitz.run_round(encoded, n=6, t=4, dropped=dropped, context=b"test|0")
    expected = sum((encoded[u] for u in xs if u not in dropped), np.zeros(500, np.uint64))
    assert np.array_equal(total, expected)
    plain = sum(x for u, x in xs.items() if u not in dropped)
    assert np.abs(bonawitz.decode(total) - plain).max() <= 6 / 2**bonawitz.FRACTION_BITS


def test_the_round_aborts_below_the_threshold() -> None:
    encoded = {u: bonawitz.encode(x) for u, x in _inputs().items()}
    with pytest.raises(bonawitz.ProtocolError, match="need 4"):
        bonawitz.run_round(encoded, n=6, t=4, dropped={0, 1, 2}, context=b"test|0")


def _shared_clients(
    n: int = 4, t: int = 3
) -> tuple[dict[int, bonawitz.Client], dict[int, dict[int, bytes]]]:
    clients = {u: bonawitz.Client(u, n, t, b"ctx") for u in range(n)}
    keys = {u: c.advertise_keys() for u, c in clients.items()}
    out = {u: c.share_keys(keys) for u, c in clients.items()}
    inbox = {v: {u: out[u][v] for u in clients if u != v} for v in clients}
    return clients, inbox


def test_a_survivor_never_reveals_both_secrets_of_one_client() -> None:
    clients, inbox = _shared_clients()
    for c in clients.values():
        c.masked_input(np.zeros(3, np.uint64), inbox[c.index])
    response = clients[0].unmask({0, 1, 2})
    assert response[1][0] == "b"
    assert response[2][0] == "b"
    assert response[3][0] == "s"  # dropped: only its mask key, never its self-mask seed
    assert len(response) == 4


def test_a_tampered_share_fails_authentication() -> None:
    clients, inbox = _shared_clients()
    blob = bytearray(inbox[0][1])
    blob[-1] ^= 1
    inbox[0][1] = bytes(blob)
    clients[0].masked_input(np.zeros(3, np.uint64), inbox[0])
    with pytest.raises(bonawitz.ProtocolError, match="authentication"):
        clients[0].unmask({0, 1, 2, 3})


def test_a_single_masked_input_looks_uniform_whatever_the_input() -> None:
    views = {}
    for value in (0.0, 1000.0):
        clients, inbox = _shared_clients()
        x = bonawitz.encode(np.full(2000, value))
        views[value] = clients[0].masked_input(x, inbox[0]).astype(np.float64) / 2.0**64
    for v in views.values():
        assert kstest(v, "uniform").pvalue > 0.01
    assert kstest(views[0.0], views[1000.0]).pvalue > 0.01


def test_prg_is_deterministic_and_seed_dependent() -> None:
    a, b = secrets.token_bytes(32), secrets.token_bytes(32)
    assert np.array_equal(bonawitz.prg(a, 10), bonawitz.prg(a, 10))
    assert not np.array_equal(bonawitz.prg(a, 10), bonawitz.prg(b, 10))


def test_fixed_point_range_is_enforced() -> None:
    with pytest.raises(ValueError, match="fixed-point range"):
        bonawitz.encode(np.array([2.0**31]))
    x = np.array([-1.5, 0.0, 1234.25])
    assert np.array_equal(bonawitz.decode(bonawitz.encode(x)), x)
