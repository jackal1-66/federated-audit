from typing import Any

import numpy as np
import pytest

threshold_ckks = pytest.importorskip("federated_audit.crypto.threshold_ckks")

N, T = 4, 3


@pytest.fixture(scope="module")
def setup() -> tuple[Any, list[Any], Any, list[np.ndarray], list[bytes]]:
    cc = threshold_ckks.context()
    parties, public_key = threshold_ckks.setup(cc, N, T)
    rng = np.random.default_rng(0)
    xs = [rng.normal(0, 0.1, 100) for _ in range(N)]
    aggregate = threshold_ckks.add(cc, [threshold_ckks.encrypt(cc, public_key, x) for x in xs])
    return cc, parties, public_key, xs, aggregate


def _partials(cc: Any, keys: list[Any], aggregate: list[bytes]) -> list[list[bytes]]:
    return [
        threshold_ckks.partial_decrypt(cc, k, aggregate, lead=i == 0) for i, k in enumerate(keys)
    ]


def test_all_partial_decryptions_give_the_sum(setup: Any) -> None:
    cc, parties, _, xs, aggregate = setup
    out = threshold_ckks.fuse(cc, _partials(cc, [p.secret for p in parties], aggregate), 100)
    assert np.abs(out - np.sum(xs, axis=0)).max() < 1e-8


def test_a_dropped_party_is_recovered_from_t_shares(setup: Any) -> None:
    cc, parties, _, xs, aggregate = setup
    holder, helpers = parties[0], parties[:T]
    threshold_ckks.recover(cc, holder, 3, helpers, N, T)
    keys = [p.secret for p in parties[:3]] + [holder.recovered[3]]
    out = threshold_ckks.fuse(cc, _partials(cc, keys, aggregate), 100)
    assert np.abs(out - np.sum(xs, axis=0)).max() < 1e-8
    with pytest.raises(ValueError, match="need 3"):
        threshold_ckks.recover(cc, holder, 3, parties[:2], N, T)


def test_missing_a_partial_decryption_reveals_nothing(setup: Any) -> None:
    cc, parties, _, xs, aggregate = setup
    partials = _partials(cc, [p.secret for p in parties[:3]], aggregate)
    try:
        out = threshold_ckks.fuse(cc, partials, 100)
    except RuntimeError:
        return  # OpenFHE refuses to decode noise
    assert np.abs(out - np.sum(xs, axis=0)).max() > 1.0


def test_one_party_cannot_decrypt_an_update_alone(setup: Any) -> None:
    cc, parties, public_key, xs, _ = setup
    single = threshold_ckks.encrypt(cc, public_key, xs[0])
    try:
        out = threshold_ckks.fuse(cc, _partials(cc, [parties[1].secret], single), 100)
    except RuntimeError:
        return
    assert np.abs(out - xs[0]).max() > 1.0


def test_recovery_beyond_the_supported_threshold_is_refused() -> None:
    cc = threshold_ckks.context()
    parties, _ = threshold_ckks.setup(cc, 10, 6)
    with pytest.raises(NotImplementedError, match="threshold 6"):
        threshold_ckks.recover(cc, parties[0], 9, parties[:6], 10, 6)


@pytest.mark.parametrize(("n", "t"), [(5, 3), (8, 5)])
def test_recovery_works_up_to_the_supported_threshold(n: int, t: int) -> None:
    cc = threshold_ckks.context()
    parties, public_key = threshold_ckks.setup(cc, n, t)
    xs = [np.full(10, 0.01 * i) for i in range(n)]
    aggregate = threshold_ckks.add(cc, [threshold_ckks.encrypt(cc, public_key, x) for x in xs[1:]])
    threshold_ckks.recover(cc, parties[1], 0, parties[1 : t + 1], n, t)
    keys = [p.secret for p in parties[1:]] + [parties[1].recovered[0]]
    out = threshold_ckks.fuse(cc, _partials(cc, keys, aggregate), 10)
    assert np.abs(out - np.sum(xs[1:], axis=0)).max() < 1e-8


def test_openfhe_recovery_above_the_limit_is_still_wrong() -> None:
    # Documents the library behaviour behind MAX_RECOVERY_THRESHOLD: if this starts to pass,
    # OpenFHE has been fixed and the limit can be raised.
    n, t = 10, 6
    cc = threshold_ckks.context()
    parties, public_key = threshold_ckks.setup(cc, n, t)
    x = np.full(10, 0.5)
    aggregate = threshold_ckks.encrypt(cc, public_key, x)
    shares = {p.index + 1: p.held_shares[9] for p in parties[:t]}
    key = cc.KeyGen().secretKey
    cc.RecoverSharedKey(key, shares, n, t, threshold_ckks.SHARE_TYPE)
    keys = [p.secret for p in parties[:9]] + [key]
    try:
        out = threshold_ckks.fuse(cc, _partials(cc, keys, aggregate), 10)
    except RuntimeError:
        return
    assert np.abs(out - x).max() > 1e-3
