import math

import numpy as np
import pytest

from federated_audit.crypto import ckks


def test_server_receives_a_public_context_without_secret_key() -> None:
    authority = ckks.KeyAuthority(ckks.CKKSParams())
    server = ckks.load_context(authority.server_context())
    client = ckks.load_context(authority.client_context())
    assert not server.is_private()
    assert not server.has_secret_key()
    assert client.is_private()
    ct = ckks.encrypt(client, np.ones(10), ckks.CKKSParams().slots)
    with pytest.raises(ValueError, match="secret_key"):
        ckks.decrypt(server, ct, 10)


def test_parameters_beyond_128_bit_security_are_rejected() -> None:
    with pytest.raises(ValueError, match="security limit"):
        ckks.CKKSParams(poly_modulus_degree=8192, coeff_mod_bit_sizes=(60, 50, 50, 60))
    ckks.CKKSParams(poly_modulus_degree=16384, coeff_mod_bit_sizes=(60, 40, 40, 60))


@pytest.mark.parametrize("n", [8192, 16384])
def test_encrypted_sum_matches_plaintext_sum_within_noise_bound(n: int) -> None:
    params = ckks.CKKSParams(poly_modulus_degree=n)
    authority = ckks.KeyAuthority(params)
    client = ckks.load_context(authority.client_context())
    server = ckks.load_context(authority.server_context())
    rng = np.random.default_rng(0)
    length, clients = 10_000, 3
    vectors = [rng.normal(0, 0.01, length) for _ in range(clients)]
    encrypted = [ckks.encrypt(client, v, params.slots) for v in vectors]
    assert all(len(e) == math.ceil(length / params.slots) for e in encrypted)
    total = ckks.decrypt(client, ckks.add(server, encrypted), length)
    error = float(np.abs(total - np.sum(vectors, axis=0)).max())
    assert error <= clients * ckks.fresh_noise_bound(params)
