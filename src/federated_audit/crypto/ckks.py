"""CKKS encryption of model updates with TenSEAL (Cheon et al. 2017; Benaissa et al. 2021).

Roles: a key authority creates the context and keys; clients receive the context with the
secret key; the server receives a public context (public key and parameters only), so it can
add ciphertexts but not decrypt them.

Aggregation needs only ciphertext + ciphertext additions: clients multiply their delta by
their weight n_k / n before encrypting. No relinearisation or Galois keys are generated,
since nothing multiplies two ciphertexts or rotates slots.
"""

import math
from dataclasses import dataclass

import numpy as np
import tenseal as ts

# Largest total coefficient-modulus size giving 128-bit security for a ternary secret key
# (HomomorphicEncryption.org security standard, as enforced by Microsoft SEAL).
MAX_MODULUS_BITS_128 = {4096: 109, 8192: 218, 16384: 438, 32768: 881}
ERROR_STD = 3.2  # standard deviation of the RLWE error distribution in SEAL


@dataclass(frozen=True)
class CKKSParams:
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple[int, ...] = (60, 40, 60)
    scale_bits: int = 40

    def __post_init__(self) -> None:
        limit = MAX_MODULUS_BITS_128.get(self.poly_modulus_degree)
        if limit is None:
            raise ValueError(f"unsupported poly_modulus_degree {self.poly_modulus_degree}")
        if sum(self.coeff_mod_bit_sizes) > limit:
            raise ValueError(
                f"{sum(self.coeff_mod_bit_sizes)}-bit modulus exceeds the 128-bit security limit "
                f"of {limit} bits for N = {self.poly_modulus_degree}"
            )
        if len(self.coeff_mod_bit_sizes) < 2:
            raise ValueError("need at least two primes (a data prime and a special prime)")

    @property
    def slots(self) -> int:
        return self.poly_modulus_degree // 2


class KeyAuthority:
    """Creates the CKKS context and hands out private and public versions of it."""

    def __init__(self, params: CKKSParams) -> None:
        self.params = params
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=params.poly_modulus_degree,
            coeff_mod_bit_sizes=list(params.coeff_mod_bit_sizes),
        )
        self._context.global_scale = 2.0**params.scale_bits

    def client_context(self) -> bytes:
        return bytes(self._context.serialize(save_secret_key=True))

    def server_context(self) -> bytes:
        return bytes(
            self._context.serialize(
                save_public_key=True,
                save_secret_key=False,
                save_galois_keys=False,
                save_relin_keys=False,
            )
        )


def load_context(data: bytes) -> ts.Context:
    return ts.context_from(data)


def encrypt(context: ts.Context, values: np.ndarray, slots: int) -> list[bytes]:
    """Encrypt a flat vector as ceil(len / slots) serialised ciphertexts of ``slots`` values."""
    return [
        bytes(ts.ckks_vector(context, values[i : i + slots].tolist()).serialize())
        for i in range(0, len(values), slots)
    ]


def add(context: ts.Context, ciphertexts: list[list[bytes]]) -> list[bytes]:
    """Slot-wise sum of several clients' ciphertext lists (no secret key needed)."""
    total = [ts.ckks_vector_from(context, c) for c in ciphertexts[0]]
    for client in ciphertexts[1:]:
        if len(client) != len(total):
            raise ValueError("clients sent different numbers of ciphertexts")
        for i, c in enumerate(client):
            total[i] += ts.ckks_vector_from(context, c)
    return [bytes(v.serialize()) for v in total]


def decrypt(context: ts.Context, ciphertexts: list[bytes], length: int) -> np.ndarray:
    values = np.concatenate(
        [np.array(ts.ckks_vector_from(context, c).decrypt()) for c in ciphertexts]
    )
    return values[:length]


def fresh_noise_bound(params: CKKSParams) -> float:
    """Bound on the decoding error of one fresh encryption (Cheon et al. 2017, Lemma 1).

    B_clean = 8 sqrt(2) sigma N + 6 sigma sqrt(N) + 16 sigma sqrt(h N), divided by the scale,
    with h = 2N/3, the expected Hamming weight of a uniform ternary secret key.
    """
    n = params.poly_modulus_degree
    h = 2 * n / 3
    s = ERROR_STD
    b_clean = 8 * math.sqrt(2) * s * n + 6 * s * math.sqrt(n) + 16 * s * math.sqrt(h * n)
    return b_clean / 2.0**params.scale_bits
