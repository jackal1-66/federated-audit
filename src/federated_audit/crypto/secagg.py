"""Secure aggregation by pairwise additive masking (the core of Bonawitz et al. 2017).

Values are encoded in fixed point, q = round(x * 2^FRACTION_BITS) mod 2^32. Every pair of
clients i < j shares a seed s_ij; client i sends

    y_i = q_i + sum_{j > i} PRG(s_ij) - sum_{j < i} PRG(s_ji)   (mod 2^32).

Each mask is added once and subtracted once, so sum_i y_i = sum_i q_i exactly, while each y_i
alone is uniformly distributed whatever q_i is (one-time pad over Z / 2^32).

Simplifications, stated in docs/threat_model.md: the shared seeds stand in for a
Diffie-Hellman key agreement; NumPy's PCG64 stands in for a cryptographic PRG; there is no
dropout recovery (a missing client leaves its masks uncancelled and the round fails).
"""

import numpy as np

from federated_audit.seeding import derive_seed

MODULUS = 2**32
FRACTION_BITS = 24
LIMIT = 2**31 / 2**FRACTION_BITS  # largest |sum| that decodes correctly


def encode(x: np.ndarray) -> np.ndarray:
    q = np.round(np.asarray(x, dtype=np.float64) * 2**FRACTION_BITS).astype(np.int64)
    encoded: np.ndarray = (q % MODULUS).astype(np.uint64)
    return encoded


def decode(q: np.ndarray) -> np.ndarray:
    signed = np.where(q >= MODULUS // 2, q.astype(np.int64) - MODULUS, q.astype(np.int64))
    decoded: np.ndarray = signed.astype(np.float64) / 2**FRACTION_BITS
    return decoded


def _mask(seed: int, length: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, MODULUS, length, dtype=np.uint64)


def pair_seed(session: int, round_: int, i: int, j: int) -> int:
    """The seed clients i < j would agree on (stand-in for a key agreement)."""
    return derive_seed(session, "secagg", round_, min(i, j), max(i, j))


def mask(x: np.ndarray, index: int, clients: int, session: int, round_: int) -> np.ndarray:
    """Client ``index``'s masked encoding of ``x``."""
    if np.abs(x).max(initial=0) * clients >= LIMIT:
        raise ValueError(
            f"values too large for {FRACTION_BITS}-bit fixed point with {clients} clients"
        )
    y = encode(x)
    for other in range(clients):
        if other == index:
            continue
        m = _mask(pair_seed(session, round_, index, other), len(x))
        y = (y + m) % MODULUS if index < other else (y + MODULUS - m) % MODULUS
    return y


def unmask_sum(masked: list[np.ndarray]) -> np.ndarray:
    """Server side: sum of all masked vectors, decoded. Needs every client's vector."""
    total = np.zeros_like(masked[0])
    for y in masked:
        total = (total + y) % MODULUS
    return decode(total)
