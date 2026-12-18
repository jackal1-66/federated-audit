"""Shamir t-of-n secret sharing (Shamir 1979) over the prime field GF(2^521 - 1).

A secret s is the constant term of a random polynomial f of degree t - 1; party x receives
f(x) for x = 1..n. Any t shares determine f and hence s = f(0) by Lagrange interpolation,
while any t - 1 shares are uniformly distributed and reveal nothing about s. The field is
large enough for 32-byte secrets (keys and seeds). Coefficients come from ``secrets``.
"""

import secrets

PRIME = 2**521 - 1  # a Mersenne prime


def share(secret: int, n: int, t: int) -> list[tuple[int, int]]:
    """Shares (x, f(x)) for x = 1..n of ``secret``; any ``t`` of them reconstruct it."""
    if not 1 <= t <= n:
        raise ValueError(f"need 1 <= t <= n, got t = {t}, n = {n}")
    if not 0 <= secret < PRIME:
        raise ValueError("secret outside the field")
    coefficients = [secret] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        for c in reversed(coefficients):  # Horner's rule
            y = (y * x + c) % PRIME
        shares.append((x, y))
    return shares


def reconstruct(shares: list[tuple[int, int]], t: int) -> int:
    """The secret from at least ``t`` shares with distinct x (Lagrange interpolation at 0)."""
    points = dict(shares)
    if len(points) != len(shares):
        raise ValueError("shares must have distinct x")
    if len(points) < t:
        raise ValueError(f"need {t} shares, got {len(points)}")
    xs = list(points)[:t]
    secret = 0
    for i in xs:
        numerator, denominator = 1, 1
        for j in xs:
            if j != i:
                numerator = numerator * -j % PRIME
                denominator = denominator * (i - j) % PRIME
        secret = (secret + points[i] * numerator * pow(denominator, -1, PRIME)) % PRIME
    return secret


def to_int(data: bytes) -> int:
    return int.from_bytes(data, "big")


def to_bytes(value: int, length: int = 32) -> bytes:
    return value.to_bytes(length, "big")
