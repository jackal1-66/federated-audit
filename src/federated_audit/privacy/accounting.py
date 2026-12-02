"""Privacy accounting with the RDP accountant (Mironov 2017) of the subsampled Gaussian.

The RDP of the Poisson-subsampled Gaussian mechanism is computed by Opacus; RDP composes
additively over steps and is converted to (epsilon, delta)-DP by minimising over orders.
"""

from opacus.accountants import RDPAccountant
from opacus.accountants.analysis import rdp

ORDERS = [*RDPAccountant.DEFAULT_ALPHAS, 80, 128, 256, 512]


def epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    """Epsilon after ``steps`` steps of the subsampled Gaussian mechanism."""
    if noise_multiplier <= 0:
        return float("inf")
    if not 0 < sample_rate <= 1 or steps < 1 or not 0 < delta < 1:
        raise ValueError("need 0 < sample_rate <= 1, steps >= 1, 0 < delta < 1")
    curve = rdp.compute_rdp(
        q=sample_rate, noise_multiplier=noise_multiplier, steps=steps, orders=ORDERS
    )
    eps, _ = rdp.get_privacy_spent(orders=ORDERS, rdp=curve, delta=delta)
    return float(eps)


def noise_multiplier_for(
    target_epsilon: float, delta: float, sample_rate: float, steps: int, tolerance: float = 1e-3
) -> float:
    """Smallest noise multiplier whose epsilon is at most ``target_epsilon`` (bisection)."""
    if target_epsilon <= 0:
        raise ValueError("target epsilon must be positive")
    low, high = 0.0, 1.0
    while epsilon(high, sample_rate, steps, delta) > target_epsilon:
        low, high = high, 2 * high
        if high > 1e4:
            raise ValueError("target epsilon unreachable")
    while high - low > tolerance * high:
        mid = (low + high) / 2
        if epsilon(mid, sample_rate, steps, delta) > target_epsilon:
            low = mid
        else:
            high = mid
    return high
