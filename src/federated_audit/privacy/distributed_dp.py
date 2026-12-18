"""Client-level DP without a trusted server: distributed Skellam noise inside secure
aggregation (Agarwal, Kairouz and Liu, NeurIPS 2021).

Each client clips its delta to L2 norm C, scales it by gamma, rounds it to integers and adds
integer Skellam noise Sk(mu / t) = Poisson(mu / 2t) - Poisson(mu / 2t) (variance mu / t).
Secure aggregation reveals only the sum. The Skellam family is closed under summation, so
with at least t survivors (the protocol's threshold, below which the round aborts) the sum
carries noise of variance at least mu, which the accounting below assumes.

Privacy (add/remove one client, as for central DP-FedAvg). The sum of integer vectors has
L2 sensitivity Delta_2, the largest norm of one rounded client vector. Conditional
stochastic rounding (Kairouz et al. 2021, Prop. 4.2 in Agarwal et al.) retries the rounding
until ||x~||^2 <= min((gamma C + sqrt d)^2, gamma^2 C^2 + d/4 + sqrt(2 log(1/beta)) (gamma C
+ sqrt(d)/2)), which bounds Delta_2 deterministically. For integer vectors ||v||_1 <=
||v||_2^2, so Delta_1 <= Delta_2 min(sqrt d, Delta_2). Corollary 3.6 of Agarwal et al. gives,
for integer orders alpha > 1,

    eps(alpha) <= alpha Delta_2^2 / (2 mu)
                  + min(((2 alpha - 1) Delta_2^2 + 6 Delta_1) / (4 mu^2), 3 Delta_1 / (2 mu)),

which composes additively over rounds and converts to (epsilon, delta)-DP. Every client takes
part in every round, so there is no amplification by sampling. The modular wrap-around of
secure aggregation is post-processing.

Trust: the server sees only the noisy sum, so it need not be trusted. The noise is still
added by clients: clients colluding with the server know their own shares and can subtract
them, leaving the noise of the honest survivors only. Calibrating for t survivors and no
colluders is the assumption stated in the run record.
"""

import math
import secrets
import warnings
from dataclasses import dataclass

import numpy as np
from opacus.accountants.analysis import rdp

ORDERS = list(range(2, 257))
BETA = math.exp(-0.5)  # rounding bias used by Agarwal et al.


@dataclass(frozen=True)
class Calibration:
    max_norm: float
    scale: float  # gamma
    dimension: int
    total_variance: float  # mu, the variance of the noise in the sum of t shares
    threshold: int
    rounds: int
    delta: float

    @property
    def sensitivity(self) -> float:
        return l2_sensitivity(self.scale * self.max_norm, self.dimension)

    @property
    def epsilon(self) -> float:
        return epsilon(
            self.sensitivity, self.dimension, self.total_variance, self.rounds, self.delta
        )

    @property
    def client_variance(self) -> float:
        return self.total_variance / self.threshold

    @property
    def noise_multiplier(self) -> float:
        """Noise standard deviation of the sum relative to the sensitivity, as z in DP-FedAvg."""
        return math.sqrt(self.total_variance) / self.sensitivity


def l2_sensitivity(scaled_norm: float, dimension: int) -> float:
    """Largest L2 norm of a conditionally rounded vector of norm ``scaled_norm``."""
    d = dimension
    squared = min(
        (scaled_norm + math.sqrt(d)) ** 2,
        scaled_norm**2
        + d / 4
        + math.sqrt(2 * math.log(1 / BETA)) * (scaled_norm + math.sqrt(d) / 2),
    )
    return math.sqrt(squared)


def rdp_curve(l2: float, dimension: int, variance: float) -> np.ndarray:
    """Corollary 3.6 of Agarwal et al. at the integer ``ORDERS``, for one release."""
    l1 = l2 * min(math.sqrt(dimension), l2)
    a = np.array(ORDERS, dtype=np.float64)
    first = a * l2**2 / (2 * variance)
    second = np.minimum(((2 * a - 1) * l2**2 + 6 * l1) / (4 * variance**2), 3 * l1 / (2 * variance))
    curve: np.ndarray = first + second
    return curve


def epsilon(l2: float, dimension: int, variance: float, rounds: int, delta: float) -> float:
    if variance <= 0:
        return float("inf")
    curve = rounds * rdp_curve(l2, dimension, variance)
    with warnings.catch_warnings():
        # The bound holds for integer orders only, so alpha = 2 is often the best available;
        # orders in (1, 2) would tighten large epsilons slightly but are not covered.
        warnings.filterwarnings("ignore", message="Optimal order is the smallest alpha")
        eps, _ = rdp.get_privacy_spent(orders=ORDERS, rdp=curve, delta=delta)
    return float(eps)


def calibrate(
    target_epsilon: float,
    delta: float,
    max_norm: float,
    dimension: int,
    threshold: int,
    rounds: int,
    scale: float | None = None,
    tolerance: float = 1e-3,
) -> Calibration:
    """Smallest total variance mu reaching ``target_epsilon`` (bisection on log mu).

    The default scale gamma = 2^10 sqrt(d) / C makes rounding inflate the sensitivity by a
    relative 1e-7, while sums stay far inside the 2^63 range for any model trained here.
    """
    if target_epsilon <= 0 or max_norm <= 0 or threshold < 1:
        raise ValueError("need target_epsilon > 0, max_norm > 0 and threshold >= 1")
    gamma = scale if scale is not None else 2.0**10 * math.sqrt(dimension) / max_norm
    l2 = l2_sensitivity(gamma * max_norm, dimension)
    low, high = 0.0, l2**2
    while epsilon(l2, dimension, high, rounds, delta) > target_epsilon:
        low, high = high, 2 * high
        if high > 1e12 * l2**2:
            raise ValueError("target epsilon unreachable")
    while high - low > tolerance * high:
        mid = (low + high) / 2
        if epsilon(l2, dimension, mid, rounds, delta) > target_epsilon:
            low = mid
        else:
            high = mid
    return Calibration(max_norm, gamma, dimension, high, threshold, rounds, delta)


def generator(seed: int | None = None) -> np.random.Generator:
    """The noise and rounding generator: seeded from the OS CSPRNG unless ``seed`` is given
    (reproducible experiments). PCG64 itself is not a cryptographic generator."""
    entropy = secrets.randbits(256) if seed is None else seed
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def conditional_round(x: np.ndarray, bound_squared: float, rng: np.random.Generator) -> np.ndarray:
    """Stochastic rounding of ``x`` to integers (each attempt unbiased), retried until the
    squared L2 norm is at most ``bound_squared`` (Kairouz et al. 2021). An attempt succeeds
    with probability >= 1 - beta; rejecting attempts adds a small bias, the price of the
    bounded sensitivity."""
    floor = np.floor(x)
    for _ in range(1000):
        rounded = floor + (rng.random(x.shape) < x - floor)
        if float(np.dot(rounded, rounded)) <= bound_squared:
            return rounded.astype(np.int64)
    raise RuntimeError("conditional rounding failed 1000 times")


def privatise(delta: np.ndarray, cal: Calibration, rng: np.random.Generator) -> np.ndarray:
    """A client's integer contribution: clip, scale, round and add its Skellam share."""
    norm = float(np.linalg.norm(delta))
    clipped = delta * min(1.0, cal.max_norm / (norm + 1e-12))
    rounded = conditional_round(clipped * cal.scale, cal.sensitivity**2, rng)
    half = cal.client_variance / 2
    noise = rng.poisson(half, rounded.shape) - rng.poisson(half, rounded.shape)
    contribution: np.ndarray = rounded + noise
    return contribution


def decode_mean(total: np.ndarray, cal: Calibration, survivors: int) -> np.ndarray:
    """Mean delta from the uint64 sum of ``survivors`` integer contributions."""
    mean: np.ndarray = total.view(np.int64).astype(np.float64) / (cal.scale * survivors)
    return mean
