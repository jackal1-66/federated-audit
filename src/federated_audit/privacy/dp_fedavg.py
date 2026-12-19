"""Client-level differential privacy for FedAvg (McMahan et al. 2018).

Neighbouring datasets differ in one client's entire data. Each round the server clips every
client delta to L2 norm C, sums them, adds N(0, z^2 C^2 I) and divides by the number of
participating clients m. One client changes the sum by at most C, so each round is a
Gaussian mechanism with noise multiplier z; the accountant composes it over rounds with
client sampling rate q = m / N (q = 1 when every client takes part: no amplification).

Trust: the server sees the clipped but un-noised deltas, so it must be trusted to add the
noise. Without that trust, secure aggregation and distributed noise are needed.

Deltas are averaged with equal weights: weighting by self-reported sample counts would let
one client move the average by more than C / m and break the sensitivity bound.

Client sampling: the accountant assumes Poisson participation (each client independently with
probability q). The noisy sum is then divided by the expected number of participants q N, a
public constant (McMahan et al. 2018), not by the actual number, which depends on whether a
given client took part. Rounds in which nobody participates still release noise.
"""

from collections.abc import Sequence

import torch

from federated_audit.aggregators.base import Aggregator, ClientUpdate, State, apply_delta, flatten


class DPFedAvg(Aggregator):
    accepts_empty = True

    def __init__(
        self,
        max_norm: float,
        noise_multiplier: float,
        seed: int = 0,
        expected_clients: float | None = None,
    ) -> None:
        if max_norm <= 0 or noise_multiplier < 0:
            raise ValueError("need max_norm > 0 and noise_multiplier >= 0")
        if expected_clients is not None and expected_clients <= 0:
            raise ValueError("expected_clients must be positive")
        self.max_norm = max_norm
        self.noise_multiplier = noise_multiplier
        self.expected_clients = expected_clients
        self.gen = torch.Generator().manual_seed(seed)

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        if not updates and self.expected_clients is None:
            raise ValueError("an empty round needs expected_clients (Poisson participation)")
        total: State = {
            k: torch.zeros_like(v) for k, v in global_state.items() if v.is_floating_point()
        }
        for u in updates:
            norm = float(flatten(u.delta).norm())
            scale = min(1.0, self.max_norm / (norm + 1e-12))
            for k, v in u.delta.items():
                if not v.is_floating_point():
                    raise ValueError("client-level DP supports floating-point entries only")
                total[k] = total[k] + scale * v
        std = self.noise_multiplier * self.max_norm
        denominator = self.expected_clients or len(updates)
        mean = {
            k: (s + torch.normal(0.0, std, size=s.shape, generator=self.gen)) / denominator
            for k, s in total.items()
        }
        return apply_delta(global_state, mean)
