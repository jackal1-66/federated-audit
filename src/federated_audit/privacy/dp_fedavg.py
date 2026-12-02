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
"""

from collections.abc import Sequence

import torch

from federated_audit.aggregators.base import Aggregator, ClientUpdate, State, apply_delta, flatten


class DPFedAvg(Aggregator):
    def __init__(self, max_norm: float, noise_multiplier: float, seed: int = 0) -> None:
        if max_norm <= 0 or noise_multiplier < 0:
            raise ValueError("need max_norm > 0 and noise_multiplier >= 0")
        self.max_norm = max_norm
        self.noise_multiplier = noise_multiplier
        self.gen = torch.Generator().manual_seed(seed)

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        total: State = {}
        for u in updates:
            norm = float(flatten(u.delta).norm())
            scale = min(1.0, self.max_norm / (norm + 1e-12))
            for k, v in u.delta.items():
                if not v.is_floating_point():
                    raise ValueError("client-level DP supports floating-point entries only")
                total[k] = total.get(k, torch.zeros_like(v)) + scale * v
        std = self.noise_multiplier * self.max_norm
        mean = {
            k: (s + torch.normal(0.0, std, size=s.shape, generator=self.gen)) / len(updates)
            for k, s in total.items()
        }
        return apply_delta(global_state, mean)
