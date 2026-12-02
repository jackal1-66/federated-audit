"""Adaptive server optimisers (Reddi et al. 2021): FedAdagrad, FedAdam, FedYogi.

The sample-weighted mean of client deltas is treated as a pseudo-gradient Delta and fed to
a server optimiser:

    m <- beta1 * m + (1 - beta1) * Delta
    v <- v + Delta^2                                     (adagrad)
    v <- beta2 * v + (1 - beta2) * Delta^2               (adam)
    v <- v - (1 - beta2) * Delta^2 * sign(v - Delta^2)   (yogi)
    x <- x + lr * m / (sqrt(v) + tau)

with m initialised to 0 and v to tau^2 and no bias correction, as in the paper. Buffers
(e.g. BatchNorm running statistics) are not parameters and are averaged as in FedAvg.
"""

from collections.abc import Sequence
from typing import Literal

import torch

from federated_audit.aggregators.base import (
    Aggregator,
    ClientUpdate,
    State,
    apply_delta,
    weighted_mean,
)


class FedOpt(Aggregator):
    def __init__(
        self,
        variant: Literal["adagrad", "adam", "yogi"] = "adam",
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.99,
        tau: float = 1e-3,
    ) -> None:
        if variant not in ("adagrad", "adam", "yogi"):
            raise ValueError(f"unknown FedOpt variant {variant!r}")
        if not (0 <= beta1 < 1 and 0 <= beta2 <= 1 and tau > 0 and lr > 0):
            raise ValueError("need 0 <= beta1 < 1, 0 <= beta2 <= 1, tau > 0, lr > 0")
        self.variant = variant
        self.lr, self.beta1, self.beta2, self.tau = lr, beta1, beta2, tau
        self.m: State = {}
        self.v: State = {}

    def setup(self, state: State, parameter_names: Sequence[str], num_clients: int) -> None:
        self.m = {k: torch.zeros_like(state[k]) for k in parameter_names}
        self.v = {k: torch.full_like(state[k], self.tau**2) for k in parameter_names}

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        delta = weighted_mean([u.delta for u in updates], [u.num_samples for u in updates])
        step = dict(delta)
        for k in self.m.keys() & delta.keys():
            d = delta[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * d
            sq = d * d
            if self.variant == "adagrad":
                self.v[k] = self.v[k] + sq
            elif self.variant == "adam":
                self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * sq
            else:
                self.v[k] = self.v[k] - (1 - self.beta2) * sq * torch.sign(self.v[k] - sq)
            step[k] = self.lr * self.m[k] / (self.v[k].sqrt() + self.tau)
        return apply_delta(global_state, step)
