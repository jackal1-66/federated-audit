"""SCAFFOLD (Karimireddy et al. 2020): server side.

Clients correct every local gradient by (c - c_i) and return Delta y_i and Delta c_i (see
``Client``). The server updates

    x <- x + global_lr * sum_i w_i Delta y_i
    c <- c + (|S| / N) * sum_i w_i Delta c_i

with w_i = n_i / sum_{j in S} n_j. Sample weights make SCAFFOLD with zero control variates
identical to FedAvg; with equal client sizes they reduce to the paper's plain averages.
"""

from collections.abc import Sequence

import torch

from federated_audit.aggregators.base import (
    Aggregator,
    ClientUpdate,
    State,
    apply_delta,
    weighted_mean,
)
from federated_audit.fl.messages import MetaValue


class Scaffold(Aggregator):
    def __init__(self, global_lr: float = 1.0, option: int = 2) -> None:
        if option not in (1, 2):
            raise ValueError("SCAFFOLD option must be 1 or 2")
        self.global_lr = global_lr
        self.option = option
        self.control: State = {}
        self.num_clients = 0

    def setup(self, state: State, parameter_names: Sequence[str], num_clients: int) -> None:
        self.control = {k: torch.zeros_like(state[k]) for k in parameter_names}
        self.num_clients = num_clients

    def broadcast(self) -> tuple[State, dict[str, MetaValue]]:
        return self.control, {"scaffold_option": self.option}

    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        weights = [u.num_samples for u in updates]
        for u in updates:
            if u.extras.keys() != {f"control/{k}" for k in self.control}:
                raise ValueError(f"{u.client} did not return a control-variate update")
        mean_dy = weighted_mean([u.delta for u in updates], weights)
        mean_dc = weighted_mean(
            [{k: u.extras[f"control/{k}"] for k in self.control} for u in updates], weights
        )
        fraction = len(updates) / self.num_clients
        self.control = {k: self.control[k] + fraction * mean_dc[k] for k in self.control}
        step = {k: self.global_lr * v if v.is_floating_point() else v for k, v in mean_dy.items()}
        return apply_delta(global_state, step)
