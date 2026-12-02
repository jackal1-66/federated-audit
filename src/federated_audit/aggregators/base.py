"""The aggregator interface.

Clients send deltas (local model minus the global model they started from) rather than
models, so that server optimisers, robust statistics, clipping and encryption all operate
on the same quantity.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

State = dict[str, torch.Tensor]


@dataclass(frozen=True)
class ClientUpdate:
    client: str
    delta: State
    num_samples: int
    extras: State = field(default_factory=dict)


class Aggregator(ABC):
    @abstractmethod
    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        """Return the next global state."""


def weighted_mean(deltas: Sequence[State], weights: Sequence[float]) -> State:
    """Weighted mean of floating-point entries; weights are normalised here.

    Integer entries (e.g. BatchNorm's ``num_batches_tracked``) cannot be averaged
    meaningfully and are taken from the first delta.
    """
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("aggregation weights must sum to a positive number")
    out: State = {}
    for name, first in deltas[0].items():
        if not first.is_floating_point():
            out[name] = first.clone()
            continue
        acc = torch.zeros_like(first)
        for delta, w in zip(deltas, weights, strict=True):
            acc += (w / total) * delta[name]
        out[name] = acc
    return out


def apply_delta(state: State, delta: State) -> State:
    return {name: state[name] + delta[name] for name in state}
