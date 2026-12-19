"""The aggregator interface.

Clients send deltas (local model minus the global model they started from) rather than
models, so that server optimisers, robust statistics, clipping and encryption all operate
on the same quantity.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from federated_audit.fl.messages import MetaValue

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

    def setup(self, state: State, parameter_names: Sequence[str], num_clients: int) -> None:
        """Called once by the server before the first round."""
        del state, parameter_names, num_clients

    def broadcast(self) -> tuple[State, dict[str, MetaValue]]:
        """Extra tensors and metadata sent to clients with the model (e.g. SCAFFOLD's c)."""
        return {}, {}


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


# Batch-norm statistics are part of the state but are not trained weights.
STATISTICS = ("running_mean", "running_var", "num_batches_tracked")


def is_statistic(key: str) -> bool:
    return key.endswith(STATISTICS)


def flatten(delta: State) -> torch.Tensor:
    """Concatenate the floating-point entries of a delta into one vector (sorted by name)."""
    return torch.cat(
        [delta[k].reshape(-1).float() for k in sorted(delta) if delta[k].is_floating_point()]
    )


def unflatten(vector: torch.Tensor, like: State) -> State:
    """Inverse of ``flatten``; integer entries are copied from ``like``."""
    out: State = {}
    offset = 0
    for k in sorted(like):
        t = like[k]
        if not t.is_floating_point():
            out[k] = t.clone()
            continue
        out[k] = vector[offset : offset + t.numel()].reshape(t.shape).to(t.dtype)
        offset += t.numel()
    return out


def apply_delta(state: State, delta: State) -> State:
    """Add ``delta`` to the entries it contains; other entries are unchanged."""
    return {name: state[name] + delta[name] if name in delta else state[name] for name in state}
