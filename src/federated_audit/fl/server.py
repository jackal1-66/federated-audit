"""The federated server: samples clients, exchanges messages, aggregates."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from federated_audit.aggregators.base import Aggregator, ClientUpdate, State
from federated_audit.data.base import Task
from federated_audit.eval import metrics
from federated_audit.fl.client import Client
from federated_audit.fl.messages import Channel, Message, MessageError
from federated_audit.seeding import derive_seed


def initial_state(model_fn: Callable[[], nn.Module], seed: int) -> State:
    """Initial global model, determined by the seed alone."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "init"))
        model = model_fn()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@dataclass
class RoundLog:
    round: int
    clients: list[str]
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)


class Server:
    def __init__(
        self,
        model_fn: Callable[[], nn.Module],
        aggregator: Aggregator,
        clients: Sequence[Client],
        seed: int,
        clients_per_round: int | None = None,
        channel: Channel | None = None,
    ) -> None:
        if clients_per_round is not None and not 1 <= clients_per_round <= len(clients):
            raise ValueError(f"clients_per_round must be in [1, {len(clients)}]")
        self.aggregator = aggregator
        self.clients = list(clients)
        self.clients_per_round = clients_per_round or len(clients)
        self.channel = channel or Channel()
        self.state = initial_state(model_fn, seed)
        self.rng = np.random.default_rng(derive_seed(seed, "sampling"))
        self.history: list[RoundLog] = []

    def sample(self) -> list[Client]:
        if self.clients_per_round == len(self.clients):
            return list(self.clients)
        idx = self.rng.choice(len(self.clients), self.clients_per_round, replace=False)
        return [self.clients[i] for i in sorted(idx)]

    def run_round(self, r: int) -> RoundLog:
        chosen = self.sample()
        updates = []
        for client in chosen:
            down = self.channel.send(
                Message("model", r, "server", tensors=self.state), client.name, "down"
            )
            reply = self.channel.send(client.fit(down), client.name, "up")
            updates.append(self._validate(reply, client.name, r))
        self.state = self.aggregator.aggregate(self.state, updates)
        log = RoundLog(r, [c.name for c in chosen])
        self.history.append(log)
        return log

    def _validate(self, msg: Message, client: str, r: int) -> ClientUpdate:
        if msg.kind != "update" or msg.sender != client or msg.round != r:
            raise MessageError(f"unexpected message from {client}: {msg.kind} round {msg.round}")
        if msg.tensors.keys() != self.state.keys():
            raise MessageError(f"{client} sent a delta with the wrong parameter names")
        for name, t in msg.tensors.items():
            if t.shape != self.state[name].shape or not torch.isfinite(t.float()).all():
                raise MessageError(f"{client}: bad shape or non-finite values in {name!r}")
        n = msg.meta.get("num_samples")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise MessageError(f"{client} reported an invalid sample count {n!r}")
        return ClientUpdate(client, msg.tensors, n)

    def evaluate(self, task: Task) -> dict[str, dict[str, float]]:
        """Per-site and pooled test metrics of the current global model.

        This is a measurement taken by the experiment harness, not protocol traffic, so
        it does not go through the channel.
        """
        out: dict[str, dict[str, float]] = {}
        all_scores, all_labels = [], []
        for client in self.clients:
            site_metrics, (scores, labels) = client.evaluate(self.state)
            out[client.name] = site_metrics
            all_scores.append(scores)
            all_labels.append(labels)
        out["pooled"] = metrics.compute(
            task, np.concatenate(all_scores), np.concatenate(all_labels)
        )
        return out
