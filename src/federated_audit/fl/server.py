"""The federated server: samples clients, exchanges messages, aggregates."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from federated_audit.aggregators.base import Aggregator, ClientUpdate, State
from federated_audit.fl.client import Client, pack, unpack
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
        adversary: Callable[[list[ClientUpdate]], list[ClientUpdate]] | None = None,
        participation: float | None = None,
    ) -> None:
        if clients_per_round is not None and not 1 <= clients_per_round <= len(clients):
            raise ValueError(f"clients_per_round must be in [1, {len(clients)}]")
        if participation is not None and (
            clients_per_round is not None or not 0 < participation <= 1
        ):
            raise ValueError("participation needs 0 < q <= 1 and excludes clients_per_round")
        self.aggregator = aggregator
        self.clients = list(clients)
        self.clients_per_round = clients_per_round or len(clients)
        # Poisson participation: each client takes part in each round independently with
        # probability q, the sampling that client-level DP accounting assumes.
        self.participation = participation
        self.channel = channel or Channel()
        # Simulates colluding attackers who see the round's honest updates and replace their own
        # (attacks/adaptive.py); None for every other experiment.
        self.adversary = adversary
        self.state = initial_state(model_fn, seed)
        names = [name for name, _ in model_fn().named_parameters()]
        self.aggregator.setup(self.state, names, len(self.clients))
        self.rng = np.random.default_rng(derive_seed(seed, "sampling"))
        self.history: list[RoundLog] = []

    def sample(self) -> list[Client]:
        if self.participation is not None:
            chosen = self.rng.random(len(self.clients)) < self.participation
            return [c for c, keep in zip(self.clients, chosen, strict=True) if keep]
        if self.clients_per_round == len(self.clients):
            return list(self.clients)
        idx = self.rng.choice(len(self.clients), self.clients_per_round, replace=False)
        return [self.clients[i] for i in sorted(idx)]

    def run_round(self, r: int) -> RoundLog:
        chosen = self.sample()
        extras, meta = self.aggregator.broadcast()
        tensors = pack(self.state, "model/") | pack(extras, "control/")
        updates = []
        for client in chosen:
            down = self.channel.send(
                Message("model", r, "server", tensors=tensors, meta=meta), client.name, "down"
            )
            reply = self.channel.send(client.fit(down), client.name, "up")
            updates.append(self._validate(reply, client.name, r))
        if len({frozenset(u.delta) for u in updates}) > 1:
            raise MessageError("clients in one round sent different sets of parameters")
        if self.adversary is not None:
            updates = self.adversary(updates)
        # Under Poisson participation a round can be empty. DP aggregators still release a
        # noisy result (skipping it would reveal that nobody took part); others keep the model.
        if updates or getattr(self.aggregator, "accepts_empty", False):
            self.state = self.aggregator.aggregate(self.state, updates)
        log = RoundLog(r, [c.name for c in chosen])
        self.history.append(log)
        return log

    def _validate(self, msg: Message, client: str, r: int) -> ClientUpdate:
        return validate_update(msg, client, r, self.state)


def validate_update(msg: Message, client: str, r: int, state: State) -> ClientUpdate:
    """Check a client's reply before it is aggregated; raise ``MessageError`` otherwise."""
    if msg.kind != "update" or msg.sender != client or msg.round != r:
        raise MessageError(f"unexpected message from {client}: {msg.kind} round {msg.round}")
    delta = unpack(msg.tensors, "delta/")
    extras = unpack(msg.tensors, "extra/")
    if len(delta) + len(extras) != len(msg.tensors):
        raise MessageError(f"{client} sent tensors outside the delta/ and extra/ namespaces")
    if not delta or not delta.keys() <= state.keys():
        raise MessageError(f"{client} sent a delta with unknown or no parameter names")
    for name, t in [*delta.items(), *extras.items()]:
        if not torch.isfinite(t.float()).all():
            raise MessageError(f"{client}: non-finite values in {name!r}")
    for name, t in delta.items():
        if t.shape != state[name].shape:
            raise MessageError(f"{client}: wrong shape for {name!r}")
        # the client's model is state + delta; a negative running variance makes batch norm
        # divide by the square root of a negative number (NaN outputs)
        if name.endswith("running_var") and bool(((state[name] + t) < 0).any()):
            raise MessageError(f"{client}: update implies negative running variances in {name!r}")
    n = msg.meta.get("num_samples")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise MessageError(f"{client} reported an invalid sample count {n!r}")
    return ClientUpdate(client, delta, n, extras)
