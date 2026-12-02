"""Run federated-audit's aggregators and clients inside Flower (Message API, flwr >= 1.20).

``AuditStrategy`` subclasses Flower's FedAvg but delegates aggregation to any of our
aggregators: Flower clients return trained models, so the strategy turns each reply into a
delta against the global model it sent and passes those to ``Aggregator.aggregate``.

The client app trains with our ``fl.training.train`` and the site's own settings. Flower
client apps keep no Python state between rounds, so the client's data-order generator is
saved in Flower's per-node ``context.state`` and restored every round; data order (and the
result) then matches our in-process simulation.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedMedian
from flwr.simulation import run_simulation

from federated_audit import experiment, registry
from federated_audit.aggregators.base import Aggregator, ClientUpdate, State
from federated_audit.config import ExperimentConfig
from federated_audit.fl.client import pack
from federated_audit.fl.messages import Message as Message_
from federated_audit.fl.messages import encode
from federated_audit.fl.server import initial_state
from federated_audit.fl.training import train
from federated_audit.seeding import generator


def _state(arrays: ArrayRecord) -> State:
    return {k: v.clone() for k, v in arrays.to_torch_state_dict().items()}


def _arrays(msg: Message) -> ArrayRecord:
    return msg.content.array_records["arrays"]


def _count(msg: Message, key: str) -> int:
    value = msg.content.metric_records["metrics"][key]
    if not isinstance(value, int):
        raise ValueError(f"metric {key!r} is not an integer")
    return value


class AuditStrategy(FedAvg):
    """Flower strategy whose aggregation is one of our aggregators."""

    def __init__(self, aggregator: Aggregator, num_clients: int) -> None:
        super().__init__(
            min_train_nodes=num_clients, min_available_nodes=num_clients, fraction_evaluate=0.0
        )
        self.aggregator = aggregator
        self.current: State = {}

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        self.current = _state(arrays)
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            return None, None
        # A fixed order (by site) makes the floating-point sum independent of arrival order.
        ordered = sorted(valid, key=lambda m: _count(m, "partition"))
        updates = []
        for msg in ordered:
            trained = _state(_arrays(msg))
            delta = {k: trained[k] - self.current[k] for k in self.current}
            n = _count(msg, "num-examples")
            name = f"partition{_count(msg, 'partition')}"
            updates.append(ClientUpdate(name, delta, n))
        new = self.aggregator.aggregate(self.current, updates)
        return ArrayRecord(new), None


def client_app(cfg: ExperimentConfig, seed: int) -> ClientApp:
    app = ClientApp()

    @app.train()
    def fit(msg: Message, context: Context) -> Message:
        data = registry.dataset(cfg.dataset, "site")
        partition = int(context.node_config["partition-id"])
        site = data.sites[partition]
        model_fn = registry.model_fn(cfg.model, data)
        model = model_fn()
        model.load_state_dict(_arrays(msg).to_torch_state_dict())
        gen = generator(seed, "client", site.name)
        if "rng" in context.state:
            gen.set_state(
                torch.from_numpy(np.asarray(context.state["rng"]["state"], dtype=np.uint8))
            )
        train(
            model,
            site.train,
            experiment.local_config(cfg),
            data.task,
            gen,
            torch.device("cpu"),
            registry.loss(data),
        )
        context.state["rng"] = ConfigRecord({"state": gen.get_state().numpy().tolist()})
        metrics = MetricRecord({"num-examples": len(site.train), "partition": partition})  # type: ignore[arg-type]
        content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
        return Message(content=content, reply_to=msg)

    return app


def server_app(
    cfg: ExperimentConfig, seed: int, strategy: FedAvg, clients: int, out: Path
) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        model_fn = registry.model_fn(cfg.model, registry.descriptor(cfg.dataset))
        start = initial_state(model_fn, seed)
        if isinstance(strategy, AuditStrategy):
            names = [n for n, _ in model_fn().named_parameters()]
            strategy.aggregator.setup(start, names, clients)
        result = strategy.start(grid=grid, initial_arrays=ArrayRecord(start), num_rounds=cfg.rounds)
        final = _state(result.arrays)
        out.write_bytes(
            encode(Message_("model", cfg.rounds, "flower", tensors=pack(final, "model/")))
        )

    return app


def run(cfg: ExperimentConfig, which: str, out: Path) -> None:
    """Train ``cfg`` in Flower with our aggregator ("audit") or Flower's own ("flower")."""
    seed = cfg.seeds[0]
    clients = len(registry.dataset(cfg.dataset, "site").sites)
    strategy: FedAvg
    if which == "audit":
        strategy = AuditStrategy(registry.aggregator(cfg.aggregator), clients)
    elif cfg.aggregator.name == "median":
        strategy = FedMedian(
            min_train_nodes=clients, min_available_nodes=clients, fraction_evaluate=0.0
        )
    else:
        strategy = FedAvg(
            min_train_nodes=clients, min_available_nodes=clients, fraction_evaluate=0.0
        )
    run_simulation(
        server_app(cfg, seed, strategy, clients, out),
        client_app(cfg, seed),
        num_supernodes=clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
