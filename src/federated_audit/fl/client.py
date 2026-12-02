"""A federated client: trains on its local data and returns a delta."""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from federated_audit.aggregators.base import State
from federated_audit.data.base import Site, Task
from federated_audit.eval import metrics
from federated_audit.fl.messages import Message
from federated_audit.fl.training import LocalConfig, train
from federated_audit.seeding import generator


class Client:
    def __init__(
        self,
        site: Site,
        model_fn: Callable[[], nn.Module],
        task: Task,
        cfg: LocalConfig,
        seed: int,
        device: torch.device,
    ) -> None:
        self.name = site.name
        self.site = site
        self.model_fn = model_fn
        self.task = task
        self.cfg = cfg
        self.device = device
        # One generator for the client's lifetime: data order continues across rounds.
        self.gen = generator(seed, "client", site.name)

    @property
    def num_samples(self) -> int:
        return len(self.site.train)  # type: ignore[arg-type]

    def _model(self, state: State) -> nn.Module:
        model = self.model_fn().to(self.device)
        model.load_state_dict(state, strict=True)
        return model

    def fit(self, msg: Message) -> Message:
        start = {k: v.to(self.device) for k, v in msg.tensors.items()}
        model = self._model(start)
        steps = train(model, self.site.train, self.cfg, self.task, self.gen, self.device)
        end = model.state_dict()
        delta = {k: (end[k] - start[k]).cpu() for k in start}
        return Message(
            kind="update",
            round=msg.round,
            sender=self.name,
            tensors=delta,
            meta={"num_samples": self.num_samples, "steps": steps},
        )

    def evaluate(self, state: State) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray]]:
        """Metrics on the local test set, plus raw (scores, labels) for pooled metrics."""
        model = self._model({k: v.to(self.device) for k, v in state.items()})
        scores, labels = metrics.predict(model, self.site.test, self.task, self.device)
        return metrics.compute(self.task, scores, labels), (scores, labels)
