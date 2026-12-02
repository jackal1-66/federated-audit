"""A federated client: trains on its local data and returns a delta.

Incoming message tensors are namespaced: ``model/<name>`` is the global state and
``control/<name>`` (SCAFFOLD) the server control variate. The reply carries
``delta/<name>`` for every shared entry and, under SCAFFOLD, ``extra/control/<name>``
for the change in the client's control variate.
"""

from collections.abc import Callable

import torch
from torch import nn

from federated_audit.data.base import Site, Task
from federated_audit.fl.messages import Message
from federated_audit.fl.training import LocalConfig, State, full_gradient, train
from federated_audit.privacy.dpsgd import DPConfig
from federated_audit.seeding import generator


def unpack(tensors: dict[str, torch.Tensor], prefix: str) -> State:
    return {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}


def pack(state: State, prefix: str) -> dict[str, torch.Tensor]:
    return {f"{prefix}{k}": v for k, v in state.items()}


class Client:
    def __init__(
        self,
        site: Site,
        model_fn: Callable[[], nn.Module],
        task: Task,
        cfg: LocalConfig,
        seed: int,
        device: torch.device,
        criterion: nn.Module | None = None,
        local_keys: frozenset[str] = frozenset(),
        dp: DPConfig | None = None,
    ) -> None:
        self.name = site.name
        self.site = site
        self.model_fn = model_fn
        self.task = task
        self.cfg = cfg
        self.device = device
        self.criterion = criterion
        self.local_keys = local_keys
        self.dp = dp
        # One generator for the client's lifetime: data order continues across rounds.
        self.gen = generator(seed, "client", site.name)
        self.local_state: State = {}  # entries never shared (FedBN)
        self.control: State | None = None  # SCAFFOLD client control variate c_i

    @property
    def num_samples(self) -> int:
        return len(self.site.train)  # type: ignore[arg-type]

    def personalise(self, global_state: State) -> State:
        """The model this client actually uses: global entries overlaid with local ones."""
        return {
            **global_state,
            **{k: v.to(global_state[k].device) for k, v in self.local_state.items()},
        }

    def fit(self, msg: Message) -> Message:
        start = {k: v.to(self.device) for k, v in unpack(msg.tensors, "model/").items()}
        server_control = {k: v.to(self.device) for k, v in unpack(msg.tensors, "control/").items()}
        state = self.personalise(start)
        model = self.model_fn().to(self.device)
        model.load_state_dict(state, strict=True)

        control, correction = None, None
        if server_control:
            control = self.control or {k: torch.zeros_like(v) for k, v in server_control.items()}
            correction = {k: server_control[k] - control[k] for k in server_control}
        anchor = {k: v.clone() for k, v in state.items()} if self.cfg.proximal_mu > 0 else None
        steps = train(
            model,
            self.site.train,
            self.cfg,
            self.task,
            self.gen,
            self.device,
            self.criterion,
            anchor=anchor,
            correction=correction,
            dp=self.dp,
        )

        end = model.state_dict()
        shared = [k for k in start if k not in self.local_keys]
        tensors = pack({k: (end[k] - start[k]).cpu() for k in shared}, "delta/")
        self.local_state = {k: end[k].detach().cpu().clone() for k in self.local_keys}
        if control is not None:
            new_control = self._new_control(msg, model, state, end, server_control, control, steps)
            delta_c = {k: (new_control[k] - control[k]).cpu() for k in new_control}
            self.control = new_control
            tensors |= pack(delta_c, "extra/control/")
        return Message(
            kind="update",
            round=msg.round,
            sender=self.name,
            tensors=tensors,
            meta={"num_samples": self.num_samples, "steps": steps},
        )

    def _new_control(
        self,
        msg: Message,
        model: nn.Module,
        start: State,
        end: State,
        server_control: State,
        control: State,
        steps: int,
    ) -> State:
        """SCAFFOLD control-variate update (Karimireddy et al. 2020, Algorithm 1, line 12).

        Option I: c_i+ = gradient of the local loss at the global model x.
        Option II: c_i+ = c_i - c + (x - y) / (K * lr), reusing the local trajectory.
        """
        if msg.meta.get("scaffold_option") == 1:
            model.load_state_dict(start, strict=True)
            return full_gradient(model, self.site.train, self.task, self.device, self.criterion)
        scale = 1.0 / (steps * self.cfg.lr)
        return {
            k: control[k] - server_control[k] + (start[k] - end[k]) * scale for k in server_control
        }
