"""A federated client: trains on its local data and returns a delta.

Incoming message tensors are namespaced: ``model/<name>`` is the global state and
``control/<name>`` (SCAFFOLD) the server control variate. The reply carries
``delta/<name>`` for every shared entry and, under SCAFFOLD, ``extra/control/<name>``
for the change in the client's control variate.

Ditto (Li et al. 2021): with ``ditto_lambda`` set, the client also keeps a personal model that
never leaves it. After the usual local training of the global model, the personal model is
trained from where it was left, with the penalty (lambda/2) ||v - w||^2 towards the global model
w just received, for the same number of steps. Its data order comes from a separate generator,
so the shared updates are exactly those of FedAvg. The personal model is what the client uses
(``personalise``); it is trained without DP-SGD, since nothing derived from it is shared.
"""

from collections.abc import Callable
from dataclasses import replace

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
        ditto_lambda: float | None = None,
    ) -> None:
        if ditto_lambda is not None and ditto_lambda < 0:
            raise ValueError("ditto_lambda must be non-negative")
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
        self.ditto_lambda = ditto_lambda
        self.personal: State | None = None  # Ditto personal model, never shared
        self.personal_gen = generator(seed, "ditto", site.name)

    @property
    def num_samples(self) -> int:
        return len(self.site.train)  # type: ignore[arg-type]

    def personalise(self, global_state: State) -> State:
        """The model this client actually uses: its Ditto model if it has one, otherwise the
        global entries overlaid with local ones (FedBN)."""
        if self.personal is not None:
            return {k: v.to(global_state[k].device) for k, v in self.personal.items()}
        return self._overlay(global_state)

    def _overlay(self, global_state: State) -> State:
        return {
            **global_state,
            **{k: v.to(global_state[k].device) for k, v in self.local_state.items()},
        }

    def fit(self, msg: Message) -> Message:
        start = {k: v.to(self.device) for k, v in unpack(msg.tensors, "model/").items()}
        server_control = {k: v.to(self.device) for k, v in unpack(msg.tensors, "control/").items()}
        state = self._overlay(start)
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
        if self.ditto_lambda is not None:
            self._fit_personal(start)
        return Message(
            kind="update",
            round=msg.round,
            sender=self.name,
            tensors=tensors,
            meta={"num_samples": self.num_samples, "steps": steps},
        )

    def _fit_personal(self, global_state: State) -> None:
        assert self.ditto_lambda is not None
        model = self.model_fn().to(self.device)
        start = self.personal if self.personal is not None else global_state
        model.load_state_dict({k: v.to(self.device) for k, v in start.items()}, strict=True)
        anchor = {k: v.detach().clone() for k, v in global_state.items()}
        cfg = replace(self.cfg, proximal_mu=self.ditto_lambda)  # lambda = 0: plain local training
        train(
            model,
            self.site.train,
            cfg,
            self.task,
            self.personal_gen,
            self.device,
            self.criterion,
            anchor=anchor,
        )
        self.personal = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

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
