"""Malicious clients.

- ``label_flip``: trains honestly on flipped labels (1 - y, or K - 1 - y for K classes).
- ``sign_flip``: trains honestly, then sends -scale * delta.
- ``scale``: trains honestly, then sends scale * delta.
- ``backdoor``: trains on data with a fraction of triggered, relabelled samples, then sends
  scale * delta (scale > 1 is "model replacement", Bagdasaryan et al. 2020).
"""

from dataclasses import replace
from typing import Any, Literal

from torch.utils.data import Dataset

from federated_audit.aggregators.base import is_statistic
from federated_audit.attacks.backdoor import Poisoned
from federated_audit.data.base import Sample, Site
from federated_audit.fl.client import Client
from federated_audit.fl.messages import Message

# alie and ipm clients train honestly; their updates are forged at the server
# (attacks/adaptive.py), where the attackers' knowledge of honest updates is simulated.
AttackKind = Literal["label_flip", "sign_flip", "scale", "backdoor", "alie", "ipm"]


class FlippedLabels(Dataset[Sample]):
    def __init__(self, base: Dataset[Sample], num_classes: int) -> None:
        self.base = base
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> Sample:
        x, y = self.base[index]
        return x, (self.num_classes - 1) - y


def poisoned_site(
    site: Site, kind: AttackKind, num_classes: int, target: int, fraction: float, seed: int
) -> Site:
    """The site a malicious client trains on (unchanged for update-manipulation attacks)."""
    if kind == "label_flip":
        return replace(site, train=FlippedLabels(site.train, num_classes))
    if kind == "backdoor":
        return replace(site, train=Poisoned(site.train, target, fraction, seed))
    return site


class MaliciousClient(Client):
    """A client that may manipulate its update after (possibly poisoned) local training."""

    def __init__(self, *args: Any, kind: AttackKind, scale: float = 1.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kind = kind
        self.scale = scale

    def fit(self, msg: Message) -> Message:
        reply = super().fit(msg)
        factor = {"sign_flip": -self.scale, "scale": self.scale, "backdoor": self.scale}.get(
            self.kind
        )
        if factor is not None and factor != 1.0:
            # Only trained weights are scaled. Scaling batch-norm statistics as well can imply
            # negative running variances, which the server rejects as malformed.
            reply.tensors = {
                k: v * factor
                if k.startswith("delta/") and v.is_floating_point() and not is_statistic(k)
                else v
                for k, v in reply.tensors.items()
            }
        return reply
