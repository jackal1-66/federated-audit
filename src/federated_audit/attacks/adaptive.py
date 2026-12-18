"""Attacks crafted against robust aggregation by colluding, omniscient attackers.

Threat model (as in both papers): the attackers collude and know the honest updates of the
round. The harness gives them that knowledge by replacing their updates after collection and
before aggregation (``fl.server.Server(adversary=...)``); in a deployment it would come from
eavesdropping or from estimating honest updates on the attackers' own data, which is weaker.

- ``alie`` ("A Little Is Enough", Baruch et al., NeurIPS 2019): every attacker sends
  mu - z sigma, with mu and sigma the coordinate-wise mean and standard deviation of the honest
  updates. The paper's z_max = Phi^-1((n - s) / n), s = floor(n / 2 + 1) - m, is the largest
  shift for which enough honest updates lie further from the mean than the attackers that
  median- and Krum-style rules still prefer the attackers' values. It shrinks with few
  clients (z = 0 for n = 6, m = 1), so a fixed z can also be given.
- ``ipm`` (Inner Product Manipulation, Xie et al., UAI 2019): every attacker sends
  -epsilon mu. With small epsilon the forged updates sit close to the honest ones and survive
  robust rules while pulling the aggregate's inner product with the true gradient below zero.
"""

from collections.abc import Sequence
from statistics import NormalDist

import torch

from federated_audit.aggregators.base import ClientUpdate, flatten, unflatten

ADAPTIVE = ("alie", "ipm")


def alie_z(n: int, m: int) -> float:
    """z_max of Baruch et al. for n clients of which m are attackers."""
    s = n // 2 + 1 - m
    return NormalDist().inv_cdf((n - s) / n)


def forge(
    updates: Sequence[ClientUpdate],
    attackers: set[str],
    kind: str,
    z: float | None = None,
    epsilon: float = 0.1,
) -> list[ClientUpdate]:
    """``updates`` with the attackers' deltas replaced by the forged one."""
    honest = [flatten(u.delta) for u in updates if u.client not in attackers]
    bad = [u for u in updates if u.client in attackers]
    if not bad:
        return list(updates)
    if len(honest) < 2:
        raise ValueError("adaptive attacks need at least two honest updates")
    stacked = torch.stack(honest)
    mu = stacked.mean(dim=0)
    if kind == "alie":
        shift = alie_z(len(updates), len(bad)) if z is None else z
        forged = mu - shift * stacked.std(dim=0)
    elif kind == "ipm":
        forged = -epsilon * mu
    else:
        raise ValueError(f"unknown adaptive attack {kind!r}")
    template = bad[0].delta
    delta = unflatten(forged, template)
    return [
        ClientUpdate(u.client, dict(delta), u.num_samples, u.extras) if u.client in attackers else u
        for u in updates
    ]
