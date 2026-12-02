"""FedAvg (McMahan et al. 2017): sample-weighted mean of client deltas."""

from collections.abc import Sequence

from federated_audit.aggregators.base import (
    Aggregator,
    ClientUpdate,
    State,
    apply_delta,
    weighted_mean,
)


class FedAvg(Aggregator):
    def aggregate(self, global_state: State, updates: Sequence[ClientUpdate]) -> State:
        mean = weighted_mean([u.delta for u in updates], [u.num_samples for u in updates])
        return apply_delta(global_state, mean)
