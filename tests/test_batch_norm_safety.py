import pytest
import torch

from federated_audit.eval import metrics
from federated_audit.fl.client import pack
from federated_audit.fl.messages import Message, MessageError
from federated_audit.fl.server import validate_update


def _reply(delta: dict[str, torch.Tensor]) -> Message:
    return Message("update", 0, "a", tensors=pack(delta, "delta/"), meta={"num_samples": 10})


def test_server_rejects_updates_implying_negative_running_variances() -> None:
    state = {"w": torch.zeros(3), "bn.running_var": torch.ones(3)}
    ok = validate_update(
        _reply({"w": torch.ones(3), "bn.running_var": -0.5 * torch.ones(3)}), "a", 0, state
    )
    assert ok.client == "a"
    bad = _reply({"w": torch.ones(3), "bn.running_var": torch.tensor([0.0, -1.5, 0.0])})
    with pytest.raises(MessageError, match="negative running variances"):
        validate_update(bad, "a", 0, state)


def test_negative_running_variance_gives_nan_and_evaluation_refuses() -> None:
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 3))
    model[0].running_var.fill_(-1.0)
    data = torch.utils.data.TensorDataset(torch.randn(8, 2), torch.zeros(8, dtype=torch.long))
    with pytest.raises(ValueError, match="non-finite"):
        metrics.predict(model, data, "multiclass", torch.device("cpu"))
