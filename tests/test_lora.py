import torch
from torch import nn

from federated_audit.models.lora import adapter_names, apply_lora


def _model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 1), nn.ReLU(), nn.Conv2d(8, 8, 3), nn.Flatten(), nn.Linear(8 * 6 * 6, 4)
    )


def test_wrapping_keeps_outputs_and_trains_only_adapters() -> None:
    torch.manual_seed(0)
    model = _model()
    x = torch.randn(2, 3, 8, 8)
    before = model(x)
    adapted = apply_lora(model, rank=2)
    torch.testing.assert_close(adapted(x), before)
    names = adapter_names(adapted)
    assert names
    assert all(".down." in n or ".up." in n for n in names)
    assert not any(p.requires_grad for n, p in adapted.named_parameters() if n not in names)
