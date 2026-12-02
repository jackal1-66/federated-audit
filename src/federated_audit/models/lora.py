"""Low-rank adapters (Hu et al. 2021) for Linear and 1x1 Conv2d layers.

Each wrapped layer computes base(x) + (alpha / r) * B(A(x)) with the base weights frozen and
only A (r x in) and B (out x r) trainable. B starts at zero, so wrapping does not change the
model's output; only the adapters (far fewer values) need to be shared.
"""

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.base(x) + self.scale * self.up(self.down(x))
        return out


class LoRAPointwise(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        stride = (base.stride[0], base.stride[1])
        self.down = nn.Conv2d(base.in_channels, rank, 1, stride=stride, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.base(x) + self.scale * self.up(self.down(x))
        return out


def apply_lora(model: nn.Module, rank: int = 4, alpha: float = 8.0) -> nn.Module:
    """Wrap every Linear and ungrouped 1x1 Conv2d in place; freeze everything else."""
    for p in model.parameters():
        p.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, rank, alpha))
            elif isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1) and child.groups == 1:
                setattr(parent, name, LoRAPointwise(child, rank, alpha))
    return model


def adapter_names(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]
