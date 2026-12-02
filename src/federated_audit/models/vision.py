"""Image models. All return logits."""

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def efficientnet(num_classes: int, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with a new classification head (FLamby's Fed-ISIC2019 baseline)."""
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    head = model.classifier[1]
    assert isinstance(head, nn.Linear)
    model.classifier[1] = nn.Linear(head.in_features, num_classes)
    result: nn.Module = model
    return result
