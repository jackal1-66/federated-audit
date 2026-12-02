"""A small convolutional network without normalisation layers (no BatchNorm).

Used where per-sample gradients are needed (DP-SGD, gradient inversion at batch size 1) and
as the mid-sized model in the encryption overhead table.
"""

from torch import nn


def small_cnn(num_classes: int, image_size: int = 64, width: int = 32) -> nn.Module:
    side = image_size // 4
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(width, 2 * width, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(2 * width * side * side, num_classes),
    )
