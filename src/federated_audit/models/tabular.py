"""Models for tabular data. All models return logits."""

from torch import nn


def logistic(num_features: int, num_outputs: int = 1) -> nn.Module:
    """The FLamby Fed-Heart-Disease baseline: a single linear layer."""
    return nn.Linear(num_features, num_outputs)


def mlp(num_features: int, hidden: int = 64, num_outputs: int = 1) -> nn.Module:
    return nn.Sequential(
        nn.Linear(num_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_outputs),
    )
