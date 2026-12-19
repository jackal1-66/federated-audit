"""Name -> implementation tables for datasets, models and aggregators.

To add a dataset, model or aggregator, implement it and register it here.
"""

from collections.abc import Callable
from typing import Literal

from torch import nn

from federated_audit import paths
from federated_audit.aggregators.base import Aggregator
from federated_audit.aggregators.fedavg import FedAvg
from federated_audit.aggregators.fedopt import FedOpt
from federated_audit.aggregators.robust import Flame, Krum, Median, NormClip, TrimmedMean
from federated_audit.aggregators.scaffold import Scaffold
from federated_audit.config import AggregatorConfig, DatasetConfig, ModelConfig
from federated_audit.data import dirichlet, heart, isic, synthetic, tcga_brca
from federated_audit.data.base import FederatedDataset
from federated_audit.fl.losses import FocalLoss, default_loss
from federated_audit.models import tabular, vision

Normalisation = Literal["site", "pooled"]

_DATASETS: dict[str, Callable[[Normalisation], FederatedDataset]] = {
    "heart": lambda norm: heart.load(paths.data_dir() / "heart", norm),
    "synthetic": lambda norm: synthetic.load(),
    "isic2019": lambda norm: isic.load(paths.data_dir() / "isic2019"),
    "tcga_brca": lambda norm: tcga_brca.load(paths.data_dir() / "tcga_brca"),
}

# name -> (task, number of classes); lets a server build the model without any data
DATASET_INFO: dict[str, tuple[Literal["binary", "multiclass", "survival"], int]] = {
    "heart": ("binary", 2),
    "synthetic": ("binary", 2),
    "isic2019": ("multiclass", len(isic.CLASSES)),
    "tcga_brca": ("survival", 1),
}

_INPUT_DIMS = {
    "heart": heart.NUM_FEATURES,
    "synthetic": synthetic.NUM_FEATURES,
    "tcga_brca": tcga_brca.NUM_FEATURES,
}

_AGGREGATORS: dict[str, Callable[..., Aggregator]] = {
    "fedavg": FedAvg,
    "scaffold": Scaffold,
    "fedopt": FedOpt,
    "median": Median,
    "trimmed_mean": TrimmedMean,
    "krum": Krum,
    "norm_clip": NormClip,
    "flame": Flame,
}


def descriptor(cfg: DatasetConfig) -> FederatedDataset:
    """A dataset with no sites, carrying only what is needed to build the model."""
    task, classes = DATASET_INFO[cfg.name]
    return FederatedDataset(cfg.name, (), task, classes)


def dataset(
    cfg: DatasetConfig, normalisation: Normalisation, sites: tuple[str, ...] | None = None
) -> FederatedDataset:
    if cfg.name not in _DATASETS:
        raise KeyError(f"unknown dataset {cfg.name!r}; known: {sorted(_DATASETS)}")
    if sites is not None and cfg.name == "heart" and cfg.split == "natural":
        data = heart.load(paths.data_dir() / "heart", normalisation, sites)
    else:
        data = _DATASETS[cfg.name](normalisation)
    if cfg.split == "dirichlet":
        if cfg.alpha is None or cfg.num_clients is None:
            raise ValueError("dirichlet split needs alpha and num_clients")
        data = dirichlet.split(data, cfg.num_clients, cfg.alpha, cfg.split_seed)
    if sites is not None:
        data = FederatedDataset(
            data.name, tuple(data.site(s) for s in sites), data.task, data.num_classes
        )
    return data


def model_fn(cfg: ModelConfig, data: FederatedDataset) -> Callable[[], nn.Module]:
    outputs = data.num_classes if data.task == "multiclass" else 1
    base = data.name.split("-")[0]
    if cfg.name in ("logistic", "linear"):  # one linear layer; "linear" for Cox models
        return lambda: tabular.logistic(_INPUT_DIMS[base], outputs)
    if cfg.name == "mlp":
        return lambda: tabular.mlp(_INPUT_DIMS[base], cfg.hidden, outputs)
    if cfg.name == "efficientnet":
        return lambda: vision.efficientnet(outputs)
    raise KeyError(f"unknown model {cfg.name!r}")


def loss(data: FederatedDataset) -> nn.Module:
    if data.name.split("-")[0] == "isic2019":
        return FocalLoss(isic.FOCAL_ALPHA, gamma=2.0)
    return default_loss(data.task)


def aggregator(cfg: AggregatorConfig) -> Aggregator:
    if cfg.name not in _AGGREGATORS:
        raise KeyError(f"unknown aggregator {cfg.name!r}; known: {sorted(_AGGREGATORS)}")
    return _AGGREGATORS[cfg.name](**cfg.params)
