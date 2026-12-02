"""Experiment configuration, validated when loaded."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Strict):
    name: Literal["heart", "isic2019", "synthetic"]
    split: Literal["natural", "dirichlet"] = "natural"
    alpha: float | None = Field(default=None, gt=0)
    num_clients: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def _dirichlet_needs_params(self) -> "DatasetConfig":
        if (self.split == "dirichlet") != (self.alpha is not None and self.num_clients is not None):
            raise ValueError("alpha and num_clients are required exactly when split is dirichlet")
        return self


class ModelConfig(_Strict):
    name: str
    hidden: int = Field(default=64, ge=1)


class AggregatorConfig(_Strict):
    name: str = "fedavg"
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)


class LocalTrainingConfig(_Strict):
    epochs: int = Field(default=1, ge=1)
    steps: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=32, ge=1)
    lr: float = Field(default=0.01, gt=0)
    optimizer: Literal["sgd", "adam"] = "sgd"
    momentum: float = Field(default=0.0, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    proximal_mu: float = Field(default=0.0, ge=0)


class AttackConfig(_Strict):
    kind: Literal["label_flip", "sign_flip", "scale", "backdoor"]
    clients: list[str] = Field(min_length=1)
    scale: float = Field(default=1.0, gt=0)
    target: int = Field(default=0, ge=0)  # backdoor target class
    fraction: float = Field(default=0.5, gt=0, le=1)  # share of a backdoor client's data poisoned


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    dataset: DatasetConfig
    model: ModelConfig
    mode: Literal["federated", "local", "centralised"] = "federated"
    aggregator: AggregatorConfig = AggregatorConfig()
    rounds: int = Field(default=1, ge=1)
    clients_per_round: int | None = Field(default=None, ge=1)
    local: LocalTrainingConfig = LocalTrainingConfig()
    seeds: list[int] = Field(default=[0, 1, 2], min_length=1)
    eval_every: int = Field(default=1, ge=1)
    personalisation: Literal["none", "batchnorm"] = "none"
    attack: AttackConfig | None = None
    holdout_site: str | None = None
    validation_fraction: float | None = Field(default=None, gt=0, lt=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    cpu_threads: int | None = Field(default=None, ge=1)  # small models run faster on one
    data_workers: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> "ExperimentConfig":
        if self.holdout_site is not None and self.mode != "federated":
            raise ValueError("holdout_site is only meaningful in federated mode")
        if self.attack is not None and self.mode != "federated":
            raise ValueError("attacks are only meaningful in federated mode")
        if self.aggregator.name == "scaffold" and (
            self.local.optimizer != "sgd" or self.local.momentum != 0
        ):
            raise ValueError("SCAFFOLD's control-variate update assumes plain SGD (no momentum)")
        return self


def load(path: Path) -> ExperimentConfig:
    with path.open() as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return ExperimentConfig.model_validate(raw)
