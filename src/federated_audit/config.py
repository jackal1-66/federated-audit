"""Experiment configuration, validated when loaded."""

import itertools
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Strict):
    name: Literal["heart", "isic2019", "synthetic", "tcga_brca"]
    split: Literal["natural", "dirichlet"] = "natural"
    alpha: float | None = Field(default=None, gt=0)
    num_clients: int | None = Field(default=None, ge=2)
    split_seed: int = 0  # fixes a synthetic partition across run seeds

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


class SampleDPConfig(_Strict):
    """Sample-level DP-SGD on each client, calibrated per client to a target epsilon."""

    epsilon: float = Field(gt=0)
    delta: float | None = Field(default=None, gt=0, lt=1)  # default 1 / (client sample count)
    max_grad_norm: float = Field(gt=0)
    batch_size: int = Field(ge=1)  # expected Poisson batch size; sample rate = batch / n


class LocalTrainingConfig(_Strict):
    epochs: int = Field(default=1, ge=1)
    steps: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=32, ge=1)
    lr: float = Field(default=0.01, gt=0)
    optimizer: Literal["sgd", "adam"] = "sgd"
    momentum: float = Field(default=0.0, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    proximal_mu: float = Field(default=0.0, ge=0)
    dp: SampleDPConfig | None = None


class AttackConfig(_Strict):
    kind: Literal["label_flip", "sign_flip", "scale", "backdoor", "alie", "ipm"]
    clients: list[str] = Field(min_length=1)
    scale: float = Field(default=1.0, gt=0)
    target: int = Field(default=0, ge=0)  # backdoor target class
    # share of a backdoor client's data poisoned; 0 poisons nothing (a control that still
    # measures how often the trigger alone yields the target class)
    fraction: float = Field(default=0.5, ge=0, le=1)
    z: float | None = Field(default=None, ge=0)  # alie: None uses the paper's z_max
    epsilon: float = Field(default=0.1, gt=0)  # ipm


class DistributedDPConfig(_Strict):
    """Client-level DP with distributed Skellam noise inside secure aggregation."""

    epsilon: float = Field(gt=0)
    delta: float = Field(default=1e-5, gt=0, lt=1)
    max_norm: float = Field(gt=0)


class EncryptionConfig(_Strict):
    """Secure aggregation of client updates.

    - ckks: single-key CKKS (server adds ciphertexts, clients decrypt).
    - secagg: pairwise masking without dropout recovery (server learns only the sum).
    - bonawitz: the full protocol of Bonawitz et al. 2017 with t-of-n dropout recovery,
      optionally with distributed DP.
    - threshold-ckks: multiparty CKKS (OpenFHE) with t-of-n recovery of key shares.
    """

    scheme: Literal["ckks", "secagg", "bonawitz", "threshold-ckks"]
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: list[int] = Field(default_factory=lambda: [60, 40, 60])
    scale_bits: int = Field(default=40, ge=20)
    client_clip: float | None = Field(default=None, gt=0)  # applied by honest clients only
    threshold: int | None = Field(default=None, ge=2)  # default: majority, n // 2 + 1
    dropout: float = Field(default=0.0, ge=0, lt=1)  # per client and round, after key sharing
    distributed_dp: DistributedDPConfig | None = None

    @model_validator(mode="after")
    def _scheme_options(self) -> "EncryptionConfig":
        recovers = self.scheme in ("bonawitz", "threshold-ckks")
        if not recovers and (self.threshold is not None or self.dropout > 0):
            raise ValueError("threshold and dropout need scheme bonawitz or threshold-ckks")
        if self.distributed_dp is not None and self.scheme != "bonawitz":
            raise ValueError("distributed_dp needs scheme bonawitz")
        if self.distributed_dp is not None and self.client_clip is not None:
            raise ValueError("distributed_dp clips to its own max_norm; drop client_clip")
        return self


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    dataset: DatasetConfig
    model: ModelConfig
    mode: Literal["federated", "local", "centralised"] = "federated"
    aggregator: AggregatorConfig = AggregatorConfig()
    rounds: int = Field(default=1, ge=1)
    clients_per_round: int | None = Field(default=None, ge=1)  # fixed-size sampling
    participation: float | None = Field(default=None, gt=0, le=1)  # Poisson sampling, rate q
    local: LocalTrainingConfig = LocalTrainingConfig()
    seeds: list[int] = Field(default=[0, 1, 2], min_length=1)
    eval_every: int = Field(default=1, ge=1)
    personalisation: Literal["none", "batchnorm", "ditto"] = "none"
    ditto_lambda: float | None = Field(default=None, ge=0)  # Ditto's lambda
    attack: AttackConfig | None = None
    encryption: EncryptionConfig | None = None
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
        if self.attack is not None and self.attack.kind in ("alie", "ipm") and self.encryption:
            raise ValueError("adaptive attacks need the honest updates, hidden by encryption")
        if self.dataset.name == "tcga_brca":
            if self.dataset.split != "natural":
                raise ValueError("label-skew splits need class labels; survival has none")
            if self.local.dp is not None:
                raise ValueError("DP-SGD needs per-sample losses; the Cox loss couples a batch")
            if self.attack is not None and self.attack.kind in ("label_flip", "backdoor"):
                raise ValueError(f"{self.attack.kind} needs class labels; survival has none")
        if (self.personalisation == "ditto") != (self.ditto_lambda is not None):
            raise ValueError("ditto_lambda is required exactly when personalisation is ditto")
        if self.participation is not None and self.clients_per_round is not None:
            raise ValueError("choose clients_per_round (fixed size) or participation (Poisson)")
        sampled = self.participation is not None or self.clients_per_round is not None
        if sampled and self.encryption is not None:
            raise ValueError("client sampling is not implemented for encrypted aggregation")
        if self.participation is not None and self.attack and self.attack.kind in ("alie", "ipm"):
            raise ValueError(
                "adaptive attacks need every attacker and two honest clients each round"
            )
        if self.encryption is not None:
            if self.mode != "federated" or self.personalisation != "none":
                raise ValueError("encryption applies to federated training without personalisation")
            if self.aggregator.name != "fedavg":
                raise ValueError(
                    f"aggregator {self.aggregator.name!r} needs individual updates or the "
                    "plaintext aggregate on the server and is not available with encryption; "
                    "use fedavg, optionally with encryption.client_clip"
                )
        if self.local.dp is not None and (
            self.local.steps is None or self.local.optimizer != "sgd" or self.local.momentum != 0
        ):
            raise ValueError("DP-SGD needs local.steps and plain SGD (no momentum)")
        if self.aggregator.name == "scaffold" and (
            self.local.optimizer != "sgd" or self.local.momentum != 0
        ):
            raise ValueError("SCAFFOLD's control-variate update assumes plain SGD (no momentum)")
        return self


def _set(raw: dict[str, Any], dotted: str, value: object) -> None:
    *parents, leaf = dotted.split(".")
    node = raw
    for key in parents:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"grid key {dotted!r}: {key!r} is not a mapping")
    node[leaf] = value


def _merge(raw: dict[str, Any], overlay: dict[str, Any], prefix: str = "") -> None:
    for key, value in overlay.items():
        if isinstance(value, dict):
            _merge(raw, value, f"{prefix}{key}.")
        else:
            _set(raw, f"{prefix}{key}", value)


def _slug(value: object) -> str:
    return re.sub(r"[^a-z0-9_.-]", "-", str(value).lower())


def expand(raw: dict[str, Any]) -> list[ExperimentConfig]:
    """Expand an optional ``grid`` into one validated config per combination.

    Grid keys are dotted paths with lists of values. Keys starting with ``variants`` (e.g.
    ``variants``, ``variants_attack``) hold lists of overlays, each with a ``label``,
    deep-merged into the config (for settings that change several keys at once). Variants
    are named ``<name>--<part>--...`` where a part is ``<key>_<value>`` or an overlay's
    label, so every run record maps back to one combination.
    """

    raw = dict(raw)
    grid = raw.pop("grid", None)
    if grid is None:
        return [ExperimentConfig.model_validate(raw)]
    if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError("grid must map dotted keys to non-empty lists")
    configs = []
    for values in itertools.product(*grid.values()):
        variant = yaml.safe_load(yaml.safe_dump(raw))  # deep copy of plain data
        parts = []
        for key, value in zip(grid, values, strict=True):
            if key.startswith("variants"):
                overlay = dict(value)
                parts.append(_slug(overlay.pop("label")))
                _merge(variant, overlay)
            else:
                _set(variant, key, value)
                parts.append(f"{key}_{_slug(value)}")
        variant["name"] = "--".join([raw["name"], *parts])
        configs.append(ExperimentConfig.model_validate(variant))
    return configs


def load(path: Path) -> list[ExperimentConfig]:
    """Load a config file; a ``grid`` key expands it into several configs."""
    with path.open() as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return expand(raw)
