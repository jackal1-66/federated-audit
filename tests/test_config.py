import pytest
from pydantic import ValidationError

from federated_audit.config import ExperimentConfig, expand

BASE = {"name": "g", "dataset": {"name": "synthetic"}, "model": {"name": "logistic"}}


def test_grid_expands_into_named_variants() -> None:
    raw = {
        "name": "g",
        "dataset": {"name": "synthetic"},
        "model": {"name": "logistic"},
        "grid": {"aggregator.name": ["fedavg", "median"], "local.lr": [0.1, 0.01]},
    }
    configs = expand(raw)
    assert [c.name for c in configs] == [
        "g--aggregator.name_fedavg--local.lr_0.1",
        "g--aggregator.name_fedavg--local.lr_0.01",
        "g--aggregator.name_median--local.lr_0.1",
        "g--aggregator.name_median--local.lr_0.01",
    ]
    assert configs[3].aggregator.name == "median"
    assert configs[3].local.lr == 0.01
    assert "grid" in raw  # the input is not modified


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "local": {"lr_": 0.1}})


def test_scaffold_requires_plain_sgd() -> None:
    with pytest.raises(ValidationError, match="plain SGD"):
        ExperimentConfig.model_validate(
            {**BASE, "aggregator": {"name": "scaffold"}, "local": {"optimizer": "adam"}}
        )


def test_variants_overlay_several_keys_under_one_label() -> None:
    raw = {
        **BASE,
        "grid": {
            "variants": [
                {"label": "fedavg"},
                {"label": "fedprox", "local": {"proximal_mu": 0.01, "lr": 0.3}},
            ],
            "dataset.split": ["natural"],
        },
    }
    plain, prox = expand(raw)
    assert prox.name == "g--fedprox--dataset.split_natural"
    assert (prox.local.proximal_mu, prox.local.lr) == (0.01, 0.3)
    assert plain.local.proximal_mu == 0.0
