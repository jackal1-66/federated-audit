"""Fed-Heart-Disease: UCI Heart Disease, one site per hospital.

Reproduces FLamby's preprocessing and train/test split (Ogier du Terrail et al. 2022):
columns 10-12 (slope, ca, thal) are dropped because they are mostly missing outside
Cleveland, remaining rows with missing values are dropped, chest-pain type and resting ECG
are one-hot encoded with the first category dropped, the 0-4 diagnosis is binarised, and
each site is split 66/34 with a fixed seed. Features are standardised with the training
statistics of the site they belong to, or of the pooled training set for centralised runs.
"""

import urllib.request
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from federated_audit.data.base import FederatedDataset, Site

SITES = ("cleveland", "hungarian", "switzerland", "va")
BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
NUM_FEATURES = 13

_NUMERIC_COLUMNS = [
    0,
    1,
    3,
    4,
    5,
    7,
    8,
    9,
]  # age, sex, trestbps, chol, fbs, thalach, exang, oldpeak
_CATEGORIES = {2: [1, 2, 3, 4], 6: [0, 1, 2]}  # chest-pain type, resting ECG
_TRAIN_FRACTION = 0.66
_SPLIT_SEED = 43
_STD_EPS = 1e-9


class TabularDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Features and integer labels held in memory."""

    def __init__(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        if len(features) != len(targets):
            raise ValueError("features and targets differ in length")
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


def _read_site(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, header=None, na_values="?")
    df = df.drop(columns=[10, 11, 12]).dropna(axis=0).apply(pd.to_numeric)
    columns = [df[c].to_numpy(dtype=np.float32) for c in _NUMERIC_COLUMNS]
    for col, categories in _CATEGORIES.items():
        columns += [(df[col] == v).to_numpy(dtype=np.float32) for v in categories[1:]]
    features = np.stack(columns, axis=1)
    labels = (df[13].to_numpy() > 0).astype(np.int64)
    return features, labels


def _split(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes, counts = np.unique(labels, return_counts=True)
    stratify = labels if len(classes) > 1 and counts.min() > 2 else None
    train_idx, test_idx = train_test_split(
        np.arange(len(labels)),
        test_size=1.0 - _TRAIN_FRACTION,
        train_size=_TRAIN_FRACTION,
        random_state=_SPLIT_SEED,
        shuffle=True,
        stratify=stratify,
    )
    return np.sort(train_idx), np.sort(test_idx)


def _standardise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((x - mean) / (std + _STD_EPS))


def prepare(data_dir: Path) -> None:
    """Download the four processed site files from the UCI repository (CC BY 4.0)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in SITES:
        dest = data_dir / f"processed.{name}.data"
        if not dest.is_file():
            urllib.request.urlretrieve(f"{BASE_URL}processed.{name}.data", dest)


def load(
    data_dir: Path,
    normalisation: Literal["site", "pooled"] = "site",
    sites: tuple[str, ...] = SITES,
) -> FederatedDataset:
    """Load sites from FLamby's raw files ``processed.<site>.data`` (all four by default).

    With per-site normalisation a site needs only its own file, so a deployed client can
    load just its own data.
    """
    raw: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if not set(sites) <= set(SITES):
        raise ValueError(f"unknown sites {sorted(set(sites) - set(SITES))}")
    if normalisation == "pooled" and set(sites) != set(SITES):
        raise ValueError("pooled normalisation needs every site")
    for name in sites:
        path = data_dir / f"processed.{name}.data"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run `federated-audit prepare heart`")
        x, y = _read_site(path)
        train_idx, test_idx = _split(y)
        raw[name] = (x[train_idx], y[train_idx], x[test_idx], y[test_idx])

    pooled_train = np.concatenate([r[0] for r in raw.values()])
    loaded = []
    for name, (x_tr, y_tr, x_te, y_te) in raw.items():
        stats_source = x_tr if normalisation == "site" else pooled_train
        mean = stats_source.mean(axis=0)
        std = stats_source.std(axis=0, ddof=1)
        loaded.append(
            Site(
                name=name,
                train=TabularDataset(_standardise(x_tr, mean, std), torch.from_numpy(y_tr)),
                test=TabularDataset(_standardise(x_te, mean, std), torch.from_numpy(y_te)),
            )
        )
    return FederatedDataset("heart", tuple(loaded), task="binary", num_classes=2)
