"""Fed-TCGA-BRCA: breast-cancer survival from TCGA clinical data, one site per region.

Reproduces FLamby's dataset (Ogier du Terrail et al. 2022): 1,088 patients with 39 clinical
covariates (age and one-hot encoded ethnicity, race, stage and treatment variables), the
event indicator E (death observed) and time T (days), and FLamby's static train/test split of
each of the six regions. As in FLamby, features are used unscaled. The data are open-access
clinical records from the NCI Genomic Data Commons; FLamby distributes the preprocessed table
with its package, and ``prepare`` copies it from there.

Targets are (E, T) pairs, so a site's dataset returns a float tensor of shape (2,).
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from federated_audit.data.base import FederatedDataset, Site
from federated_audit.data.heart import TabularDataset

# FLamby's centre index -> region (from the tissue-source-site code of each patient id)
SITES = ("northeast", "south", "west", "midwest", "europe", "canada")
NUM_FEATURES = 39
_FILES = ("brca.csv", "train_test_split.csv")


def _flamby_dir() -> Path:
    spec = importlib.util.find_spec("flamby")
    if spec is None or spec.origin is None:
        raise RuntimeError("Fed-TCGA-BRCA is copied from FLamby: install the `flamby` extra")
    return Path(spec.origin).parent / "datasets" / "fed_tcga_brca"


def prepare(data_dir: Path) -> None:
    """Copy FLamby's preprocessed table and split file into ``data_dir``."""
    source = _flamby_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, path in zip(
        _FILES,
        (source / "brca.csv", source / "dataset_creation_scripts" / "train_test_split.csv"),
        strict=True,
    ):
        if not (data_dir / name).is_file():
            shutil.copyfile(path, data_dir / name)


def load(data_dir: Path) -> FederatedDataset:
    missing = [n for n in _FILES if not (data_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {data_dir}; run `prepare tcga_brca`")
    table = pd.read_csv(data_dir / "brca.csv").set_index("pid")
    split = pd.read_csv(data_dir / "train_test_split.csv")
    sites = []
    for index, name in enumerate(SITES):
        parts = []
        for fold in ("train", "test"):
            pids = split.loc[split["fold2"] == f"{fold}_{index}", "pid"]
            rows = table.loc[pids]
            x = torch.from_numpy(rows.iloc[:, :NUM_FEATURES].to_numpy(dtype=np.float32))
            y = torch.from_numpy(rows[["E", "T"]].to_numpy(dtype=np.float32))
            parts.append(TabularDataset(x, y))
        sites.append(Site(name, parts[0], parts[1]))
    return FederatedDataset("tcga_brca", tuple(sites), task="survival", num_classes=1)
