from pathlib import Path

import numpy as np
import pytest
import torch

from federated_audit import paths
from federated_audit.data import heart
from federated_audit.data.base import split_validation

PUBLISHED_COUNTS = {  # FLamby, Fed-Heart-Disease: train/test per centre
    "cleveland": (199, 104),
    "hungarian": (172, 89),
    "switzerland": (30, 16),
    "va": (85, 45),
}


def _write_fake_site(path: Path, n: int, rng: np.random.Generator) -> None:
    rows = []
    for i in range(n):
        row = [
            rng.integers(30, 80),  # age
            rng.integers(0, 2),  # sex
            rng.integers(1, 5),  # chest-pain type
            rng.integers(90, 180),  # trestbps
            rng.integers(150, 300),  # chol
            rng.integers(0, 2),  # fbs
            rng.integers(0, 3),  # restecg
            rng.integers(90, 200),  # thalach
            rng.integers(0, 2),  # exang
            round(float(rng.uniform(0, 4)), 1),  # oldpeak
            "?",  # slope (dropped)
            "?",  # ca (dropped)
            "?",  # thal (dropped)
            i % 5,  # diagnosis 0-4
        ]
        if i == 0:
            row[3] = "?"  # a missing kept column: this row must be dropped
        rows.append(",".join(str(v) for v in row))
    path.write_text("\n".join(rows) + "\n")


@pytest.fixture
def fake_heart_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    for name in heart.SITES:
        _write_fake_site(tmp_path / f"processed.{name}.data", 60, rng)
    return tmp_path


def test_preprocessing_on_synthetic_files(fake_heart_dir: Path) -> None:
    data = heart.load(fake_heart_dir)
    assert [s.name for s in data.sites] == list(heart.SITES)
    for site in data.sites:
        x, _ = site.train[0]
        assert x.shape == (heart.NUM_FEATURES,)
        assert set(torch.unique(site.train.targets).tolist()) <= {0, 1}  # type: ignore[attr-defined]
        mean = site.train.features.mean(dim=0)  # type: ignore[attr-defined]
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5)
        assert len(site.train) + len(site.test) == 59


def test_split_is_deterministic(fake_heart_dir: Path) -> None:
    a = heart.load(fake_heart_dir)
    b = heart.load(fake_heart_dir)
    for sa, sb in zip(a.sites, b.sites, strict=True):
        assert torch.equal(sa.test.features, sb.test.features)  # type: ignore[attr-defined]


def test_validation_split_keeps_test_untouched(fake_heart_dir: Path) -> None:
    site = heart.load(fake_heart_dir).sites[0]
    train, val = split_validation(site, fraction=0.25, seed=0)
    assert len(train.train) + len(val.test) == len(site.train)
    assert train.test is site.test


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare heart"):
        heart.load(tmp_path)


@pytest.mark.flamby
def test_counts_match_published_split() -> None:
    data_dir = paths.data_dir() / "heart"
    if not (data_dir / "processed.va.data").is_file():
        pytest.skip(f"Fed-Heart-Disease not downloaded under {data_dir}")
    data = heart.load(data_dir)
    counts = {s.name: (len(s.train), len(s.test)) for s in data.sites}
    assert counts == PUBLISHED_COUNTS
    assert sum(a + b for a, b in counts.values()) == 740


def test_a_single_site_loads_from_its_own_file_only(fake_heart_dir: Path) -> None:
    full = heart.load(fake_heart_dir)
    for other in ("cleveland", "hungarian", "switzerland"):
        (fake_heart_dir / f"processed.{other}.data").unlink()
    alone = heart.load(fake_heart_dir, sites=("va",))
    assert [s.name for s in alone.sites] == ["va"]
    assert torch.equal(alone.sites[0].train.features, full.site("va").train.features)  # type: ignore[attr-defined]
