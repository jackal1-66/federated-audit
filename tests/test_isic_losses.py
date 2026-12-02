import numpy as np
import pytest
import torch
from torch import nn

from federated_audit import paths
from federated_audit.data import isic
from federated_audit.fl.losses import FocalLoss

PUBLISHED_COUNTS = {  # FLamby, Fed-ISIC2019: train/test per centre
    "bcn": (9930, 2483),
    "vidir_molemax": (3163, 791),
    "vidir_modern": (2691, 672),
    "rosendahl": (1807, 452),
    "msk": (655, 164),
    "vienna_dias": (351, 88),
}


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return torch.randn(32, 8, generator=g), torch.randint(0, 8, (32,), generator=g)


def test_focal_with_gamma_zero_and_unit_weights_is_cross_entropy() -> None:
    logits, y = _batch()
    focal = FocalLoss([1.0] * 8, gamma=0.0)(logits, y)
    torch.testing.assert_close(focal, nn.CrossEntropyLoss()(logits, y))


def test_focal_weights_scale_each_sample() -> None:
    logits, y = _batch()
    alpha = torch.tensor(isic.FOCAL_ALPHA)
    per_sample = nn.CrossEntropyLoss(reduction="none")(logits, y)
    expected = (alpha[y] * per_sample).mean()
    torch.testing.assert_close(FocalLoss(isic.FOCAL_ALPHA, gamma=0.0)(logits, y), expected)


def test_focal_gamma_two_matches_hand_computation() -> None:
    logits, y = _batch()
    p = logits.softmax(1)[torch.arange(32), y]
    expected = (-((1 - p) ** 2) * p.log()).mean()
    torch.testing.assert_close(FocalLoss([1.0] * 8, gamma=2.0)(logits, y), expected)


def test_colour_constancy_leaves_neutral_grey_unchanged() -> None:
    grey = np.full((8, 8, 3), 120, dtype=np.uint8)
    assert np.array_equal(isic.colour_constancy(grey), grey)


def test_colour_constancy_removes_a_uniform_cast() -> None:
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 150, 100, 50
    out = isic.colour_constancy(img).astype(int)
    assert out[..., 0].max() - out[..., 2].min() <= 1


def test_colour_constancy_clips_instead_of_wrapping() -> None:
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[..., 0] = 10  # dim red channel gets a large gain
    img[..., 1] = 200
    img[..., 2] = 200
    img[0, 0, 0] = 250  # one bright red pixel: gain pushes it far above 255
    out = isic.colour_constancy(img)
    assert out[0, 0, 0] == 255


@pytest.mark.flamby
def test_counts_match_published_split() -> None:
    data_dir = paths.data_dir() / "isic2019"
    if not (data_dir / isic.SPLIT_FILE).is_file():
        pytest.skip(f"Fed-ISIC2019 not prepared under {data_dir}")
    data = isic.load(data_dir)
    counts = {s.name: (len(s.train), len(s.test)) for s in data.sites}  # type: ignore[arg-type]
    assert counts == PUBLISHED_COUNTS
