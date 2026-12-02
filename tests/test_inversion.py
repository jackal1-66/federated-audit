import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from federated_audit.attacks.inversion import (
    InversionConfig,
    batch_gradient,
    invert,
    match,
    psnr,
    ssim,
)
from federated_audit.models.vision_small import small_cnn


def test_ssim_equals_scikit_image() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = rng.random((32, 40, 3))
        b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
        reference = structural_similarity(a, b, channel_axis=2, data_range=1.0)
        assert ssim(a, b) == pytest.approx(reference, abs=1e-6)
    assert ssim(a, a) == pytest.approx(1.0)


def test_psnr_known_values() -> None:
    a = np.zeros((4, 4, 3))
    assert psnr(a, a) == float("inf")
    assert psnr(a, a + 0.1) == pytest.approx(20.0)


def test_matching_recovers_a_permutation() -> None:
    rng = np.random.default_rng(1)
    originals = rng.random((5, 8, 8, 3))
    shuffled = originals[[3, 0, 4, 1, 2]]
    pairing = match(originals, shuffled)
    for i, j in enumerate(pairing):
        assert np.array_equal(originals[i], shuffled[j])


def test_inversion_reconstructs_a_single_small_image() -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # many threads only add contention for a model this small
    try:
        torch.manual_seed(0)
        # A network this wide makes the problem well-posed; with width 8 many images share
        # nearly the same gradient direction and the attack cannot recover the input.
        model = small_cnn(num_classes=4, image_size=16, width=32)
        x = torch.rand(1, 3, 16, 16)
        y = torch.tensor([2])
        target = [g.detach() for g in batch_gradient(model, x, y)]
        rec = invert(
            model,
            target,
            y,
            (1, 3, 16, 16),
            torch.zeros(1, 3, 1, 1),
            torch.ones(1, 3, 1, 1),
            InversionConfig(iterations=300),
            torch.Generator().manual_seed(1),
        )
    finally:
        torch.set_num_threads(threads)
    img = lambda t: t[0].permute(1, 2, 0).numpy()  # noqa: E731
    baseline = psnr(img(x), np.random.default_rng(2).random((16, 16, 3)))
    assert psnr(img(x), img(rec)) > baseline + 15
