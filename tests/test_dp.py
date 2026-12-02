import copy

import pytest
import torch
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.optimizers import DPOptimizer
from torch import nn

from federated_audit.privacy import accounting
from federated_audit.privacy.dpsgd import (
    DPConfig,
    check_compatible,
    clip,
    noisy_mean,
    per_sample_gradients,
    poisson_batches,
)


def _setup(batch: int = 12, width: int = 6) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(width, 8), nn.Tanh(), nn.Linear(8, 3))
    x = torch.randn(batch, width) * 3  # large inputs: several gradients exceed the clip norm
    y = torch.randint(0, 3, (batch,))
    return model, x, y


def test_per_sample_gradients_equal_individual_backward_passes() -> None:
    model, x, y = _setup()
    ce = nn.CrossEntropyLoss()
    ours = per_sample_gradients(model, ce, x, y, "multiclass")
    for i in range(len(x)):
        model.zero_grad()
        ce(model(x[i : i + 1]), y[i : i + 1]).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None
            torch.testing.assert_close(ours[name][i], p.grad, atol=1e-6, rtol=1e-5)


def _opacus_gradient(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, sigma: float, c: float
) -> dict[str, torch.Tensor]:
    gsm = GradSampleModule(copy.deepcopy(model), loss_reduction="mean")
    opt = DPOptimizer(
        torch.optim.SGD(gsm.parameters(), lr=0.1),
        noise_multiplier=sigma,
        max_grad_norm=c,
        expected_batch_size=len(x),
        loss_reduction="mean",
    )
    nn.CrossEntropyLoss()(gsm(x), y).backward()
    opt.pre_step()
    return {
        n.removeprefix("_module."): p.grad.clone()
        for n, p in gsm.named_parameters()
        if p.grad is not None
    }


def test_clipped_mean_matches_opacus_without_noise() -> None:
    model, x, y = _setup()
    c = 1.0
    clipped, norms = clip(per_sample_gradients(model, nn.CrossEntropyLoss(), x, y, "multiclass"), c)
    assert (norms > c).sum() >= 3  # clipping is actually exercised
    dp = DPConfig(noise_multiplier=0.0, max_grad_norm=c, sample_rate=1.0)
    ours = noisy_mean({k: g.sum(0) for k, g in clipped.items()}, dp, len(x), torch.Generator())
    reference = _opacus_gradient(model, x, y, sigma=0.0, c=c)
    for k in ours:
        torch.testing.assert_close(ours[k], reference[k], atol=1e-6, rtol=1e-5)


def test_noise_statistics_match_opacus_and_theory() -> None:
    torch.manual_seed(1)
    model = nn.Linear(100, 100)  # 10,100 coordinates
    x, y = torch.randn(16, 100), torch.randint(0, 100, (16,))
    sigma, c, batch = 1.3, 0.5, 16
    clipped, _ = clip(per_sample_gradients(model, nn.CrossEntropyLoss(), x, y, "multiclass"), c)
    clean = {k: g.sum(0) / batch for k, g in clipped.items()}
    dp = DPConfig(noise_multiplier=sigma, max_grad_norm=c, sample_rate=1.0)
    ours = noisy_mean(
        {k: g.sum(0) for k, g in clipped.items()}, dp, batch, torch.Generator().manual_seed(2)
    )
    theirs = _opacus_gradient(model, x, y, sigma=sigma, c=c)
    expected = sigma * c / batch
    for grads in (ours, theirs):
        noise = torch.cat([(grads[k] - clean[k]).flatten() for k in clean])
        assert abs(float(noise.mean())) < 4 * expected / noise.numel() ** 0.5
        assert float(noise.std()) == pytest.approx(expected, rel=0.03)


def test_epsilon_against_published_dpsgd_example_and_opacus() -> None:
    # Abadi et al. 2016, Section 3.1: q = 0.01, sigma = 4, delta = 1e-5, T = 10,000 gives
    # epsilon ~ 1.26 with the moments accountant. RDP accounting uses the same Renyi curve
    # but a tighter conversion to (epsilon, delta), so it must not exceed that value; a
    # large gap would indicate a wrong delta or step count.
    eps = accounting.epsilon(4.0, 0.01, 10_000, 1e-5)
    reference = RDPAccountant()
    reference.history = [(4.0, 0.01, 10_000)]
    assert eps == pytest.approx(reference.get_epsilon(1e-5), rel=1e-9)
    assert 0.75 * 1.26 <= eps <= 1.26


def test_noise_multiplier_search_agrees_with_opacus() -> None:
    ours = accounting.noise_multiplier_for(2.0, 1e-5, 0.02, 3000)
    theirs = get_noise_multiplier(
        target_epsilon=2.0, target_delta=1e-5, sample_rate=0.02, steps=3000, accountant="rdp"
    )
    assert ours == pytest.approx(theirs, rel=0.02)
    assert accounting.epsilon(ours, 0.02, 3000, 1e-5) <= 2.0


def test_poisson_batches_have_expected_size() -> None:
    sizes = [len(b) for b in poisson_batches(1000, 0.05, 400, torch.Generator().manual_seed(0))]
    assert sum(sizes) / len(sizes) == pytest.approx(50, rel=0.05)
    assert len(set(sizes)) > 5  # sizes vary, unlike fixed-size batches


def test_batchnorm_is_rejected() -> None:
    with pytest.raises(ValueError, match="BatchNorm"):
        check_compatible(nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)))
