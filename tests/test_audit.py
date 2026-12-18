import numpy as np
import pytest

from federated_audit.attacks import audit


def test_clopper_pearson_matches_the_closed_form_at_zero() -> None:
    low, high = audit.clopper_pearson(0, 100, 0.95)
    assert low == 0.0
    assert high == pytest.approx(1 - 0.05 ** (1 / 100))
    low, high = audit.clopper_pearson(100, 100, 0.95)
    assert low == pytest.approx(0.05 ** (1 / 100))
    assert high == 1.0


def test_random_scores_give_almost_nothing() -> None:
    rng = np.random.default_rng(0)
    member = rng.random(20000) < 0.5
    result = audit.epsilon_lower_bound(rng.random(20000), member, delta=1e-5)
    assert result.epsilon_lower < 0.1


@pytest.mark.parametrize("seed", range(5))
def test_randomised_response_is_bounded_by_its_true_epsilon(seed: int) -> None:
    # Randomised response is exactly eps-DP: it reports the true bit with probability
    # e^eps / (1 + e^eps). A valid lower bound must stay at or below eps, and come close
    # with many independent trials.
    eps = 1.0
    rng = np.random.default_rng(seed)
    member = rng.random(40000) < 0.5
    keep = rng.random(40000) < np.exp(eps) / (1 + np.exp(eps))
    scores = np.where(keep, member, ~member).astype(float)
    result = audit.epsilon_lower_bound(scores, member, delta=0.0, seed=seed)
    assert result.epsilon_lower <= eps
    assert result.epsilon_lower > 0.9


def test_perfect_separation_gives_a_large_bound() -> None:
    member = np.arange(4000) % 2 == 0
    result = audit.epsilon_lower_bound(member.astype(float), member, delta=1e-5)
    assert result.epsilon_lower > 5


def test_reversed_scores_are_found() -> None:
    rng = np.random.default_rng(1)
    member = rng.random(20000) < 0.5
    scores = np.where(member, -1.0, 1.0) + rng.normal(0, 1, 20000)
    result = audit.epsilon_lower_bound(scores, member, delta=1e-5)
    assert result.reversed
    assert result.epsilon_lower > 1
