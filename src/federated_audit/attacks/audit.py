"""Empirical lower bound on epsilon from a membership attack (Jagielski et al., NeurIPS 2020).

For any test "member if score >= threshold" against an (epsilon, delta)-DP training run,
TPR <= e^eps FPR + delta and 1 - FPR <= e^eps (1 - TPR) + delta, so

    eps >= max(log((TPR - delta) / FPR), log((1 - FPR - delta) / (1 - TPR))).

DP is symmetric in the two neighbouring datasets, so the reversed test ("member if score is
low") gives valid bounds too; it is the same computation on -score. The orientation and
threshold are chosen on one random half of the attacked samples (by the same bounded estimate),
and evaluated on the other half with one-sided Clopper-Pearson bounds (TPR from below, FPR from
above, each at the given confidence), so the selection does not inflate the estimate.

Not a rigorous audit: the samples of one trained model are not independent trials, which the
Clopper-Pearson intervals assume. Rigorous audits train one model per trial (Jagielski et al.;
Nasr et al. 2021) or insert canaries independently (Steinke, Nasr and Jagielski 2023). The
result is a heuristic estimate of how much of the proven epsilon this attack demonstrates.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class Audit:
    epsilon_lower: float
    threshold: float
    reversed: bool  # True: "member if score < threshold"
    tpr_lower: float
    fpr_upper: float
    evaluation_samples: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def clopper_pearson(successes: int, trials: int, confidence: float) -> tuple[float, float]:
    """One-sided lower and upper bounds on a binomial rate, each at ``confidence``."""
    if trials <= 0:
        return 0.0, 1.0
    alpha = 1 - confidence
    low = 0.0 if successes == 0 else float(beta.ppf(alpha, successes, trials - successes + 1))
    high = (
        1.0
        if successes == trials
        else float(beta.ppf(1 - alpha, successes + 1, trials - successes))
    )
    return low, high


def epsilon_from_rates(tpr: float, fpr: float, delta: float) -> float:
    """The larger of the two DP lower bounds; 0 when neither is informative."""
    values = [0.0]
    if fpr > 0 and tpr - delta > 0:
        values.append(float(np.log((tpr - delta) / fpr)))
    if tpr < 1 and 1 - fpr - delta > 0:
        values.append(float(np.log((1 - fpr - delta) / (1 - tpr))))
    return max(values)


def _bounded(
    scores: np.ndarray, member: np.ndarray, threshold: float, delta: float, confidence: float
) -> tuple[float, float, float]:
    """(epsilon bound, TPR lower bound, FPR upper bound) of one threshold."""
    predicted = scores >= threshold
    tpr_low, _ = clopper_pearson(int(predicted[member].sum()), int(member.sum()), confidence)
    _, fpr_high = clopper_pearson(int(predicted[~member].sum()), int((~member).sum()), confidence)
    return epsilon_from_rates(tpr_low, fpr_high, delta), tpr_low, fpr_high


def epsilon_lower_bound(
    scores: np.ndarray,
    member: np.ndarray,
    delta: float,
    confidence: float = 0.95,
    seed: int = 0,
) -> Audit:
    """Heuristic lower bound on epsilon from attack ``scores`` (higher = member)."""
    member = member.astype(bool)
    order = np.random.default_rng(seed).permutation(len(scores))
    half = len(scores) // 2
    sel, ev = order[:half], order[half:]
    best = (-1.0, 0.0, False)
    for reverse in (False, True):
        s = -scores if reverse else scores
        for threshold in np.unique(np.quantile(s[sel], np.linspace(0.0, 1.0, 201))):
            value, _, _ = _bounded(s[sel], member[sel], float(threshold), delta, confidence)
            if value > best[0]:
                best = (value, float(threshold), reverse)
    _, threshold, reverse = best
    s = -scores[ev] if reverse else scores[ev]
    value, tpr_low, fpr_high = _bounded(s, member[ev], threshold, delta, confidence)
    return Audit(value, threshold, reverse, tpr_low, fpr_high, len(ev))
