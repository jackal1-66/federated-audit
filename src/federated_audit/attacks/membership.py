"""Membership inference against the final global model: loss threshold and LiRA-lite.

Setup (Carlini et al. 2022, adapted to federated training): M models are trained, each on a
random half of every site's data (each sample independently "in" with probability 1/2). For
every model and sample we record the loss and the logit-scaled confidence of the true label,
phi = log p_y - log(1 - p_y). Each of the first T models is then attacked with the other M - 1
as shadows, and the results are pooled.

- Loss threshold: score = -loss on the target model (members tend to have lower loss).
- LiRA-lite: Gaussians fitted to phi over the shadows that did and did not train on the
  sample, with one variance per group shared across samples (stable with few shadows);
  score = log N(phi; mu_in, s_in) - log N(phi; mu_out, s_out).

An (epsilon, delta)-DP training procedure bounds every attack's ROC curve:
TPR <= min(1, e^eps FPR + delta, 1 - e^-eps (1 - delta - FPR)).
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import norm
from torch import nn
from torch.utils.data import ConcatDataset, Subset

from federated_audit.data.base import FederatedDataset, Sample, Site, Task
from federated_audit.seeding import derive_seed


def split_in_out(
    data: FederatedDataset, model_index: int, seed: int
) -> tuple[FederatedDataset, np.ndarray]:
    """Re-split every site's full data (train + test) into a random in-half and out-half.

    Returns the dataset (train = members, test = non-members) and the membership mask over
    the concatenation of all sites' full data, in site order.
    """
    sites, masks = [], []
    for site in data.sites:
        full: ConcatDataset[Sample] = ConcatDataset([site.train, site.test])
        rng = np.random.default_rng(derive_seed(seed, "membership", model_index, site.name))
        member = rng.random(len(full)) < 0.5
        sites.append(
            Site(
                site.name,
                Subset(full, np.flatnonzero(member).tolist()),
                Subset(full, np.flatnonzero(~member).tolist()),
            )
        )
        masks.append(member)
    return FederatedDataset(data.name, tuple(sites), data.task, data.num_classes), np.concatenate(
        masks
    )


@torch.no_grad()
def sample_statistics(
    model: nn.Module, data: FederatedDataset, criterion_kind: Task, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample (loss, phi) over every site's full data, in the order of ``split_in_out``."""
    if criterion_kind == "survival":
        raise ValueError("membership inference is implemented for classification only")
    model.eval()
    losses, phis = [], []
    for site in data.sites:
        full: ConcatDataset[Sample] = ConcatDataset([site.train, site.test])
        x = torch.stack([full[i][0] for i in range(len(full))]).to(device)
        y = torch.stack([full[i][1] for i in range(len(full))]).long().to(device)
        z = model(x)
        if criterion_kind == "binary":
            signed = z.squeeze(-1) * (2 * y - 1).float()  # logit of the true label
            phi = signed
            loss = nn.functional.softplus(-signed)  # = -log sigmoid(signed)
        else:
            true = z.gather(1, y.view(-1, 1)).squeeze(1)
            others = z.clone()
            others.scatter_(1, y.view(-1, 1), float("-inf"))
            phi = true - torch.logsumexp(others, dim=1)
            loss = nn.functional.cross_entropy(z, y, reduction="none")
        losses.append(loss.cpu().numpy())
        phis.append(phi.cpu().numpy())
    return np.concatenate(losses), np.concatenate(phis)


def lira_scores(phi: np.ndarray, member: np.ndarray, target: int) -> np.ndarray:
    """LiRA-lite scores for model ``target`` using all other models as shadows."""
    shadows = np.delete(np.arange(len(phi)), target)
    p, m = phi[shadows], member[shadows]
    with np.errstate(invalid="ignore"):
        mu_in = np.nanmean(np.where(m, p, np.nan), axis=0)
        mu_out = np.nanmean(np.where(~m, p, np.nan), axis=0)
    s_in = float(np.nanstd(np.where(m, p - mu_in, np.nan)))
    s_out = float(np.nanstd(np.where(~m, p - mu_out, np.nan)))
    mu_in = np.where(np.isnan(mu_in), np.nanmean(mu_in), mu_in)
    mu_out = np.where(np.isnan(mu_out), np.nanmean(mu_out), mu_out)
    x = phi[target]
    return np.asarray(norm.logpdf(x, mu_in, s_in) - norm.logpdf(x, mu_out, s_out))


def roc(scores: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) over all thresholds, higher score = predicted member."""
    order = np.argsort(-scores, kind="stable")
    hits = member[order]
    tpr = np.concatenate([[0.0], np.cumsum(hits) / hits.sum()])
    fpr = np.concatenate([[0.0], np.cumsum(~hits) / (~hits).sum()])
    return fpr, tpr


def tpr_at(fpr: np.ndarray, tpr: np.ndarray, target_fpr: float) -> float:
    return float(tpr[fpr <= target_fpr].max())


def dp_tpr_bound(fpr: np.ndarray, epsilon: float, delta: float) -> np.ndarray:
    """Largest TPR any attack can reach at each FPR against an (epsilon, delta)-DP mechanism."""
    if np.isinf(epsilon):
        return np.ones_like(fpr)
    a = np.exp(epsilon) * fpr + delta
    b = 1 - np.exp(-epsilon) * (1 - delta - fpr)
    bound: np.ndarray = np.clip(np.minimum(a, b), 0, 1)
    return bound


def dp_auc_bound(epsilon: float, delta: float) -> float:
    grid = np.linspace(0, 1, 100_001)
    return float(np.trapezoid(dp_tpr_bound(grid, epsilon, delta), grid))


@dataclass(frozen=True)
class AttackResult:
    auc: float
    tpr_at_1pct: float
    tpr_at_5pct: float


def evaluate_attack(scores: np.ndarray, member: np.ndarray) -> AttackResult:
    fpr, tpr = roc(scores, member)
    return AttackResult(
        auc=float(np.trapezoid(tpr, fpr)),
        tpr_at_1pct=tpr_at(fpr, tpr, 0.01),
        tpr_at_5pct=tpr_at(fpr, tpr, 0.05),
    )


def attack_all(
    losses: np.ndarray, phi: np.ndarray, member: np.ndarray, targets: int
) -> dict[str, AttackResult]:
    """Attack models 0..targets-1 in turn and pool the scores."""
    pooled: dict[str, list[np.ndarray]] = {"loss": [], "lira": []}
    labels = []
    for t in range(targets):
        pooled["loss"].append(-losses[t])
        pooled["lira"].append(lira_scores(phi, member, t))
        labels.append(member[t])
    truth = np.concatenate(labels)
    return {k: evaluate_attack(np.concatenate(v), truth) for k, v in pooled.items()}
