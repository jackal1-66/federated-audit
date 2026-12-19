"""Prediction and metrics.

Binary tasks: accuracy at threshold 0.5, ROC AUC (ranking only) and the Brier score (mean
squared error of the predicted probability, sensitive to calibration). Multi-class tasks:
accuracy and balanced accuracy (mean per-class recall), the metric FLamby uses for
Fed-ISIC2019.
"""

import warnings

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from federated_audit.data.base import Task


@torch.no_grad()
def predict(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    task: Task,
    device: torch.device,
    batch_size: int = 512,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, labels). Scores are P(y=1) for binary, class probabilities otherwise."""
    model.eval()
    scores, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    for x, y in loader:
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            # e.g. negative batch-norm running variances; argmax would turn NaN into class 0
            raise ValueError("the model produced non-finite outputs")
        prob = torch.sigmoid(logits.squeeze(-1)) if task == "binary" else logits.softmax(-1)
        scores.append(prob.float().cpu().numpy())
        labels.append(y.long().cpu().numpy())
    return np.concatenate(scores), np.concatenate(labels)


def compute(task: Task, scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if task == "binary":
        acc = float(((scores > 0.5).astype(np.int64) == labels).mean())
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else np.nan
        brier = float(np.mean((scores - labels) ** 2))
        return {"accuracy": acc, "auc": auc, "brier": brier}
    pred = scores.argmax(axis=1)
    with warnings.catch_warnings():
        # Small sites lack some classes; balanced accuracy then averages over those present.
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        balanced = float(balanced_accuracy_score(labels, pred))
    return {"accuracy": float((pred == labels).mean()), "balanced_accuracy": balanced}
