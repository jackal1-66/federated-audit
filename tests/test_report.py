import numpy as np
from sklearn.metrics import roc_auc_score

from federated_audit.report.tables import auc


def test_rank_auc_equals_sklearn_including_ties() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 200))
        labels = rng.integers(0, 2, n)
        scores = np.round(rng.random(n) + 0.3 * labels, 1)  # rounding creates ties
        if len(np.unique(labels)) == 2:
            assert np.isclose(auc(scores, labels), roc_auc_score(labels, scores))


def test_rank_auc_is_undefined_for_one_class() -> None:
    assert np.isnan(auc(np.array([0.2, 0.9]), np.array([1, 1])))
