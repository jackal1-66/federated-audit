"""Which runs make up each reported table, with captions stating what is measured."""

from dataclasses import dataclass

from federated_audit.data import heart
from federated_audit.report.tables import EfficiencyTable, GridTable, SiteTable, Table

_BOOT = "Mean over seeds, 95% bootstrap interval (resampling test samples within each site)."
METHODS = [
    "fedavg",
    "fedprox",
    "scaffold",
    "fedadam",
    "fedyogi",
    "fedadagrad",
    "median",
    "trimmed",
    "krum",
    "clip",
]
ALPHAS = ["0.1", "0.3", "1.0", "10.0", "100.0"]
STEPS = ["1", "10", "50", "200"]


@dataclass(frozen=True)
class Report:
    caption: str
    table: Table


REPORTS: dict[str, Report] = {
    "heart_baselines": Report(
        f"Fed-Heart-Disease, test AUC (FLamby settings: logistic regression, Adam). {_BOOT}",
        SiteTable(
            "auc",
            [
                ("Local only", "heart-local"),
                ("Centralised", "heart-centralised"),
                ("FedAvg", "heart-fedavg"),
            ],
        ),
    ),
    "heart_leave_one_site_out": Report(
        f"Fed-Heart-Disease, test AUC of FedAvg trained without one hospital. {_BOOT}",
        SiteTable(
            "auc",
            [("FedAvg, all sites", "heart-fedavg")]
            + [(f"FedAvg without {s}", f"heart-fedavg-loso-{s}") for s in heart.SITES],
        ),
    ),
    "isic2019_baselines": Report(
        "Fed-ISIC2019, test balanced accuracy (FLamby settings: EfficientNet-B0, focal loss, "
        f"Adam). {_BOOT}",
        SiteTable(
            "balanced_accuracy",
            [
                ("Local only", "isic2019-local"),
                ("Centralised", "isic2019-centralised"),
                ("FedAvg", "isic2019-fedavg"),
            ],
        ),
    ),
    "heart_methods_natural": Report(
        "Fed-Heart-Disease natural split, test AUC, local SGD (lr and each method's parameter "
        f"chosen on validation data). {_BOOT}",
        SiteTable("auc", [(m, f"heart-s1--{m}") for m in METHODS]),
    ),
    "heart_methods_natural_brier": Report(
        f"As above, Brier score (lower is better; sensitive to calibration). {_BOOT}",
        SiteTable("brier", [(m, f"heart-s1--{m}") for m in METHODS]),
    ),
    "heart_methods_alpha": Report(
        "Fed-Heart-Disease pooled and re-split into 4 clients by Dirichlet(alpha) label skew; "
        "test AUC of the global model on the common pooled test set (the same patients for "
        "every alpha). Hyper-parameters from the natural split, not re-tuned. "
        f"{_BOOT}",
        GridTable("auc", "pooled", METHODS, ALPHAS, "heart-s1-dir--dataset.alpha_{column}--{row}"),
    ),
    "heart_methods_efficiency": Report(
        "Fed-Heart-Disease natural split: first round at which test site-macro AUC reaches the "
        "target (mean over the seeds that reach it), cumulative bytes exchanged until then, and "
        "measured message sizes.",
        EfficiencyTable("auc", 0.83, [(m, f"heart-s1--{m}") for m in METHODS]),
    ),
    "heart_drift_accuracy": Report(
        "Client-drift stress test (mechanism check, untuned): Dirichlet alpha 0.1, local SGD lr "
        "0.1, K local steps per round; pooled test accuracy. AUC is unaffected because label "
        f"skew mainly moves the intercept, which does not change the ranking. {_BOOT}",
        GridTable(
            "accuracy",
            "pooled",
            ["fedavg", "fedprox", "fedprox-mu1", "scaffold"],
            STEPS,
            "heart-s1-drift--local.steps_{column}--{row}",
        ),
    ),
}
