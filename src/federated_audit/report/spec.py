"""Which runs make up each reported table."""

from federated_audit.data import heart

# table name -> (metric, [(row label, run name)])
TABLES: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "heart_baselines": (
        "auc",
        [
            ("Local only", "heart-local"),
            ("Centralised", "heart-centralised"),
            ("FedAvg", "heart-fedavg"),
        ],
    ),
    "heart_leave_one_site_out": (
        "auc",
        [("FedAvg, all sites", "heart-fedavg")]
        + [(f"FedAvg without {s}", f"heart-fedavg-loso-{s}") for s in heart.SITES],
    ),
    "isic2019_baselines": (
        "balanced_accuracy",
        [
            ("Local only", "isic2019-local"),
            ("Centralised", "isic2019-centralised"),
            ("FedAvg", "isic2019-fedavg"),
        ],
    ),
}
