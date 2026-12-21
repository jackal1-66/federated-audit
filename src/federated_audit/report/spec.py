"""Which runs make up each reported table, with captions stating what is measured."""

from dataclasses import dataclass

from federated_audit.data import heart
from federated_audit.report.tables import (
    AuditTable,
    BackdoorTable,
    EfficiencyTable,
    GridTable,
    InversionTable,
    MembershipTable,
    OverheadTable,
    ScalingTable,
    SiteTable,
    Table,
)

_BOOT = "Mean over seeds, 95% bootstrap interval (resampling test samples within each site)."
_SPREAD = (
    "The interval covers test sampling only; the DP noise makes results vary between seeds, "
    "shown as the standard deviation of the site-macro value over 20 seeds."
)
_GRID_SPREAD = "sd: standard deviation of the AUC over seeds (training randomness)."
DROPOUTS = ["0", "0.1", "0.2", "0.3"]
ADAPTIVE_ATTACKS = ["none", "alie-1-z1", "alie-2", "alie-2-z1", "ipm-2-e0.5", "ipm-2-e4"]
DEFENCES = [
    "fedavg",
    "median",
    "trimmed-k1",
    "krum",
    "multikrum",
    "clip",
    "clip-weakdp",
    "flame",
]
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
EPSILONS = ["inf", "8", "4", "2", "1"]
MIA_VARIANTS = [
    "logistic-nodp",
    *[f"logistic-sample-eps{e}" for e in (8, 4, 2, 1)],
    *[f"logistic-client-eps{e}" for e in (8, 4, 2, 1)],
    "mlp-nodp",
    "mlp-sample-eps8",
    "mlp-sample-eps1",
]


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
        "Adam). Ditto: each centre scored with its personal model; validation could not separate "
        "lambda 0.1 and 1 (tuning_tune-ditto-isic.md), so both are shown. "
        f"{_BOOT}",
        SiteTable(
            "balanced_accuracy",
            [
                ("Local only", "isic2019-local"),
                ("Centralised", "isic2019-centralised"),
                ("FedAvg", "isic2019-fedavg"),
                ("FedBN", "isic2019-fedbn"),
                ("Ditto, lambda 0.1", "isic2019-ditto"),
                ("Ditto, lambda 1", "isic2019-ditto-lam1"),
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
    "heart_robustness": Report(
        "Malicious clients: Fed-Heart-Disease pooled and split into 6 clients (Dirichlet alpha "
        "1.0; attackers client0 with 85 and client1 with 52 of 486 training samples). Sign flip "
        "sends -4x and scale sends 10x the honest update. Test AUC of the global model on the "
        "pooled test set. Krum uses f = 1; its guarantee does not cover 2 attackers. Trimmed "
        "(beta 0.34, 2 per side) equals the median for n = 6. "
        f"{_BOOT}",
        GridTable(
            "auc",
            "pooled",
            [
                "none",
                "labelflip-1",
                "labelflip-2",
                "signflip-1",
                "signflip-2",
                "scale-1",
                "scale-2",
            ],
            ["fedavg", "median", "trimmed-k1", "trimmed", "krum", "multikrum", "clip"],
            "heart-s1-robust--{row}--{column}",
        ),
    ),
    "heart_dp_sample": Report(
        "Fed-Heart-Disease, sample-level DP-SGD on every client (delta = 1/(10 n) per site, "
        f"400 local steps), test AUC per site. The server need not be trusted. {_BOOT}",
        SiteTable("auc", [(f"epsilon {e}", f"heart-s2-sample--eps-{e}") for e in EPSILONS]),
    ),
    "heart_dp_local": Report(
        "Fed-Heart-Disease, each hospital training alone with sample-level DP-SGD (same settings), "
        f"own-site test AUC. {_BOOT}",
        SiteTable("auc", [(f"epsilon {e}", f"heart-s2-local--eps-{e}") for e in EPSILONS]),
    ),
    "heart_dp_client": Report(
        "Fed-Heart-Disease, client-level DP-FedAvg (delta = 1e-5, all 4 clients every round, so "
        f"no amplification by sampling), test AUC per site. The server must be trusted. {_BOOT} "
        f"{_SPREAD}",
        SiteTable(
            "auc",
            [(f"epsilon {e}", f"heart-s2-client--eps-{e}") for e in EPSILONS],
            seed_spread=True,
        ),
    ),
    "heart_dp_sampling": Report(
        "Fed-Heart-Disease, client-level DP-FedAvg with Poisson client sampling: each hospital "
        "takes part in each round with probability q; the noisy sum is divided by the expected "
        "number of participants q N. q = 1 rows are heart_dp_client. With q = 0.5 the noise "
        "multiplier roughly halves but so does the divisor, so the noise on the averaged update "
        "is about the same; 80 rounds give each hospital the expected participation of 40 "
        f"rounds at q = 1. {_BOOT} {_SPREAD}",
        SiteTable(
            "auc",
            [
                (f"{label}, epsilon {e}", f"{prefix}{e}")
                for e in EPSILONS
                for label, prefix in (
                    ("q = 1, 40 rounds", "heart-s2-client--eps-"),
                    ("q = 0.5, 40 rounds", "heart-s8-natural--r40--eps-"),
                    ("q = 0.5, 80 rounds", "heart-s8-natural--r80--eps-"),
                )
            ],
            seed_spread=True,
        ),
    ),
    "heart_dp_clients": Report(
        "Client-level DP-FedAvg as the number of clients grows: Fed-Heart-Disease pooled and "
        "re-split into N clients (Dirichlet alpha 10), clip 0.03, 40 rounds unless stated; "
        "q: Poisson participation rate. Test AUC of the global model on the pooled test set, "
        f"20 seeds. {_BOOT} {_GRID_SPREAD}",
        GridTable(
            "auc",
            "pooled",
            ["n4", "n10", "n20", "n30", "n20-q0.2", "n30-q0.2", "n20-q0.2-r200", "n30-q0.2-r200"],
            [f"eps-{e}" for e in EPSILONS],
            "heart-s8-scale--{row}--{column}",
            seed_spread=True,
        ),
    ),
    "heart_ditto": Report(
        "Ditto personalisation (Li et al. 2021) against FedAvg and local-only training on "
        "Fed-Heart-Disease: the natural split and Dirichlet(alpha) label-skew splits into 4 "
        "clients. Each client is scored with the model it would use (its personal model under "
        "Ditto). Validation could not separate the lambdas (tuning_tune-ditto.md). Site-macro "
        f"test AUC. {_BOOT}",
        GridTable(
            "auc",
            "site_macro",
            ["natural", "alpha0.1", "alpha0.3", "alpha1", "alpha10"],
            ["fedavg", "local", "ditto0.1", "ditto1"],
            "heart-s9-ditto--{row}--{column}",
        ),
    ),
    "tcga_brca": Report(
        "Fed-TCGA-BRCA (breast-cancer survival, 6 regions), linear Cox model, concordance index "
        "per region. Learning rates chosen on validation data (tuning_tune-lr-tcga.md). Few "
        "test events in Europe (2) and Canada (1) make their values close to meaningless; the "
        "pooled C-index ranks risk scores of different models for local and Ditto rows. "
        f"{_BOOT} The last column is the standard deviation of the site-macro value over the "
        "20 seeds (training randomness).",
        SiteTable(
            "c_index",
            [
                ("local only", "tcga-local"),
                ("FedAvg", "tcga-fedavg"),
                ("centralised", "tcga-centralised"),
                ("Ditto, lambda 0.1", "tcga-ditto--lam0.1"),
                ("Ditto, lambda 1", "tcga-ditto--lam1"),
            ],
            seed_spread=True,
        ),
    ),
    "heart_membership": Report(
        "Membership inference against the final global model (32 models on random halves of "
        "every site, 4 attacked with 31 shadows each; 2,960 attacked samples). Bound: the "
        "largest value any attack can reach against (epsilon, delta)-DP training, using the "
        "loosest epsilon and delta over sites. The overfitting MLP is a positive control.",
        MembershipTable([(label, f"heart-s2-mia--{label}") for label in MIA_VARIANTS]),
    ),
    "heart_dp_mlp": Report(
        "Utility of the overfitting MLP used as the membership positive control, without DP and "
        f"with sample-level DP-SGD, natural split, test AUC per site. {_BOOT} {_SPREAD}",
        SiteTable(
            "auc",
            [(f"epsilon {e}", f"heart-s2-mlp--eps-{e}") for e in ("inf", "8", "1")],
            seed_spread=True,
        ),
    ),
    "secure_overhead": Report(
        "Secure-aggregation overhead per client and round with 6 clients: serialised message "
        "size and wall-clock times on one shared CPU node (times are indicative; sizes are "
        "exact). CKKS: scale 2^40, coefficient modulus 60+40+60 bits, 128-bit security. "
        "Paillier: 2048-bit key, one value per ciphertext, encryption spread over 16 processes. "
        "SecAgg excludes the pairwise key agreement.",
        OverheadTable(),
    ),
    "heart_membership_encrypted": Report(
        "Membership inference (as above) against the overfitting MLP trained with CKKS-encrypted "
        "aggregation: encryption hides individual updates from the server, not what the final "
        "model reveals.",
        MembershipTable(
            [
                ("mlp-nodp (plaintext)", "heart-s2-mia--mlp-nodp"),
                ("mlp-ckks", "heart-s3-mia--mlp-ckks"),
                ("mlp-ckks-sample-eps8", "heart-s3-mia--mlp-ckks-sample-eps8"),
            ]
        ),
    ),
    "heart_dropout": Report(
        "Fed-Heart-Disease natural split, secure aggregation that tolerates clients dropping out: "
        "each client drops out with probability p per round after key sharing; rounds with fewer "
        "than t = 3 of 4 survivors abort and leave the model unchanged; survivors are averaged "
        f"with their sample weights. Test AUC per site. {_BOOT}",
        SiteTable(
            "auc",
            [("plaintext FedAvg", "heart-s1--fedavg")]
            + [(f"bonawitz, p = {p}", f"heart-s6-dropout--bonawitz-p{p}") for p in DROPOUTS]
            + [
                (f"threshold-ckks, p = {p}", f"heart-s6-dropout--threshold-ckks-p{p}")
                for p in ("0", "0.2")
            ],
        ),
    ),
    "heart_dp_distributed": Report(
        "Fed-Heart-Disease, client-level DP with distributed Skellam noise inside Bonawitz "
        "secure aggregation (the server need not be trusted) next to central DP-FedAvg (trusted "
        "server); clip 0.03, delta = 1e-5, 40 rounds. t4: noise calibrated for all 4 clients; "
        "t3: for any 3 survivors, so with all 4 present the noise variance is 4/3 of central DP; "
        f"t3, p = 0.1: with 10% dropouts. Test AUC per site. {_BOOT} {_SPREAD}",
        SiteTable(
            "auc",
            [
                (f"{label}, epsilon {e}", f"{run}-eps-{e}")
                for e in EPSILONS[1:]
                for label, run in (
                    ("central", "heart-s2-client-"),
                    ("distributed t4", "heart-s6-ddp--t4"),
                    ("distributed t3", "heart-s6-ddp--t3"),
                    ("distributed t3, p = 0.1", "heart-s6-ddp--t3-p0.1"),
                )
            ],
            seed_spread=True,
        ),
    ),
    "secure_scaling": Report(
        "Cost of dropout-tolerant secure aggregation for one round as the number of clients "
        "grows (t = n // 2 + 1; dropped: clients that leave after key sharing). Bytes: all "
        "protocol messages (keys, encrypted shares, inputs, unmasking shares or partial "
        "decryptions; not the model broadcast) divided by n. Client: masking or encryption plus "
        "partial decryption; server: unmasking, or adding and fusing. One shared CPU node; times "
        "are indicative. Bonawitz: X25519, ChaCha20, Shamir over GF(2^521 - 1), arithmetic mod "
        "2^64. Threshold CKKS: OpenFHE, ring dimension 16384, 128-bit security.",
        ScalingTable(),
    ),
    "heart_adaptive": Report(
        "Attacks crafted against robust aggregation: Fed-Heart-Disease pooled and split into 6 "
        "clients as in heart_robustness, attackers client0 (and client1). The attackers collude "
        "and see the honest updates of each round. alie: mu - z sigma of the honest updates "
        "(Baruch et al. 2019; their z is 0 for 1 of 6 attackers, i.e. no attack, so only z = 1 "
        "is run there; 0.43 for 2 of 6); ipm: -epsilon mu (Xie et al. 2019). FLAME: Nguyen et "
        "al. 2022 with lam = 0.001; clip-weakdp: norm clipping to 0.1 plus Gaussian noise 0.005 "
        "per coordinate (Sun et al. 2019; not tuned). Test AUC of the global model on the "
        f"pooled test set, 20 seeds. {_BOOT} {_GRID_SPREAD}",
        GridTable(
            "auc",
            "pooled",
            ADAPTIVE_ATTACKS,
            DEFENCES,
            "heart-s7-adaptive--{row}--{column}",
            seed_spread=True,
        ),
    ),
    "heart_defences_crude": Report(
        "The defences FLAME and weak-DP norm clipping against the crude attacks of "
        "heart_robustness (2 of 6 attackers), same settings as heart_adaptive, 20 seeds. "
        f"{_BOOT} {_GRID_SPREAD}",
        GridTable(
            "auc",
            "pooled",
            ["signflip-2", "scale-2", "labelflip-2"],
            ["clip-weakdp", "flame"],
            "heart-s7-crude--{row}--{column}",
            seed_spread=True,
        ),
    ),
    "heart_dp_robust": Report(
        "Sample-level DP-SGD (epsilon 1, settings of heart_dp_sample) combined with robust "
        "aggregation on the 6-client split; 2 of 6 attackers. DP noise widens the spread of "
        "honest updates, which ALIE scales with. Test AUC of the global model on the pooled test "
        f"set, 20 seeds. {_BOOT} {_GRID_SPREAD}",
        GridTable(
            "auc",
            "pooled",
            [f"{d}--{a}" for d in ("nodp", "eps1") for a in ("none", "signflip-2", "alie-2-z1")],
            ["fedavg", "median", "krum", "flame"],
            "heart-s7-dprobust--{row}--{column}",
            seed_spread=True,
        ),
    ),
    "heart_membership_audit": Report(
        "Proven epsilon next to the epsilon the LiRA attack demonstrates (Jagielski et al. "
        "2020): threshold chosen on half of the 2,960 attacked samples, bound computed on the "
        "other half with one-sided 95% Clopper-Pearson intervals. Heuristic, not a rigorous "
        "audit: samples of one model are not independent trials. The membership experiments "
        "behind it are those of heart_membership.",
        AuditTable(
            [(label, f"heart-s2-mia--{label}") for label in MIA_VARIANTS]
            + [
                ("mlp-ckks", "heart-s3-mia--mlp-ckks"),
                ("mlp-ckks-sample-eps8", "heart-s3-mia--mlp-ckks-sample-eps8"),
            ]
        ),
    ),
    "isic2019_inversion": Report(
        "Gradient inversion of a single-step client update on Fed-ISIC2019 (64 x 64 crops, "
        "small CNN at initialisation, labels known, 2,000 Adam iterations). DP settings are one"
        " DP-SGD step with clip norm 1 and noise multiplier sigma. PSNR (random image: about "
        "7-8 dB) and SSIM after matching reconstructions to originals; mean and std over 4 "
        "trials.",
        InversionTable(),
    ),
    "isic2019_backdoor_defences": Report(
        "Backdoor defences on the setting of isic2019_backdoor. FLAME: lam = 0.001; "
        "clip-weakdp: trained weights clipped to L2 10 (about an honest update) plus noise "
        "0.0025 per weight, not tuned. Batch-norm statistics are averaged without clipping; "
        "replace5 scales only the attacker's trained weights. Mean ± standard deviation over "
        "seeds.",
        BackdoorTable(
            [
                (attack, agg, f"isic2019-s7-backdoor--{attack}--{agg}")
                for attack in ("poison", "replace5")
                for agg in ("flame", "clip-weakdp")
            ]
        ),
    ),
    "isic2019_backdoor": Report(
        "Backdoor on Fed-ISIC2019: centre vidir_modern stamps a trigger patch on half of its "
        "training images and relabels them NV (benign nevus); replace5 also scales its update "
        "by 5. Attack success rate: share of triggered test images of other classes predicted "
        "NV. The control poisons nothing and measures how often the trigger alone yields NV. "
        "Mean ± standard deviation over seeds.",
        BackdoorTable(
            [
                (attack, agg, f"isic2019-backdoor--{attack}--{agg}")
                for attack in ("control", "poison", "replace5")
                for agg in ("fedavg", "median")
            ]
        ),
    ),
}
