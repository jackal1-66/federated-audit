# Changelog

## 0.1.0

First release.

- Datasets: Fed-Heart-Disease and Fed-ISIC2019 with FLamby's splits (per-site counts tested);
  preparation from the current ISIC archive location; Dirichlet label-skew re-splitting;
  a synthetic dataset for tests.
- Engine: in-process simulation with a validated, non-pickle wire format and exact byte
  counts; deterministic seeding; local-only, centralised and federated modes;
  leave-one-site-out evaluation.
- Aggregation: FedAvg, FedProx, SCAFFOLD (options I and II), FedAdagrad/FedAdam/FedYogi, FedBN,
  coordinate-wise median, trimmed mean, Krum/Multi-Krum, norm clipping.
- Attacks: label flipping, sign-flipped and scaled updates, trigger-patch backdoor, membership
  inference (loss threshold, LiRA-lite), gradient inversion.
- Privacy: DP-SGD with per-sample gradients, client-level DP-FedAvg, RDP accounting.
- Encryption: CKKS aggregation (TenSEAL) with a public server context, pairwise-mask secure
  aggregation, Paillier for comparison; overhead benchmark.
- Reporting: tables and figures regenerated from run records with bootstrap intervals.
