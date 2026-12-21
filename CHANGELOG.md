# Changelog

## Unreleased

- Poisson client sampling (`participation`): each client joins each round independently with
  probability q. Client-level DP-FedAvg accounts with that rate, divides by the expected number
  of participants and releases noise in empty rounds.
- Fix: client-level DP with fixed-size sampling (`clients_per_round` < N) used the accountant's
  Poisson amplification bound, which does not hold for it, and divided by the actual number of
  participants; it is now refused. No committed result used it.
- Fix: client sampling was silently ignored under encryption; the combination is now refused.
- New results: `heart_dp_sampling`, `heart_dp_clients`.
- Ditto personalisation (`personalisation: ditto`, `ditto_lambda`).
- Fed-TCGA-BRCA: survival task (Cox partial likelihood, concordance index), FLamby's data and
  split; learning rates chosen on validation data, since FLamby's 0.1 made pooled training
  unstable.
- Fix: CPU runs using Adam created a CUDA context in every worker (PyTorch's graph-capture check)
  and failed when the GPU was full; CPU-only batches now hide the GPU from their workers.
- New results: `heart_ditto`, `tcga_brca`; Ditto added to `isic2019_baselines` (0.709 with
  λ = 0.1 and 0.703 with λ = 1, the two values validation could not separate; local-only
  training 0.666).
- `tune` refuses to start when its output table belongs to another experiment (the table is
  named after the config file, which is not unique across datasets).
- ISIC backdoor and backdoor-defence results now over three seeds, with the standard deviation.
  Seed 0 was the worst case for plain poisoning (FedAvg 0.824; with seeds 1 and 2 the mean is
  0.612), so two one-seed claims did not hold: weak-DP clipping does not lower plain poisoning,
  and FLAME's effect on it depends on the seed (0.24 to 0.79).

## 0.2.0 (2026-12-19)

Aggregation without a trusted server, attacks designed against robust aggregation, backdoor
defences, and corrections to earlier results.


- Secure aggregation that tolerates dropouts: the semi-honest protocol of Bonawitz et al.
  (X25519, ChaCha20, ChaCha20-Poly1305, Shamir t-of-n) as encryption scheme `bonawitz`, with
  per-round client dropouts (`dropout`, `threshold`).
- Client-level DP without a trusted server: distributed Skellam noise inside Bonawitz secure
  aggregation (`distributed_dp`), calibrated with the RDP bound of Agarwal et al. 2021.
- Threshold CKKS with OpenFHE (optional extra `threshold`): joint public key, partial
  decryptions fused by the server, recovery of dropped clients' key shares (up to threshold 5,
  an OpenFHE limitation documented by a test).
- `scaling-bench`: cost per client and on the server from 4 to 64 clients.
- New results: `heart_dropout`, `heart_dp_distributed`, `secure_scaling`.
- Correction: client-level DP-FedAvg and the DP-trained MLP now use 20 seeds. With 3 seeds the
  reported means were optimistic (site-macro AUC at ε = 1: 0.714 reported, 0.562 over 20
  seeds), because the bootstrap interval covers test sampling but not the DP noise, which varies
  strongly between seeds. Those tables now show the standard deviation over seeds.
- Dependencies: `cryptography`; OpenFHE (BSD-2-Clause) as an optional extra.
- Adaptive attacks: ALIE and IPM (`alie`, `ipm`), with colluding attackers who see the honest
  updates of the round.
- Defences: FLAME (`flame`) and norm bounding with weak DP (`norm_clip` with `noise_std`).
- Krum, norm clipping and FLAME measure updates on trained parameters only; batch-norm running
  statistics are averaged unclipped. On Fed-ISIC2019 the statistics made up almost all of an
  update's norm. No committed result changes (they use FedAvg and the median there).
- Empirical lower bound on ε from membership scores (`attacks/audit.py`), heuristic.
- New results: `heart_adaptive`, `heart_defences_crude`, `heart_dp_robust`,
  `heart_membership_audit`, `isic2019_backdoor_defences`.
- Fix: scaling attacks also scaled batch-norm running statistics, which could make averaged
  running variances negative; batch norm then produced NaN, and evaluation silently scored NaN
  outputs as class 0. One run (model replacement against weak-DP clipping) had collapsed this
  way. Scaling attacks now scale trained weights only, the server rejects updates implying
  negative running variances, and evaluation fails on non-finite outputs. The four ISIC
  model-replacement runs were rerun: FedAvg attack success 0.999 → 1.000 (balanced accuracy
  0.590 → 0.569), median 0.984 → 0.985 (0.626 → 0.630), FLAME unchanged, weak-DP clipping
  0.544 (0.611). Heart results are unaffected (no batch norm).
- Membership results regenerated on this machine: the non-DP MLP rows differ in the third
  decimal (LiRA AUC 0.729 → 0.734; with CKKS 0.733 → 0.730) from floating-point differences
  between machines; the same code at the earlier commit gives the new values here. DP rows are
  unchanged.

- Sample-level DP: the default δ is now 1/(10 n) per site instead of 1/n, so that a mechanism
  releasing one whole record no longer satisfies the guarantee. Sample-level DP and membership
  results regenerated; conclusions unchanged, bounds tighter (attack AUC bound at ε = 1:
  0.733 instead of 0.751).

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
