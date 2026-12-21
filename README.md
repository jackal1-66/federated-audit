# federated-audit

Federated-learning papers and platforms often call their systems "privacy-preserving" and
"robust" without measuring either. `federated-audit` measures what each standard protection
actually buys on real multi-hospital medical data, and what it costs. The protections are
aggregation strategies, differential privacy and homomorphic encryption. On the natural hospital
splits of Fed-Heart-Disease and Fed-ISIC2019 (and Fed-TCGA-BRCA for survival) it reports utility per site, empirical privacy
leakage under attack next to the formal guarantee, robustness to malicious clients, and measured
communication and compute overhead. Every number in this README is regenerated from saved run
records by one command.

## Main findings

- **Federation helps small hospitals, but not every hospital.** On Fed-Heart-Disease, FedAvg
  lifts Switzerland (30 training patients) from AUC 0.49 alone to 0.93. On Fed-ISIC2019, FedAvg
  with FLamby's settings is below what three of the six centres reach alone (site-macro balanced
  accuracy 0.630 vs 0.666 local, 0.705 pooled).
- **Personalisation pays off only where FedAvg hurts some sites.** On Fed-ISIC2019, where
  FedAvg (balanced accuracy 0.630) falls below local-only training (0.666), Ditto reaches
  0.703–0.709 for both values of λ that validation could not separate, level with pooled
  training (0.705), mostly by recovering the centre FedAvg hurts most (MSK 0.441 → 0.695). Where federation already helps everyone, Ditto lands between local-only
  training and FedAvg: Fed-Heart-Disease (site-macro AUC 0.792–0.839 against 0.839) and
  Fed-TCGA-BRCA, the survival task (C-index 0.810–0.820 against 0.836).
- **Pooled metrics mislead on natural splits.** Pooled AUC ranks patients across hospitals with
  different disease prevalence; it ranks local-only training above FedAvg on Heart although
  FedAvg is at least as good at every hospital. We report per-site and site-macro metrics.
- **The choice of optimisation method barely matters on Heart.** All ten aggregators are within
  0.01 site-macro AUC. Robust aggregators shift weight towards small sites and need about twice
  as many rounds to reach a target.
- **Robust aggregation stops crude attackers, not subtle ones.** Two sign-flipping clients out of
  six drive FedAvg to AUC 0.298; the coordinate-wise median keeps 0.793. But a backdoor from one
  ISIC centre out of six makes 61% of triggered lesions "benign" under FedAvg (control: 15%),
  and the median makes it worse (95%), while clean accuracy barely changes. FLAME stops model
  replacement (13%, the control level) but plain poisoning, which looks like honest training,
  only on some seeds (24% to 79%), and costs accuracy; norm clipping with weak DP halves model
  replacement (51% against 100%) but leaves plain poisoning where it was (60%). Three seeds.
- **Differential privacy gives attacks designed against robust rules room to hide.** ALIE
  (attackers send the honest mean minus z standard deviations) does nothing on Heart without DP:
  honest updates agree so closely that the shift is tiny (every rule 0.80–0.81 at z = 1). With
  sample-level DP at ε = 1 the honest updates become noisy, and the same attack drives the
  median to AUC 0.596, Krum to 0.524 and FLAME to 0.632, while plain FedAvg keeps 0.743
  (20 seeds, sd ≤ 0.03). The robust rules pick the attackers' update because it looks typical.
- **A formal ε and measured leakage are far apart.** Against an overfitting MLP, LiRA reaches
  AUC 0.734; sample-level DP-SGD at ε = 8 brings it to 0.507 (chance), although the ε = 8
  guarantee allows an almost perfect attack (AUC bound 0.9997). Turned into a heuristic lower
  bound on ε, the attack demonstrates ε ≥ 2.07 for the MLP without DP and nothing for any DP
  model. The logistic model shows no measurable leakage even without DP, and is also the more
  accurate model.
- **Client-level DP is expensive with four hospitals**: site-macro AUC falls from 0.840 to 0.792
  at ε = 8 and 0.562 at ε = 1 (mean of 20 seeds), because the noise is divided among only four
  clients. Its results vary strongly between seeds (standard deviation 0.15 at ε = 1), so we
  report 20 seeds and the spread. Sampling clients does not help at this scale: it lowers the
  noise multiplier, but the noise on the averaged update stays the same. More clients do: with
  Heart re-split into 30 clients, AUC at ε = 1 is 0.774 against 0.804 without DP.
- **The server need not be trusted, at a small price.** With distributed noise inside secure
  aggregation (Skellam shares, Bonawitz et al. protocol), client-level DP matches the
  trusted-server version within seed noise (0.788 vs 0.792 at ε = 8). Tolerating one dropout out
  of four costs 4/3 of the noise variance (0.779). Secure aggregation survives 30% random
  dropouts at a cost of 0.004 AUC.
- **Encryption hides updates, not what the model reveals, and removes robustness.** CKKS-trained
  models match plaintext FedAvg to four decimals, and membership inference against them is
  unchanged (LiRA AUC 0.730 vs 0.734). Median and Krum cannot run on ciphertexts; client-side
  clipping does not stop a client that skips it (AUC 0.650 vs 0.802 for the plaintext median).
- **CKKS costs about 14x the bytes of plaintext** for large models: 233 MB per client per round
  for EfficientNet-B0. Sharing only LoRA adapters cuts this to 9.9 MB. Paillier is impractical:
  67 s to encrypt and 203 s to decrypt a 5,121-parameter update.

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repository> && cd federated-audit
uv sync --extra cu126      # CUDA 12 GPU (kernels include sm_70, e.g. V100)
# or: uv sync --extra cpu  # CPU only
# optional extras: flamby (dataset scripts), deploy (MQTT), flower, threshold (OpenFHE),
# paillier (GPL-3.0)
export FEDERATED_AUDIT_HOME=/path/with/space   # datasets, run records, caches
```

Dependencies are pinned in `uv.lock`. Data, checkpoints and run records are written under
`FEDERATED_AUDIT_HOME` (default `~/.local/share/federated-audit`), never into the repository.

## Quick start: Fed-Heart-Disease on CPU (about 4 minutes on 8 cores)

```bash
uv run federated-audit prepare heart
for c in configs/heart/{fedavg,local,centralised}.yaml configs/heart/fedavg-loso-*.yaml \
         configs/heart/stage1/{methods-natural,methods-alpha,robustness}.yaml \
         configs/heart/stage2/{dp-sample,dp-client}.yaml configs/heart/stage3/secure.yaml \
         configs/heart/stage6/dp-distributed.yaml; do
  uv run federated-audit run "$c" --jobs 8
done
uv run federated-audit report
```

This trains 712 runs (3 seeds per setting; 20 for the DP settings whose results vary between
seeds) and regenerates the Heart tables in `results/`; on our machine the runs took 3 min 33 s
and reproduced the committed tables byte for byte. On a second machine with a different CPU,
every table from the logistic model was again identical; results for the 256-unit MLP (`heart_dp_mlp.md` and the MLP rows of the membership tables)
differ in the third decimal, from floating-point differences between CPUs.
Membership inference (`federated-audit membership configs/heart/stage2/membership.yaml`) trains
32 models per variant and takes longer. The attack experiments in `configs/heart/stage7/` run
1,560 more trainings (20 seeds each), about 2 minutes on 50 cores. Fed-ISIC2019 needs a GPU:
`federated-audit prepare isic2019` downloads about 9.8 GB.

## Results

Intervals are 95% bootstrap intervals over test samples (resampled within each site), averaged
over 3 seeds. Client-level DP and the DP-trained MLP use 20 seeds, because their noise makes
results vary between seeds far more than the interval shows; their tables also give the
standard deviation over seeds. Full tables, with every site, are in `results/`.

### Aggregation and robustness

Fed-Heart-Disease, test AUC. Natural split: hyper-parameters chosen on validation data
([`heart_methods_natural.md`](results/heart_methods_natural.md),
[`heart_methods_efficiency.md`](results/heart_methods_efficiency.md)). Attacks: pooled data
re-split into 6 clients, attackers send −4× their update
([`heart_robustness.md`](results/heart_robustness.md)).

| method | site-macro AUC, natural split | rounds to AUC 0.83 | 1 sign-flipper of 6 | 2 sign-flippers of 6 |
|---|---|---|---|---|
| FedAvg | 0.839 [0.75, 0.90] | 15.5 | 0.650 [0.61, 0.69] | 0.298 [0.25, 0.35] |
| FedProx | 0.839 [0.75, 0.90] | 15.5 | – | – |
| SCAFFOLD | 0.839 [0.75, 0.90] | 15.0 (1.75x bytes) | – | – |
| FedAdam | 0.842 [0.75, 0.90] | 19.3 | – | – |
| median | 0.829 [0.74, 0.89] | 28.0 | 0.802 [0.75, 0.85] | 0.793 [0.74, 0.84] |
| Krum | 0.838 [0.74, 0.89] | 22.7 | 0.793 [0.74, 0.84] | 0.799 [0.75, 0.85] |
| norm clipping | 0.839 [0.75, 0.90] | 15.5 | 0.776 [0.73, 0.82] | 0.731 [0.68, 0.78] |

Fed-ISIC2019, test balanced accuracy, site-macro ([`isic2019_baselines.md`](results/isic2019_baselines.md)):
local only 0.666 [0.64, 0.72], centralised 0.705 [0.67, 0.73], FedAvg 0.630 [0.59, 0.67],
FedBN 0.647 [0.60, 0.68], Ditto 0.709 [0.66, 0.75] with λ = 0.1 and 0.703 [0.66, 0.74] with
λ = 1. Validation could not separate the two λ (0.679 and 0.682;
[`tuning_tune-ditto-isic.md`](results/tuning_tune-ditto-isic.md)), so both are shown. FedBN
recovers part of the centre FedAvg hurts most (MSK 0.441 → 0.580) but not the overall gap to
local training; Ditto recovers more (MSK 0.695 at either λ). With λ = 0.1 it loses on BCN, the
largest centre (0.630 against 0.672 for FedAvg); the stronger pull of λ = 1 avoids that (0.668).

Backdoor on Fed-ISIC2019, one centre of six, attack success rate (share of triggered test images
of other classes predicted benign; mean over three seeds)
([`isic2019_backdoor.md`](results/isic2019_backdoor.md)):

| attack | FedAvg | median | FLAME | clip + weak DP |
|---|---|---|---|---|
| none (trigger only, control) | 0.145 | 0.143 | – | – |
| poisoning half of one centre's images | 0.612 | 0.947 | 0.436 | 0.595 |
| poisoning plus model replacement (x5) | 0.996 | 0.970 | 0.128 | 0.513 |

FLAME and weak DP from [`isic2019_backdoor_defences.md`](results/isic2019_backdoor_defences.md).
Plain poisoning varies a lot between seeds: 0.48 to 0.82 under FedAvg, 0.24 to 0.79 under
FLAME. FLAME stops model replacement (0.128, the control level) but stops plain poisoning,
which looks like honest training, only on some seeds, and it costs clean accuracy (site-macro
balanced accuracy 0.549 against 0.637 for FedAvg under the same attack). Clipping with weak DP
halves model replacement (0.513) at no cost in accuracy but does not change plain poisoning.
The median makes plain poisoning more reliable (0.947, sd 0.024). Untuned defence settings.

### Personalisation and a survival task

Ditto (Li et al. 2021) keeps a personal model on each client, pulled towards the global model
with weight λ; the shared model is exactly FedAvg's
([`heart_ditto.md`](results/heart_ditto.md), [`tcga_brca.md`](results/tcga_brca.md)).
Fed-TCGA-BRCA is breast-cancer survival in 6 regions with a linear Cox model, scored by the
concordance index (C-index). Learning rates were chosen on validation data; FLamby's 0.1 made
pooled training unstable (C-index 0.69, seed sd 0.12, against 0.85 at 0.001).

| method | Heart, natural split (site-macro AUC) | Heart, label skew α = 0.1 | TCGA-BRCA (site-macro C-index, 20 seeds) |
|---|---|---|---|
| local only | 0.710 | 0.897 | 0.748 |
| FedAvg | 0.839 | 0.932 | 0.836 |
| Ditto, λ = 0.1 | 0.792 | 0.900 | 0.820 |
| Ditto, λ = 1 | 0.839 | 0.921 | 0.810 |
| centralised | – | – | 0.825 |

On these datasets federation helps every site, so pulling towards the local data only gives
up some of that help. On Fed-ISIC2019, where it does not, Ditto is the best method (see the
ISIC baselines above). Validation data could not separate the values of λ on Heart. TCGA's
Europe and Canada test sets hold 2 and 1 deaths, so their per-region values mean little.

### Attacks designed against robust aggregation

Fed-Heart-Disease re-split into 6 clients as above, 2 colluding attackers who see the honest
updates of each round; pooled test AUC, 20 seeds
([`heart_adaptive.md`](results/heart_adaptive.md),
[`heart_defences_crude.md`](results/heart_defences_crude.md),
[`heart_dp_robust.md`](results/heart_dp_robust.md)). ALIE (Baruch et al. 2019) sends μ − zσ of
the honest updates; IPM (Xie et al. 2019) sends −ε·μ. FLAME (Nguyen et al. 2022) clusters
updates by angle, clips to the median norm and adds noise; clip + weak DP is norm bounding with
small noise (Sun et al. 2019).

| attack (2 of 6) | FedAvg | median | trimmed mean | Krum | Multi-Krum | clip | clip + weak DP | FLAME |
|---|---|---|---|---|---|---|---|---|
| none | 0.804 | 0.806 | 0.805 | 0.796 | 0.798 | 0.804 | 0.804 | 0.798 |
| ALIE, z = 1 | 0.807 | 0.807 | 0.807 | 0.802 | 0.806 | 0.807 | 0.806 | 0.809 |
| IPM, ε = 0.5 | 0.795 | 0.799 | 0.793 | 0.774 | 0.749 | 0.795 | 0.794 | 0.776 |
| IPM, ε = 4 | 0.225 | 0.795 | 0.240 | 0.798 | 0.802 | 0.658 | 0.652 | 0.803 |
| sign flip (−4x) | 0.345 | 0.797 | – | 0.798 | – | – | 0.742 | 0.803 |
| ALIE z = 1, with DP-SGD at ε = 1 | 0.743 | 0.596 | – | 0.524 | – | – | – | 0.632 |

With 4–6 clients the honest updates of the logistic model point in almost the same direction,
which leaves ALIE no room: its paper value of z is 0 for one attacker of six and 0.43 for two,
and z = 1 still changes nothing. DP noise provides the room. Without DP the median holds
against every attack here (0.795 or more); FLAME too, except for a small loss under IPM with
ε = 0.5 (0.776), which also hurts Krum and Multi-Krum: the attackers' small, shared update looks
central. Without attack, DP-SGD at ε = 1 costs FedAvg 0.008 AUC; with ALIE the robust rules
lose 0.2–0.3. The sign-flip row uses 20 seeds; the 3-seed table above gives FedAvg 0.298.

### Differential privacy: utility and measured leakage

Fed-Heart-Disease. Utility is site-macro test AUC
([`heart_dp_sample.md`](results/heart_dp_sample.md), [`heart_dp_client.md`](results/heart_dp_client.md)).
Leakage is LiRA membership inference against the final model, with the largest AUC any attack
can reach under the guarantee ([`heart_membership.md`](results/heart_membership.md)).

| ε | sample-level DP-SGD, AUC | client-level DP-FedAvg, AUC | LiRA AUC, logistic (sample-level) | LiRA AUC, overfitting MLP (sample-level) | bound on attack AUC |
|---|---|---|---|---|---|
| ∞ | 0.839 | 0.840 | 0.512 | 0.734 | 1.000 |
| 8 | 0.838 | 0.792 (sd 0.04) | 0.497 | 0.507 | 1.000 |
| 4 | 0.839 | 0.728 (sd 0.09) | 0.497 | – | 0.982 |
| 2 | 0.838 | 0.625 (sd 0.14) | 0.499 | – | 0.882 |
| 1 | 0.831 | 0.562 (sd 0.15) | 0.500 | 0.497 | 0.733 |

Client sampling and the number of clients ([`heart_dp_sampling.md`](results/heart_dp_sampling.md),
[`heart_dp_clients.md`](results/heart_dp_clients.md)); AUC at ε = 1, 20 seeds:

| setting | q = 1, 40 rounds | q < 1, 40 rounds | q < 1, same expected participations |
|---|---|---|---|
| 4 hospitals (site-macro; q = 0.5, 80 rounds) | 0.562 | 0.566 | 0.548 |
| 20 clients (pooled; q = 0.2, 200 rounds) | 0.763 | 0.757 | 0.702 |
| 30 clients (pooled; q = 0.2, 200 rounds) | 0.774 | 0.772 | 0.736 |

With 4, 10, 20 and 30 clients (q = 1) the AUC at ε = 1 is 0.591, 0.700, 0.763 and 0.774; without
DP 0.804. Sampling lowers the noise multiplier z, but the noisy sum is divided by the expected
number of participants qN, so the noise on the averaged update, zC/(qN), stays about the same.

What the guarantees cover: sample-level DP protects one patient's record (δ = 1/(10 n) per site,
RDP accounting over all local steps); the server need not be trusted. Client-level DP protects a
whole hospital's data (δ = 1e-5); the server must be trusted to add the noise. See
[`docs/threat_model.md`](docs/threat_model.md).

An empirical lower bound on ε (Jagielski et al. 2020) turns the attack's measured TPR and FPR
into the smallest ε consistent with them; it is heuristic here because the samples of one model
are not independent trials ([`heart_membership_audit.md`](results/heart_membership_audit.md)).
LiRA demonstrates ε ≥ 2.07 for the MLP without DP (2.04 with CKKS) and 0 for every DP model and
for the logistic model.

![Utility per hospital vs epsilon](results/figures/dp_utility.png)
![Membership leakage vs the DP bound](results/figures/membership.png)

### Secure aggregation without a trusted server

Three mechanisms remove trust from the server
([`heart_dropout.md`](results/heart_dropout.md),
[`heart_dp_distributed.md`](results/heart_dp_distributed.md),
[`secure_scaling.md`](results/secure_scaling.md)):

- **Bonawitz et al. secure aggregation** with t-of-n recovery of clients that drop out after
  sharing keys. On Heart with t = 3 of 4, random dropouts of 10%, 20% and 30% per client and
  round give site-macro AUC 0.839, 0.837 and 0.835 (no dropouts: 0.839, identical to plaintext
  FedAvg); rounds with fewer than 3 survivors abort.
- **Distributed client-level DP**: every client adds a Skellam noise share inside secure
  aggregation, so the server sees only the noisy sum.
- **Threshold CKKS** (OpenFHE): no single client can decrypt, and t clients can stand in for a
  dropped one. It gives the same models as Bonawitz under the same dropouts, but costs about
  2 MB per client per round even for a 5,000-parameter model.

| ε | central DP-FedAvg (trusted server) | distributed, calibrated for 4 of 4 | distributed, any 3 of 4 | distributed, 3 of 4, 10% dropouts |
|---|---|---|---|---|
| 8 | 0.792 | 0.788 | 0.779 | 0.770 |
| 4 | 0.728 | 0.709 | 0.694 | 0.687 |
| 2 | 0.625 | 0.629 | 0.580 | 0.611 |
| 1 | 0.562 | 0.589 | 0.559 | 0.547 |

Site-macro AUC, mean of 20 seeds (standard deviation 0.04 to 0.17). Bonawitz costs about
44 kB per client per round for the Heart MLP and 1.4 MB for EfficientNet-B0 LoRA adapters
(171,008 values); with 64 clients and 6 dropouts the server needs 0.4 s for the adapters.

### Gradient inversion of client updates

One client takes a single SGD step on a batch of Fed-ISIC2019 images (64 x 64) and the server
sees the update; the attacker knows the labels and inverts the gradient
([`isic2019_inversion.md`](results/isic2019_inversion.md)). PSNR of a random image is about
7-8 dB.

| batch size | no DP | clipping only (C = 1) | DP-SGD step, σ = 0.1 (ε ≈ 96) |
|---|---|---|---|
| 1 | 26.9 dB, SSIM 0.60 | 26.0 dB, SSIM 0.55 | 9.3 dB, SSIM 0.01 |
| 4 | 12.2 dB, SSIM 0.13 | 12.1 dB, SSIM 0.13 | 7.6 dB, SSIM 0.01 |
| 16 | 12.1 dB, SSIM 0.05 | 12.2 dB, SSIM 0.06 | 7.5 dB, SSIM 0.01 |

A single-image update leaks the image; clipping alone does nothing against this attack (the
attack matches the gradient's direction, which clipping preserves). Noise with σ = 0.1 already
destroys the reconstruction, although for a single step it corresponds to ε ≈ 96 (δ = 1e-5),
which is no meaningful formal guarantee: this attack is weaker than the worst case DP
protects against, and a stronger attack could do better. Larger batches defeat this attack
configuration, which is not a guarantee either.

![Gradient inversion examples](results/figures/inversion_grid.png)

### Encryption and secure aggregation: overhead

Per client per round, 6 clients ([`secure_overhead.md`](results/secure_overhead.md)). CKKS:
N = 8192, scale 2^40, 128-bit parameters. Times are on a shared CPU node and indicative; sizes
are exact serialised message sizes.

| model | values | plaintext | SecAgg | CKKS | CKKS encrypt / aggregate / decrypt | Paillier |
|---|---|---|---|---|---|---|
| MLP (Heart) | 5,121 | 20.6 kB | 20.6 kB | 470 kB | 0.01 / 0.01 / 0.003 s | 2.6 MB, 67 s / 1.2 s / 203 s |
| small CNN (64 px) | 187,400 | 750 kB | 750 kB | 10.8 MB | 0.25 / 0.15 / 0.07 s | – |
| EfficientNet-B0, all | 4,059,812 | 16.2 MB | 16.2 MB | 233 MB | 5.8 / 4.1 / 1.8 s | – |
| EfficientNet-B0, head only | 10,248 | 41 kB | 41 kB | 705 kB | 0.02 / 0.01 / 0.005 s | – |
| EfficientNet-B0, LoRA r = 4 | 171,008 | 684 kB | 684 kB | 9.9 MB | 0.23 / 0.14 / 0.07 s | – |

![Communication cost of secure aggregation](results/figures/overhead.png)

## Deployment over MQTT

`deploy/` runs the same protocol as separate processes or Docker containers (a server, one
client per hospital and an Eclipse Mosquitto broker) with TLS 1.3, mutual certificate
authentication from our own CA, per-client topic ACLs, outbound-only clients, chunked messages
with integrity hashes, and emulated network delay and bandwidth. On one host with 25 ms emulated
delay, 40 rounds of Fed-Heart-Disease took 11.5 s, and the final model was **identical** to the
simulated run of the same configuration. `deploy/demo_rotation.sh` demonstrates certificate
revocation and rotation against a live broker. `federated-audit flower` runs the same
aggregators as Flower strategies: with our aggregator the result is identical to our simulation;
Flower's own FedAvg agrees to 1.2e-7. See [`docs/deployment.md`](docs/deployment.md).

## Reproducing everything

```bash
uv run federated-audit prepare tcga_brca           # copies FLamby's table (needs the flamby extra)
uv run federated-audit run <config> [--jobs N]     # every grid variant and seed in the config
uv run federated-audit tune <config>               # validation-only tuning grids
uv run federated-audit membership <config>         # shadow models and membership attacks
uv run federated-audit he-bench                    # encryption overhead
uv run federated-audit scaling-bench               # dropout-tolerant secure aggregation vs clients
uv run federated-audit inversion                   # gradient inversion on ISIC updates
uv run federated-audit serve | join <config>       # deployment over MQTT (see docs/deployment.md)
uv run federated-audit flower <config>             # the same aggregators inside Flower
uv run federated-audit report                      # all tables and figures from run records
```

Configs are in `configs/`; each states where its hyper-parameters came from.

## Limitations

- **One machine.** Experiments run in one process; the MQTT deployment runs in separate
  containers but on a single host, with emulated rather than real network conditions.
  Communication is measured in bytes, not in real network time.
- **Few sites.** Four and six hospitals limit what robust aggregation and client-level DP can do,
  and make per-site intervals wide (Switzerland has 16 test patients).
- **Public research datasets**, not a clinical deployment. Results do not transfer automatically
  to other hospitals, tasks or models.
- **Attacks are specific.** Besides crude attacks we run two adaptive ones (ALIE, IPM), but
  stronger optimisation-based attacks exist, so robustness results remain an upper bound.
  Membership and inversion attacks are strong but specific attacks, not worst cases, and the
  empirical ε is a heuristic lower bound, not an audit.
- **TenSEAL and OpenFHE parameters are not audited**; secure aggregation assumes a semi-honest
  server, distributed DP assumes honest clients, and the code makes further simplifications
  listed in [`docs/threat_model.md`](docs/threat_model.md). It is not fit for deployment.
- Hyper-parameters for label-skew experiments were tuned on the natural split only.

## Extending

See [`docs/architecture.md`](docs/architecture.md) for the design and how to add a dataset,
model, aggregator or attack, and [`CONTRIBUTING.md`](CONTRIBUTING.md) for the checks.

## Data and licences

- **Fed-Heart-Disease**: UCI Heart Disease, CC BY 4.0. Janosi, A., Steinbrunn, W., Pfisterer,
  M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C52P4X
- **Fed-ISIC2019**: ISIC 2019 training data, CC BY-NC 4.0 (non-commercial use only).
  BCN_20000 Dataset: (c) Department of Dermatology, Hospital Clínic de Barcelona.
  HAM10000 Dataset: (c) by ViDIR Group, Department of Dermatology, Medical University of Vienna;
  https://doi.org/10.1038/sdata.2018.161.
  MSK Dataset: (c) Anonymous; https://arxiv.org/abs/1710.05006; https://arxiv.org/abs/1902.03368.
  Images shown in `results/figures/` are derived from this data under the same licence.
- **Fed-TCGA-BRCA**: clinical data of The Cancer Genome Atlas breast-cancer cohort, open access
  through the NCI Genomic Data Commons under the NIH GDC data use policies (no attempt to
  re-identify patients). The results shown here are in whole or part based upon data generated
  by the TCGA Research Network: https://www.cancer.gov/tcga. FLamby's preprocessed table is
  copied from the installed FLamby package.
- Splits and preprocessing follow FLamby (Ogier du Terrail et al. 2022, MIT licence); the ISIC
  split file is fetched from FLamby at a pinned commit.
- Code: MIT licence (see `LICENSE`). Dependencies: PyTorch (Apache-2.0, BSD and others), TenSEAL
  (Apache-2.0) and Microsoft SEAL (MIT), Opacus (Apache-2.0), cryptography (Apache-2.0 or BSD),
  scikit-learn, SciPy, NumPy (BSD); OpenFHE (BSD-2-Clause) with the optional `threshold` extra.
  python-paillier (GPL-3.0) is only installed with the optional `paillier` extra, for the
  overhead comparison.

This project was developed with the aid of AI coding tools, including Claude Opus 5.5 and local LLMs such as Kimi K3.
