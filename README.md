# federated-audit

Federated-learning papers and platforms often call their systems "privacy-preserving" and
"robust" without measuring either. `federated-audit` measures what each standard protection
actually buys on real multi-hospital medical data, and what it costs. The protections are
aggregation strategies, differential privacy and homomorphic encryption. On the natural hospital
splits of Fed-Heart-Disease and Fed-ISIC2019 it reports utility per site, empirical privacy
leakage under attack next to the formal guarantee, robustness to malicious clients, and measured
communication and compute overhead. Every number in this README is regenerated from saved run
records by one command.

## Main findings

- **Federation helps small hospitals, but not every hospital.** On Fed-Heart-Disease, FedAvg
  lifts Switzerland (30 training patients) from AUC 0.49 alone to 0.93. On Fed-ISIC2019, FedAvg
  with FLamby's settings is below what three of the six centres reach alone (site-macro balanced
  accuracy 0.630 vs 0.666 local, 0.705 pooled).
- **Pooled metrics mislead on natural splits.** Pooled AUC ranks patients across hospitals with
  different disease prevalence; it ranks local-only training above FedAvg on Heart although
  FedAvg is at least as good at every hospital. We report per-site and site-macro metrics.
- **The choice of optimisation method barely matters on Heart.** All ten aggregators are within
  0.01 site-macro AUC. Robust aggregators shift weight towards small sites and need about twice
  as many rounds to reach a target.
- **Robust aggregation stops crude attackers, not subtle ones.** Two sign-flipping clients out of
  six drive FedAvg to AUC 0.298; the coordinate-wise median keeps 0.793. But a backdoor from one
  ISIC centre out of six makes 82% of triggered lesions "benign" under FedAvg (control: 10%),
  and the median does not help (92%), while clean accuracy barely changes.
- **A formal ε and measured leakage are far apart.** Against an overfitting MLP, LiRA reaches
  AUC 0.729; sample-level DP-SGD at ε = 8 brings it to 0.507 (chance), although the ε = 8
  guarantee allows an almost perfect attack (AUC bound 0.9997). The logistic model shows no
  measurable leakage even without DP, and is also the more accurate model.
- **Client-level DP is expensive with four hospitals**: site-macro AUC falls from 0.839 to 0.714
  at ε = 1, because the noise is divided among only four clients and there is no amplification
  by sampling.
- **Encryption hides updates, not what the model reveals, and removes robustness.** CKKS-trained
  models match plaintext FedAvg to four decimals, and membership inference against them is
  unchanged (LiRA AUC 0.733 vs 0.729). Median and Krum cannot run on ciphertexts; client-side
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
# optional extras: flamby (dataset scripts), deploy (MQTT), flower, paillier (GPL-3.0)
export FEDERATED_AUDIT_HOME=/path/with/space   # datasets, run records, caches
```

Dependencies are pinned in `uv.lock`. Data, checkpoints and run records are written under
`FEDERATED_AUDIT_HOME` (default `~/.local/share/federated-audit`), never into the repository.

## Quick start: Fed-Heart-Disease on CPU (about 5 minutes on 8 cores)

```bash
uv run federated-audit prepare heart
for c in configs/heart/{fedavg,local,centralised}.yaml configs/heart/fedavg-loso-*.yaml \
         configs/heart/stage1/{methods-natural,methods-alpha,robustness}.yaml \
         configs/heart/stage2/{dp-sample,dp-client}.yaml configs/heart/stage3/secure.yaml; do
  uv run federated-audit run "$c" --jobs 8
done
uv run federated-audit report
```

This trains 129 runs (3 seeds each) and regenerates the Heart tables in `results/`; on our
machine the runs took 4 min 54 s and reproduced the committed tables byte for byte. On a
second machine with a different CPU, every table from the logistic model was again identical;
results for the 256-unit MLP (`heart_dp_mlp.md` and the MLP rows of the membership tables)
differ in the third decimal, from floating-point differences between CPUs.
Membership inference (`federated-audit membership configs/heart/stage2/membership.yaml`) trains
32 models per variant and takes longer. Fed-ISIC2019 needs a GPU:
`federated-audit prepare isic2019` downloads about 9.8 GB.

## Results

Intervals are 95% bootstrap intervals over test samples (resampled within each site), averaged
over 3 seeds. Full tables, with every site, are in `results/`.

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
FedBN 0.647 [0.60, 0.68]. FedBN recovers the centre FedAvg hurts most (MSK 0.441 → 0.580) but
not the overall gap to local training.

Backdoor on Fed-ISIC2019, one centre of six, attack success rate (share of triggered test images
of other classes predicted benign; one seed) ([`isic2019_backdoor.md`](results/isic2019_backdoor.md)):

| attack | FedAvg | median |
|---|---|---|
| none (trigger only, control) | 0.097 | 0.130 |
| poisoning half of one centre's images | 0.824 | 0.923 |
| poisoning plus model replacement (x5) | 0.999 | 0.984 |

### Differential privacy: utility and measured leakage

Fed-Heart-Disease. Utility is site-macro test AUC
([`heart_dp_sample.md`](results/heart_dp_sample.md), [`heart_dp_client.md`](results/heart_dp_client.md)).
Leakage is LiRA membership inference against the final model, with the largest AUC any attack
can reach under the guarantee ([`heart_membership.md`](results/heart_membership.md)).

| ε | sample-level DP-SGD, AUC | client-level DP-FedAvg, AUC | LiRA AUC, logistic (sample-level) | LiRA AUC, overfitting MLP (sample-level) | bound on attack AUC |
|---|---|---|---|---|---|
| ∞ | 0.839 | 0.839 | 0.512 | 0.729 | 1.000 |
| 8 | 0.838 | 0.837 | 0.497 | 0.507 | 1.000 |
| 4 | 0.839 | 0.818 | 0.497 | – | 0.982 |
| 2 | 0.838 | 0.763 | 0.499 | – | 0.882 |
| 1 | 0.831 | 0.714 | 0.500 | 0.497 | 0.733 |

What the guarantees cover: sample-level DP protects one patient's record (δ = 1/(10 n) per site,
RDP accounting over all local steps); the server need not be trusted. Client-level DP protects a
whole hospital's data (δ = 1e-5); the server must be trusted to add the noise. See
[`docs/threat_model.md`](docs/threat_model.md).

![Utility per hospital vs epsilon](results/figures/dp_utility.png)
![Membership leakage vs the DP bound](results/figures/membership.png)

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
uv run federated-audit run <config> [--jobs N]     # every grid variant and seed in the config
uv run federated-audit tune <config>               # validation-only tuning grids
uv run federated-audit membership <config>         # shadow models and membership attacks
uv run federated-audit he-bench                    # encryption overhead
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
- **Attacks are simple.** Our malicious clients are easy to detect, so robustness results are an
  upper bound; membership and inversion attacks are strong but specific attacks, not worst cases.
- **TenSEAL parameters are not audited**; the secure-aggregation and DP code makes simplifications
  listed in [`docs/threat_model.md`](docs/threat_model.md) and is not fit for deployment.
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
- Splits and preprocessing follow FLamby (Ogier du Terrail et al. 2022, MIT licence); the ISIC
  split file is fetched from FLamby at a pinned commit.
- Code: MIT licence (see `LICENSE`). Dependencies: PyTorch (Apache-2.0, BSD and others), TenSEAL
  (Apache-2.0) and Microsoft SEAL (MIT), Opacus (Apache-2.0), scikit-learn, SciPy, NumPy (BSD).
  python-paillier (GPL-3.0) is only installed with the optional `paillier` extra, for the
  overhead comparison.

This project was developed with the aid of AI coding tools, including Claude Opus 5.5 and local LLMs such as Kimi K3.
