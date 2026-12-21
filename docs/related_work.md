# Related work

This page summarises the work `federated-audit` builds on: what each paper proposes, what it
measures, and where this project differs. The common thread: most of these papers establish a
mechanism and either a formal guarantee or utility on a benchmark. Few measure, on the same
real multi-site data, what the mechanism buys against an actual attack and what it costs.
That combined measurement is what this project provides.

## Federated optimisation

**McMahan et al. 2017, "Communication-Efficient Learning of Deep Networks from Decentralized
Data" (AISTATS). FedAvg.** Clients run several epochs of local SGD. The server averages the
resulting models, weighted by local sample count. Measured: communication rounds to reach a
target accuracy on MNIST, CIFAR-10 and Shakespeare, under IID and pathological non-IID
partitions. *Difference:* the non-IID splits there are synthetic. We measure on natural hospital
splits, report per-site metrics rather than only the pooled metric, and count bytes rather than
rounds.

**Li et al. 2020, "Federated Optimization in Heterogeneous Networks" (MLSys). FedProx.** Adds a
proximal term (μ/2)‖w − w_t‖² to each client objective. This limits client drift and allows
variable amounts of local work. It gives convergence guarantees under a bounded-dissimilarity
assumption. Measured: training loss and accuracy on synthetic and LEAF datasets with system
heterogeneity. *Difference:* we treat μ as a tuned hyper-parameter, chosen on validation splits
only, and report whether it helps on the worst site, not only on average.

**Karimireddy et al. 2020, "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning"
(ICML).** Client and server control variates estimate the gap between each client's gradient
and the global gradient, and correct every local step. The paper proves convergence independent
of data heterogeneity. It gives two control-variate update options: option I recomputes a
full local gradient, option II reuses the local trajectory. Measured: rounds to target on EMNIST
with controlled similarity. *Difference:* we implement both options, test that SCAFFOLD with zero
control variates reduces to FedAvg, and account for the doubled upload (model plus control
variate) in the byte counts.

**Reddi et al. 2021, "Adaptive Federated Optimization" (ICLR). FedOpt.** Treats the averaged
client update as a pseudo-gradient and applies a server optimiser to it (FedAdagrad, FedAdam,
FedYogi). Measured: accuracy on CIFAR, EMNIST, Shakespeare and Stack Overflow, with extensive
learning-rate grids. *Difference:* we test the reduction to scaled FedAvg as a unit property,
and report server-optimiser gains on a small number of large, heterogeneous clients (hospitals)
rather than many small ones.

**Li et al. 2021, "FedBN: Federated Learning on Non-IID Features via Local Batch
Normalization" (ICLR).** Keeps BatchNorm parameters and statistics local and averages everything
else. The paper targets feature shift (different scanners or acquisition). Measured: accuracy on
digit datasets, Office-Caltech, DomainNet and a medical (ABIDE) benchmark. *Difference:* we apply
it to Fed-ISIC2019, where the centres differ in dermoscopy equipment. We also note that
per-client BN parameters complicate encrypted aggregation and the client-level DP unit.

**Li et al. 2021, "Ditto: Fair and Robust Federated Learning Through Personalization" (ICML).**
Each client trains a personal model with a proximal pull (λ/2)‖v − w‖² towards the global model,
which is trained as usual. It argues personalisation improves fairness and robustness at once.
Measured: accuracy and its spread across devices on FEMNIST, CelebA and others, under attacks.
*Difference:* we test it on hospitals where federation helps every site (Heart, TCGA-BRCA) and
on Fed-ISIC2019, where local training beats FedAvg for half the centres. There, and only
there, it beats both (balanced accuracy 0.703–0.709 for two values of λ, against 0.666 local
and 0.630 FedAvg).

## Byzantine-robust aggregation

**Blanchard et al. 2017, "Machine Learning with Adversaries: Byzantine Tolerant Gradient
Descent" (NeurIPS). Krum.** Selects the update with the smallest sum of squared distances to
its n − f − 2 nearest neighbours. Multi-Krum averages the m best-scoring updates. It proves
(α, f)-Byzantine resilience when 2f + 2 < n. Measured: convergence on MNIST and spambase under
Gaussian and omniscient attacks. *Difference:* with 4–6 hospitals, Krum's condition allows at most
f = 1 (n = 6) or f = 0 (n = 4). We measure what this means in practice, and what robustness costs
in utility when nobody attacks and the honest clients are themselves non-IID.

**Yin et al. 2018, "Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates"
(ICML). Coordinate-wise median and trimmed mean.** Proves order-optimal statistical error
rates for both estimators under a bounded fraction of Byzantine machines. Measured: test
accuracy under label-flipping-style attacks on MNIST. *Difference:* the rates assume i.i.d.
honest data. Natural hospital splits break that assumption, so a robust aggregator may discard
an honest but unusual site. We measure that per site.

**Baruch et al. 2019, "A Little Is Enough: Circumventing Defenses For Distributed Learning"
(NeurIPS). ALIE.** Colluding attackers send the honest mean minus z standard deviations per
coordinate, with z chosen so that the attack stays within the range robust rules accept.
Measured: accuracy loss and backdoors against Krum, Bulyan and trimmed mean with 50 workers.
*Difference:* with 6 clients the paper's z is 0 or 0.43; we find the attack harmless without
DP and damaging once DP noise widens the honest spread.

**Xie et al. 2019, "Fall of Empires: Breaking Byzantine-tolerant SGD by Inner Product
Manipulation" (UAI). IPM.** Attackers send −ε times the honest mean, making the aggregate's
inner product with the true gradient negative. *Difference:* we compare small and large ε
against eight rules on natural medical data.

**Sun et al. 2019, "Can You Really Backdoor Federated Learning?" (arXiv).** Norm bounding of
updates plus small Gaussian noise ("weak DP") mitigates backdoors from a minority of clients.
*Difference:* we test it next to FLAME on Fed-ISIC2019 with a real lesion classifier.

**Nguyen et al. 2022, "FLAME: Taming Backdoors in Federated Learning" (USENIX Security).**
Cosine-distance HDBSCAN clustering, clipping to the median norm, and noise scaled to that norm.
Measured: backdoor success and accuracy on image, text and IoT tasks. *Difference:* we run it
on 6 clients, where the minimum cluster size n/2 + 1 is 4, and with batch-norm statistics kept
out of the geometry.

## Differential privacy

**Abadi et al. 2016, "Deep Learning with Differential Privacy" (CCS). DP-SGD.** Per-example
gradient clipping to norm C, Gaussian noise with standard deviation σC added to the summed
batch gradient, and the moments accountant for composition under subsampling. Measured: MNIST
and CIFAR-10 accuracy at given (ε, δ). *Difference:* we re-implement DP-SGD and test it against
Opacus. We also report empirical membership-inference success next to ε rather than ε alone.

**McMahan et al. 2018, "Learning Differentially Private Recurrent Language Models" (ICLR).
DP-FedAvg.** Client-level DP: clip each client's update, add Gaussian noise to the sum at the
server, and account over client sampling. The privacy unit is a user's entire data. Measured:
next-word prediction accuracy with millions of users. *Difference:* with 4–6 hospitals the noise is
spread over very few contributions. We measure how badly utility degrades in that regime, that
Poisson client sampling does not help there (the noise on the averaged update stays the same),
and how utility recovers as the number of clients grows; we state precisely which neighbouring
relation the guarantee covers.

**Mironov 2017, "Rényi Differential Privacy" (CSF).** Defines (α, ε)-RDP, its additive
composition, and its conversion to (ε, δ)-DP. It is the basis of the accountants in Opacus and
`dp_accounting`. *Difference:* this paper provides theory rather than measurements. We use an
RDP accountant from a maintained library rather than our own, and cross-check one value against
the published DP-SGD tables.

## Cryptographic aggregation

**Bonawitz et al. 2017, "Practical Secure Aggregation for Privacy-Preserving Machine Learning"
(CCS).** Pairwise masks derived from key agreement cancel in the sum. Shamir secret sharing of
seeds recovers the masks of clients that drop out. It is secure against a server that colludes
with fewer than a threshold of clients. Measured: computation and communication cost per user
and per server, for hundreds of users and vectors of up to 10^5 entries. *Difference:* we
implement both the masking core and the full semi-honest protocol (X25519, ChaCha20, Shamir
recovery of dropped clients), not the signatures of the active-adversary version. We test
cancellation, recovery, the uniformity of a single masked update and that survivors never
reveal both secrets of a client, train with random dropouts, and measure the cost from 4 to 64
clients next to CKKS.

**Agarwal, Kairouz & Liu 2021, "The Skellam Mechanism for Differentially Private Federated
Learning" (NeurIPS).** Integer Skellam noise is closed under summation, so clients can add
shares inside secure aggregation and the sum carries the full noise; Corollary 3.6 bounds its
Rényi DP within 1 + O(1/μ) of the Gaussian. Measured: utility on federated EMNIST and
Stack Overflow under distributed DP. *Difference:* we use their RDP bound and conditional
rounding (from Kairouz et al. 2021, "The Distributed Discrete Gaussian Mechanism for Federated
Learning with Secure Aggregation", ICML), calibrate the shares for a dropout threshold, and
compare the result with central DP-FedAvg on the same hospitals and seeds.

**Mouchet et al. 2021, "Multiparty Homomorphic Encryption from Ring-Learning-with-Errors"
(PETS).** Threshold and multiparty variants of BFV and CKKS: a joint public key from key
shares, and collective decryption from partial decryptions. *Difference:* we use OpenFHE's
implementation with Shamir-shared key shares for dropout recovery, and found that recovery
gives wrong keys above threshold 5 in OpenFHE 1.6.1.

**Cheon et al. 2017, "Homomorphic Encryption for Arithmetic of Approximate Numbers"
(ASIACRYPT). CKKS.** RLWE-based scheme in which the encryption noise is part of the
approximation error. It supports SIMD packing of N/2 complex slots and rescaling to control
scale growth. *Difference:* we use CKKS only for additions and plaintext scalar multiplication
(weighted sums). We measure the approximation error against plaintext aggregation every round.

**Benaissa et al. 2021, "TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic
Encryption" (ICLR workshop on distributed and private ML).** Python tensor API over Microsoft
SEAL (BFV and CKKS), with serialisation and public-context sharing. Measured: encrypted
inference latency and ciphertext sizes. *Difference:* we use TenSEAL as the CKKS implementation
and measure end-to-end aggregation overhead per model size, including parameter-efficient
variants (head only, LoRA).

**Li & Micciancio 2021, "On the Security of Homomorphic Encryption on Approximate Numbers"
(EUROCRYPT).** The paper shows passive key-recovery attacks against CKKS implementations
(HEAAN, SEAL, HElib, PALISADE) once decryption results are revealed to the adversary. It
introduces the IND-CPA^D notion to capture this setting. *Consequence for this project:* in FL,
decrypted aggregates are shared by design, so CKKS's IND-CPA security alone does not cover the
deployment. `docs/threat_model.md` discusses what this implies for key handling.

## Privacy attacks

**Carlini et al. 2022, "Membership Inference Attacks From First Principles" (IEEE S&P).
LiRA.** Trains shadow models with and without each target example. It fits Gaussians to the
target's logit-scaled confidence under both hypotheses and runs a likelihood-ratio test. It
argues for reporting TPR at low FPR instead of average accuracy or AUC. *Difference:* we run a
reduced version (LiRA-lite, few shadow models) on a small tabular dataset. We report it next
to ε and next to the bound that ε implies on the attack's ROC curve.

**Geiping et al. 2020, "Inverting Gradients — How easy is it to break privacy in federated
learning?" (NeurIPS).** Reconstructs training images from a shared gradient by optimising a
dummy input to match the gradient's direction (cosine loss), with a total-variation prior.
Shows recovery from multi-step updates and from batches. Measured: PSNR on ImageNet and
CIFAR. *Difference:* we attack real client updates from Fed-ISIC2019 at batch sizes 1, 4 and 16,
with and without DP, and report SSIM/PSNR.

**Jagielski et al. 2020, "Auditing Differentially Private Machine Learning: How Private is
Private SGD?" (NeurIPS).** Converts an attack's TPR and FPR, with Clopper–Pearson bounds, into
a lower bound on ε. Nasr et al. 2021 (IEEE S&P) show such bounds become tight with worst-case
adversaries. Steinke, Nasr and Jagielski 2023 (NeurIPS) audit with one training run by
inserting independent canaries. *Difference:* we apply the conversion to our LiRA scores as a
heuristic, since our samples are not independent trials.

## Benchmarks and platforms

**Ogier du Terrail et al. 2022, "FLamby: Datasets and Benchmarks for Cross-Silo Federated
Learning in Realistic Healthcare Settings" (NeurIPS Datasets and Benchmarks).** Seven medical
datasets with natural splits, including Fed-Heart-Disease (4 centres) and Fed-ISIC2019 (6
centres). Provides fixed train/test splits, baseline models and a benchmark of FedAvg, FedProx,
SCAFFOLD, FedAdam/Yogi/Adagrad and Cyclic. Measured: utility per strategy versus local and
pooled training. *Difference:* we reuse its datasets and splits. We add per-site and
leave-one-site-out evaluation, confidence intervals over seeds, and privacy, robustness and
overhead measurements, which FLamby does not cover.

**Reis Santos et al. 2024, "A Federated Learning Platform as a Service for Advancing Stroke
Management in European Clinical Centers" (arXiv:2410.13869).** Describes a platform built on
CERN's CAFEIN for the TRUSTroke project: an MQTT broker, a parameter server, per-hospital client
nodes and a control centre. Evaluated on a public tabular stroke dataset split across three
simulated nodes, with FedAvg, FedProx, FedDyn and SCAFFOLD. Reported F1 / AUPRC: local
27.62 / 11.95, centralised 30.98 / 14.67, FedAvg 27.47 / 13.44. Secure aggregation is listed as
a requirement and differential privacy as future work. Neither is implemented or evaluated, and
the security analysis is a threat table rather than an experiment. *Difference:* we measure
the mechanisms that paper lists as requirements or future work, on real multi-site splits.

**Reis Santos et al. 2024, "Feasibility Analysis of Federated Neural Networks for Explainable
Detection of Atrial Fibrillation" (arXiv:2410.19781).** Uses CAFEIN (MQTT, Docker containers on
one VM) with 8 virtual nodes built from PhysioNet/CinC 2017 single-lead ECGs. It compares FedAvg,
FedProx, FedDyn and SCAFFOLD with a 1D CNN. Best F1: SCAFFOLD 0.77, local average 0.67,
centralised 0.89. Privacy rests on data staying local; no DP, HE or secure aggregation is
evaluated. *Difference:* same transport style (MQTT) in our deployment stage, but with
mutual TLS, per-client ACLs and measured cryptographic and DP protections.

## Summary

| Work | Utility per site | Empirical privacy attack | Malicious clients | Measured overhead |
|---|---|---|---|---|
| FedAvg, FedProx, SCAFFOLD, FedOpt, FedBN | partly (FedBN) | – | – | rounds only |
| Krum, median / trimmed mean | – | – | yes (synthetic splits) | – |
| DP-SGD, DP-FedAvg, RDP | – | – | – | – |
| Secure aggregation, CKKS, TenSEAL | – | – | – | yes |
| Skellam distributed DP, multiparty CKKS | yes (Skellam) | – | – | partly |
| Li & Micciancio | – | key recovery | – | – |
| LiRA, Inverting Gradients | – | yes (centralised or single update) | – | – |
| FLamby | pooled and per-strategy | – | – | – |
| CAFEIN papers | pooled | – | – | – |
| **federated-audit** | **yes, plus leave-one-site-out** | **yes, vs ε and under HE** | **yes, natural splits** | **bytes and time, measured** |
