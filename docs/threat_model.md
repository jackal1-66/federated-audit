# Threat model

What each protection in `federated-audit` hides, from whom, and what it does not. Every claim
that depends on an experiment links to the table that measures it. The implementation is a
measurement testbed: the simplifications listed at the end mean it must not be deployed as is.

## Parties

- **Clients**: hospitals holding patient data. Honest clients follow the protocol. Malicious
  clients may send arbitrary updates (`attacks/malicious.py`).
- **Server**: coordinates rounds and aggregates. Assumed *honest but curious* unless stated: it
  follows the protocol but tries to learn from everything it sees.
- **Key authority** (CKKS only): creates keys and hands them out once.
- **Model users**: anyone who receives the final model, including any party above.

## Plain federated averaging

**Hides:** raw patient records stay at each hospital.

**Does not hide:**
- Each client's update is visible to the server. From a single-step update, gradient inversion
  reconstructs training images (`attacks/inversion.py`). The update size, timing and sample
  count are visible too.
- The final model is visible to its users, and membership inference attacks it
  (`results/heart_membership.md`).

**Robustness:** none. One sign-flipping client out of 6 lowers test AUC from 0.805 to 0.650,
and two lower it to 0.298 (`results/heart_robustness.md`).

## Robust aggregation (median, trimmed mean, Krum, norm clipping, FLAME)

**Protects against:** a bounded number of clients sending outlying updates. Median and Krum
hold against one or two sign-flipping clients out of 6. A trimmed mean that trims k values per
side holds for at most k attackers (`results/heart_robustness.md`).

**Does not protect against:**
- Attackers beyond the rule's tolerance, or attacks designed to look like honest updates. A
  backdoor from one Fed-ISIC2019 centre out of six reaches an attack success rate of 0.92 under
  the median (control without poisoning: 0.13), because its update resembles honest training
  (`results/isic2019_backdoor.md`). Our sign-flip attacks are easy to detect, so those results
  are an upper bound on robustness.
- Attacks crafted against the rule. ALIE (attackers send μ − zσ of the honest updates, Baruch
  et al. 2019) is harmless on Heart without DP, because honest updates agree closely. With
  sample-level DP at ε = 1 the honest updates are noisy, and the same attack drives the median,
  Krum and FLAME to AUC 0.52–0.63 while FedAvg keeps 0.74 (`results/heart_dp_robust.md`). DP
  and robust aggregation, combined, can be worse than either alone. IPM (−ε·μ) defeats the
  trimmed mean and FedAvg at ε = 4 (`results/heart_adaptive.md`).
- Privacy leaks: the server must see every individual update.

**Simulated attacker knowledge.** For ALIE and IPM the server hands the attackers the round's
honest updates before aggregation (`Server.adversary`), as in the papers' threat model of
colluding attackers who can estimate them. Encryption hides them; the configuration rejects the
combination.

**FLAME and weak DP** (`aggregators/robust.py`). FLAME (Nguyen et al. 2022) admits only the
largest HDBSCAN cluster by cosine distance, clips to the median norm and adds Gaussian noise
λ·S per coordinate. Its noise has no DP guarantee: λ = 0.001 corresponds to ε in the thousands
in the paper. Norm bounding with weak DP (Sun et al. 2019) adds fixed small noise, likewise
without a guarantee. Both measure updates on the trained parameters only: on Fed-ISIC2019 a
round moves the batch-norm running statistics by L2 ~1300 and the weights by ~10, so a norm
over the whole state would measure the statistics. The statistics themselves are averaged
without clipping, so an attacker can still shift them within valid values. The server rejects
any update whose implied model has a negative running variance: batch norm would divide by the
square root of a negative number, and evaluation fails on the resulting non-finite outputs. On
ISIC (three seeds), FLAME brings model replacement down to the control level (attack success
0.128) but stops plain poisoning only on some seeds (0.24 to 0.79, against 0.48 to 0.82 under
FedAvg), at a cost in accuracy; clipping with weak DP halves model replacement (0.513) and leaves
plain poisoning unchanged (0.595 against 0.612) (`results/isic2019_backdoor_defences.md`).

**Cost:** these rules ignore sample counts, which shifts weight towards small sites. On the
natural Heart split this costs about 0.01 site-macro AUC and almost doubles the rounds needed to
reach a target (`results/heart_methods_natural.md`, `results/heart_methods_efficiency.md`).
Under strong label skew, honest but unusual sites are treated as outliers
(`results/heart_methods_alpha.md`).

## Differential privacy

Two guarantees are implemented. They differ in what counts as one record and in who must be
trusted. Every run record stores the resolved parameters (`final.privacy`).

### Sample-level DP-SGD on each client (`privacy/dpsgd.py`)

- **Neighbouring datasets:** one hospital's dataset with or without one patient.
- **Mechanism:** Poisson subsampling with rate q = B/n, per-sample clipping to C, and Gaussian
  noise σC on each step. RDP accounting (Mironov 2017, using Opacus's analysis) covers all of a
  client's local steps across all rounds.
- **δ:** 1/(10 n) per site by default, below 1/n: at δ = 1/n a mechanism that publishes one
  randomly chosen record in full would satisfy the definition. The membership experiment trains
  on half of each site, so there n is the size of the half-site.
- **Trust:** each client adds its own noise. The server and model users need not be trusted:
  everything they see is post-processing of DP outputs.
- **Covers:** every update the client sends and the final model, with respect to that client's
  patients.

### Client-level DP-FedAvg (`privacy/dp_fedavg.py`)

- **Neighbouring datasets:** the federation with or without one hospital's entire data.
- **Mechanism:** the server clips each update to C, sums them, adds noise zC and averages with
  equal weights. Accounting runs over rounds with the Poisson sampling rate q
  (`participation`): each client joins each round independently with probability q, and the
  noisy sum is divided by the expected number of participants qN, a public constant. Rounds
  without participants still release noise. Fixed-size sampling (`clients_per_round` < N) is
  refused, because the accountant's amplification bound assumes Poisson sampling. With all 4
  hospitals in every round, q = 1 and there is no amplification.
- **Sampling buys accounting, not utility, with few clients.** At q = 0.5 the noise multiplier
  roughly halves but so does the divisor qN, so the noise on the averaged update and the
  utility are unchanged (site-macro AUC 0.566 vs 0.562 at ε = 1); spending the saving on more
  rounds makes it worse (`results/heart_dp_sampling.md`). What helps is more clients: on Heart
  re-split into 4, 10, 20 and 30 clients, AUC at ε = 1 rises 0.591, 0.700, 0.763, 0.774
  (no DP: 0.804; `results/heart_dp_clients.md`).
- **δ:** 1e-5. δ = 1/N with N = 4 hospitals would allow publishing a whole hospital with
  probability 1/4.
- **Trust:** the server sees clipped but un-noised updates, so it **must be trusted**. The
  distributed version below removes that trust.
- **Covers:** the sequence of global models released to clients and model users.

### Distributed client-level DP (`privacy/distributed_dp.py`)

- **Neighbouring datasets and accounting:** as for DP-FedAvg (one hospital added or removed,
  δ = 1e-5, q = 1).
- **Mechanism (Agarwal, Kairouz and Liu 2021):** each client clips its update to C, scales it by
  γ, rounds it to integers by conditional stochastic rounding, and adds a Skellam noise share
  Sk(μ/t). The shares travel inside Bonawitz secure aggregation, which reveals only the noisy
  sum. Skellam variables add up exactly, so any t survivors give noise Sk(μ) or more; fewer
  than t abort the round, which then releases nothing. The RDP bound is Corollary 3.6 of the
  paper, with the L2 sensitivity of the rounded vector bounded deterministically.
- **Trust:** the server need not be trusted. The clients must be: each adds its own share, and
  clients colluding with the server know their shares and can subtract them, leaving only the
  honest survivors' noise. Calibrating for c colluders would mean dividing μ by t − c instead
  of t; this is not done here, and the run records state the assumption.
- **Cost:** with t < n the noise is calibrated for t survivors, so when all n are present the
  noise variance is n/t times that of central DP: tolerating one dropout out of four costs a
  factor 4/3 (`results/heart_dp_distributed.md`).
- **Randomness:** rounding and noise come from NumPy's PCG64, seeded per run in experiments
  (reproducible) and from the OS in `generator()` otherwise. PCG64 is not a cryptographic
  generator; integer noise avoids the floating-point attacks on Gaussian sampling.

### What the guarantees mean in practice

- An (ε, δ) guarantee bounds every attack's ROC curve:
  TPR ≤ min(1, e^ε·FPR + δ, 1 − e^−ε·(1 − δ − FPR)).
  At ε = 8 this bound allows an almost perfect attack (AUC 0.9997). Even so, LiRA against an
  overfitting MLP fell from AUC 0.734 without DP to 0.507 at ε = 8
  (`results/heart_membership.md`). The measured protection is far stronger than the proven
  one. Only the proven one is a guarantee.
- The logistic model leaks no measurable membership even without DP (LiRA AUC 0.512), so on it
  DP buys no measured privacy.
- An empirical lower bound on ε (`attacks/audit.py`, Jagielski et al. 2020) reads the attack's
  TPR and FPR as a statement about ε: the threshold is chosen on half the attacked samples and
  the bound computed on the other half with one-sided Clopper–Pearson intervals. LiRA shows
  ε ≥ 2.07 for the MLP without DP and 0 for every DP model (`results/heart_membership_audit.md`).
  The intervals treat the samples of one model as independent trials, which they are not, so
  this is a heuristic, not an audit; a rigorous audit trains one model per trial or inserts
  independent canaries (Steinke et al. 2023).
- The noise comes from PyTorch's generator, which is not a cryptographically secure source. A
  deployment needs a CSPRNG and floating-point-safe noise sampling.

## Homomorphic encryption: CKKS (`crypto/ckks.py`, `crypto/secure.py`)

**Hides:**
- individual updates from the server (the server context has no secret key; tested)
- the aggregate from the server: it adds ciphertexts and returns the encrypted sum, and clients
  decrypt it

**Does not hide:**
- **What the decrypted model reveals.** LiRA against the overfitting MLP trained with CKKS
  reaches AUC 0.730, the same as without encryption (0.734). Adding sample-level DP at ε = 8
  brings it to 0.507 (`results/heart_membership_encrypted.md`). Encryption and DP protect
  different things and are complementary.
- Sample counts, participation, timing and ciphertext sizes.

**Robustness:** none, and it removes the robust options. Median, trimmed mean and Krum need to
compare individual updates, and FedOpt and SCAFFOLD need the plaintext aggregate on the server.
Configurations combining them with encryption are rejected. The available fallback is
**client-side clipping**, but a malicious client controls its own code and skips it: with one
sign-flipping client, CKKS with or without client-side clipping gives AUC 0.650, while the
plaintext median gives 0.802. Enforcing a norm bound on encrypted updates needs
zero-knowledge proofs (see *Verifiable norm bounds* below), which are not implemented.

**Key handling:**
- *One shared client key* (`crypto/ckks.py`): every client holds the same secret key. Any
  client can decrypt any other client's update it observes, for example by colluding with the
  server or reading the network. Encryption then protects only against the server and
  outsiders.
- *Threshold CKKS* (`crypto/threshold_ckks.py`, OpenFHE): each client holds a share of the
  secret key, and decrypting needs a partial decryption from every share, which the server
  fuses. No client can decrypt another's update alone (tested). Each share is also split t-of-n
  among the other clients, so that t survivors can stand in for a client that drops out. The
  server learns the aggregate, as with masking. Limitations: in OpenFHE 1.6.1 the recovery of a
  key share gives wrong keys for thresholds above 5 (tested), so recovery is refused beyond
  that; the client that recovers a share keeps it and then holds two shares; shares are
  exchanged in process rather than over authenticated channels; it costs about 2 MB per client
  per round whatever the model size, because ciphertexts have 16,384 coefficients
  (`results/secure_scaling.md`).

**Decryption sharing and IND-CPA^D** (single-key and threshold CKKS): Li and Micciancio (EUROCRYPT 2021) showed passive key
recovery attacks on CKKS implementations (HEAAN, SEAL, HElib, PALISADE) when decryption results
are revealed to the adversary, and introduced IND-CPA^D to capture this setting. In federated
averaging the decrypted aggregate is shared by design: it becomes the global model. Under the
shared-key design, every party that sees decrypted models sees the outputs of decryptions with
the clients' secret key, so CKKS's IND-CPA security alone does not cover this deployment. The
standard mitigation is adding noise before releasing a decryption, which this implementation
does not do. OpenFHE offers it for single-key CKKS decryption; in its multiparty decryption, used
for threshold CKKS, we measured no added noise. The parameters used here are not audited.

**Correctness:** the maximum absolute error between the CKKS aggregate and the plaintext
aggregate is recorded every round. It stays far below the fresh-encryption bound of Cheon et
al. (1.3e-8 measured, 1.7e-6 bound at N = 8192, scale 2^40), and final metrics match plaintext
FedAvg to four decimals (`tests/test_secure.py`, run records of `configs/heart/stage3`).

## Secure aggregation by pairwise masking, without recovery (`crypto/secagg.py`)

**Hides:** each individual update from the server. A single masked vector is uniform on
Z/2^32 whatever the input (statistically tested).

**Does not hide:** the aggregate, which the server learns and uses, nor what the final model
reveals.

**Robustness:** none, for the same reasons as CKKS.

**Simplifications:** the pairwise seeds stand in for a Diffie–Hellman key agreement; the masks
come from NumPy's PCG64 rather than a cryptographic PRG; there is no dropout recovery, so a
missing client leaves its masks uncancelled and the round fails (tested). A deployment needs the
full protocol of Bonawitz et al. 2017, implemented in the next section.

## Secure aggregation with dropout recovery (`crypto/bonawitz.py`)

The semi-honest protocol of Bonawitz et al. (CCS 2017): X25519 key agreement, masks from
ChaCha20 keyed through HKDF, self-masks, Shamir t-of-n sharing of each client's self-mask seed and
mask key, shares encrypted with ChaCha20-Poly1305, arithmetic modulo 2^64, fresh keys every
round.

**Hides:** each update from the server, even if the server colludes with fewer than t clients;
the server learns the sum of the survivors' updates only.

**Tolerates:** clients that drop out after sharing keys, as long as t survive: the survivors
reveal the dropped clients' mask keys, never their self-mask seeds, so their unsent inputs stay
hidden. Training continues with rounds aborted when fewer than t survive
(`results/heart_dropout.md`).

**Does not handle:**
- a **malicious server**: the active-adversary version adds signatures and a consistency check
  so that the server cannot claim a client dropped out after receiving its masked input and
  then ask for both of its secrets; not implemented;
- clients dropping out during the unmasking step itself (more than n − t of them aborts);
- malicious clients: like every scheme here, it sums whatever clients send.

**Cost:** per client, linear in n (keys and shares) plus the masked vector; on the server,
recomputing the masks of dropped clients dominates (`results/secure_scaling.md`).

## Verifiable norm bounds on hidden updates (not implemented)

Robust aggregation needs individual updates; secure aggregation and encryption hide them.
Client-side clipping does not help, because a malicious client skips it. Systems that close
this gap have each client prove in zero knowledge that its hidden update satisfies a norm bound,
and the server drops updates whose proof fails:

- Prio (Corrigan-Gibbs and Boneh, NSDI 2017): secret-shared non-interactive proofs that a
  shared input is valid, checked by several non-colluding servers.
- EIFFeL (Roy Chowdhury et al., CCS 2022): secure aggregation with verified, secret-shared
  proofs that each update is well-formed, for example norm-bounded.
- RoFL (Lycklama et al., IEEE S&P 2023): commitments and zero-knowledge range proofs of L2 and
  L-infinity bounds on updates sent through secure aggregation.
- ACORN (Bell et al., USENIX Security 2023): input validation for secure aggregation with
  cheaper norm-bound proofs.

These need either several non-colluding servers or proofs that dominate the client's
computation, and a hand-written proof system is easy to get wrong, so this project does not
implement one. With them, a bounded-norm attacker remains: norm bounds limit scaling attacks
but not a backdoor whose update looks honest (`results/isic2019_backdoor.md`).

## Summary

| Mechanism | Hides updates from server | Hides final model's information | Tolerates malicious clients | Trust needed |
|---|---|---|---|---|
| FedAvg | no | no | no | – |
| Robust aggregation | no | no | up to the rule's bound; not against ALIE under DP | – |
| FLAME, norm bounding + weak DP | no | no | bounded influence; not against ALIE under DP | – |
| Sample-level DP-SGD | partly (noisy updates) | yes, within (ε, δ) | no | none |
| Client-level DP-FedAvg | no | yes, within (ε, δ) | no (bounded influence) | server |
| Client-level distributed DP (Skellam in Bonawitz) | yes (noisy sum visible) | yes, within (ε, δ) | no (bounded influence if it clips) | honest clients |
| CKKS aggregation | yes | no | no | key authority; clients trust each other |
| Threshold CKKS | yes (sum visible) | no | no | key generation; the recovering client |
| Pairwise SecAgg | yes (sum visible) | no | no | protocol participants; no dropouts |
| Bonawitz SecAgg | yes (sum visible) | no | no | semi-honest server; fewer than t colluders |
