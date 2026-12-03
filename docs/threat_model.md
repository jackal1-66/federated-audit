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

## Robust aggregation (median, trimmed mean, Krum, norm clipping)

**Protects against:** a bounded number of clients sending outlying updates. Median and Krum
hold against one or two sign-flipping clients out of 6. A trimmed mean that trims k values per
side holds for at most k attackers (`results/heart_robustness.md`).

**Does not protect against:**
- Attackers beyond the rule's tolerance, or attacks designed to look like honest updates. A
  backdoor from one Fed-ISIC2019 centre out of six reaches an attack success rate of 0.92 under
  the median (control without poisoning: 0.13), because its update resembles honest training
  (`results/isic2019_backdoor.md`). Our sign-flip attacks are easy to detect, so those results
  are an upper bound on robustness.
- Privacy leaks: the server must see every individual update.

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
  equal weights. Accounting runs over rounds with q = clients per round / N. With all 4
  hospitals in every round, q = 1, so there is no amplification by sampling.
- **δ:** 1e-5. δ = 1/N with N = 4 hospitals would allow publishing a whole hospital with
  probability 1/4.
- **Trust:** the server sees clipped but un-noised updates, so it **must be trusted**. Without
  that trust, secure aggregation plus distributed noise would be needed; that combination is not
  implemented here.
- **Covers:** the sequence of global models released to clients and model users.

### What the guarantees mean in practice

- An (ε, δ) guarantee bounds every attack's ROC curve:
  TPR ≤ min(1, e^ε·FPR + δ, 1 − e^−ε·(1 − δ − FPR)).
  At ε = 8 this bound allows an almost perfect attack (AUC 0.9997). Even so, LiRA against an
  overfitting MLP fell from AUC 0.729 without DP to 0.507 at ε = 8
  (`results/heart_membership.md`). The measured protection is far stronger than the proven
  one. Only the proven one is a guarantee.
- The logistic model leaks no measurable membership even without DP (LiRA AUC 0.512), so on it
  DP buys no measured privacy.
- The noise comes from PyTorch's generator, which is not a cryptographically secure source. A
  deployment needs a CSPRNG and floating-point-safe noise sampling.

## Homomorphic encryption: CKKS (`crypto/ckks.py`, `crypto/secure.py`)

**Hides:**
- individual updates from the server (the server context has no secret key; tested)
- the aggregate from the server: it adds ciphertexts and returns the encrypted sum, and clients
  decrypt it

**Does not hide:**
- **What the decrypted model reveals.** LiRA against the overfitting MLP trained with CKKS
  reaches AUC 0.733, the same as without encryption (0.729). Adding sample-level DP at ε = 8
  brings it to 0.507 (`results/heart_membership_encrypted.md`). Encryption and DP protect
  different things and are complementary.
- Sample counts, participation, timing and ciphertext sizes.

**Robustness:** none, and it removes the robust options. Median, trimmed mean and Krum need to
compare individual updates, and FedOpt and SCAFFOLD need the plaintext aggregate on the server.
Configurations combining them with encryption are rejected. The available fallback is
**client-side clipping**, but a malicious client controls its own code and skips it: with one
sign-flipping client, CKKS with or without client-side clipping gives AUC 0.650, while the
plaintext median gives 0.802. Enforcing a norm bound on encrypted updates would need
zero-knowledge proofs, which are not implemented.

**Key handling:**
- *One shared client key* (implemented): every client holds the same secret key. Any client
  can decrypt any other client's update it observes, for example by colluding with the server
  or reading the network. Encryption then protects only against the server and outsiders.
- *Threshold CKKS* (not implemented): the secret key is shared so that t of n clients must
  cooperate to decrypt, and no single client can decrypt another's update. This removes the
  shared-key weakness at the cost of an interactive decryption round.

**Decryption sharing and IND-CPA^D:** Li and Micciancio (EUROCRYPT 2021) showed passive key
recovery attacks on CKKS implementations (HEAAN, SEAL, HElib, PALISADE) when decryption results
are revealed to the adversary, and introduced IND-CPA^D to capture this setting. In federated
averaging the decrypted aggregate is shared by design: it becomes the global model. Under the
shared-key design, every party that sees decrypted models sees the outputs of decryptions with
the clients' secret key, so CKKS's IND-CPA security alone does not cover this deployment. The
standard mitigation is adding noise before releasing a decryption, which this implementation
does not do. The parameters used here are not audited.

**Correctness:** the maximum absolute error between the CKKS aggregate and the plaintext
aggregate is recorded every round. It stays far below the fresh-encryption bound of Cheon et
al. (1.3e-8 measured, 1.7e-6 bound at N = 8192, scale 2^40), and final metrics match plaintext
FedAvg to four decimals (`tests/test_secure.py`, run records of `configs/heart/stage3`).

## Secure aggregation by pairwise masking (`crypto/secagg.py`)

**Hides:** each individual update from the server. A single masked vector is uniform on
Z/2^32 whatever the input (statistically tested).

**Does not hide:** the aggregate, which the server learns and uses, nor what the final model
reveals.

**Robustness:** none, for the same reasons as CKKS.

**Simplifications:** the pairwise seeds stand in for a Diffie–Hellman key agreement; the masks
come from NumPy's PCG64 rather than a cryptographic PRG; there is no dropout recovery, so a
missing client leaves its masks uncancelled and the round fails (tested). A deployment needs the
full protocol of Bonawitz et al. 2017, including Shamir sharing of seeds.

## Summary

| Mechanism | Hides updates from server | Hides final model's information | Tolerates malicious clients | Trust needed |
|---|---|---|---|---|
| FedAvg | no | no | no | – |
| Robust aggregation | no | no | up to the rule's bound | – |
| Sample-level DP-SGD | partly (noisy updates) | yes, within (ε, δ) | no | none |
| Client-level DP-FedAvg | no | yes, within (ε, δ) | no (bounded influence) | server |
| CKKS aggregation | yes | no | no | key authority; clients trust each other |
| Pairwise SecAgg | yes (sum visible) | no | no | protocol participants |
