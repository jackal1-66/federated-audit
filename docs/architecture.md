# Architecture

## Package layout

```
src/federated_audit/
  paths.py          where artefacts live (FEDERATED_AUDIT_HOME)
  seeding.py        derived seeds and deterministic execution
  config.py         experiment configuration, grids, validation
  registry.py       name -> dataset, model, loss, aggregator
  experiment.py     one (config, seed): federated, local-only or centralised
  records.py        run records and saved predictions
  cli.py            prepare / run / tune / membership / he-bench / report
  data/             Fed-Heart-Disease, Fed-ISIC2019, Fed-TCGA-BRCA (survival), synthetic,
                    Dirichlet re-splitting
  models/           logistic, MLP, small CNN, EfficientNet-B0, LoRA adapters
  fl/               messages (wire format), client, server, local training, losses
  aggregators/      FedAvg, SCAFFOLD, FedOpt, median, trimmed mean, Krum, norm clipping, FLAME
  privacy/          DP-SGD, client-level DP-FedAvg, distributed Skellam DP, RDP accounting
  attacks/          malicious clients, adaptive attacks (ALIE, IPM), backdoor, membership
                    inference, empirical epsilon bound, gradient inversion
  crypto/           CKKS, threshold CKKS, pairwise masking, Bonawitz SecAgg, Shamir, Paillier,
                    encrypted FedAvg, overhead and scaling benchmarks
  eval/             metrics, evaluation, bootstrap intervals
  report/           tables computed from run records, and which runs make up each table
```

## One round

```
server state --Message(model/..., control/...)--> Channel --> Client.fit
   Client: load state, train locally (optionally FedProx, SCAFFOLD, DP-SGD), delta = end - start
   Client --Message(delta/..., extra/...)--> Channel --> Server._validate
server: [adversary(updates)] -> aggregator.aggregate(state, updates) -> next state
```

- **Deltas, not models.** Clients send the change to the global model. Server optimisers, robust
  statistics, clipping, DP noise and encryption all operate on deltas.
- **Client-side variants** are switched on by what the client receives or how it is configured:
  control variates in the message turn on SCAFFOLD; `local.proximal_mu` turns on FedProx;
  `local.dp` turns on DP-SGD; `personalisation: batchnorm` keeps BatchNorm entries local (FedBN)
  and never sends them; `personalisation: ditto` keeps a personal model on each client, trained
  after the shared update and used for evaluation.
- **Tasks**: binary, multiclass and survival. Survival targets are (event, time) pairs, the
  model outputs a risk score, the loss is the Cox partial likelihood of the batch and the metric
  the concordance index. DP-SGD, label-skew splits and label attacks are refused for survival.
- **Aggregators** implement `aggregate(state, updates)` and may implement `setup` (called once
  with the parameter names) and `broadcast` (extra tensors sent to clients).
- **Adaptive attacks** (`attacks/adaptive.py`) need the honest updates of the round. The
  server's optional `adversary` hook replaces the attackers' validated updates before
  aggregation; this simulates the colluding attackers' knowledge and exists only in simulation.
- **Validation at the boundary.** The server checks the sender, round, tensor names, shapes,
  finiteness and the reported sample count of every reply before aggregating.

### Encrypted rounds (`crypto/secure.py`)

Clients train as above, then flatten their delta, optionally clip it, multiply it by n_k/n and
encrypt (CKKS) or mask (SecAgg) it. Only those bytes cross the channel. With CKKS the server
adds ciphertexts and returns the encrypted sum, which clients decrypt and apply. With SecAgg the
server learns only the sum and broadcasts the updated model. Aggregators that need to see
individual updates or the plaintext aggregate are rejected at config validation.

The two schemes that recover dropped clients, `bonawitz` and `threshold-ckks`, run each round
as a sequence of protocol messages over the same `Channel` (keys, encrypted shares, masked
inputs or ciphertexts, survivor list, unmasking shares or partial decryptions), and the server
computes only from what it decoded. A client drops out with probability `dropout` after key
sharing; survivors send their weight n_k/n as an extra coordinate, so the server forms the
weighted mean over survivors. Fewer than `threshold` survivors abort the round. With
`distributed_dp`, `experiment.py` calibrates the Skellam noise once for the run, and each
client sends integers instead of fixed-point values.

## Wire format and byte counts (`fl/messages.py`)

`[8-byte little-endian header length][JSON header][raw tensor and blob bytes]`. The header lists
each tensor's dtype, shape, offset and length and each blob's offset and length. Decoding checks
every field and that the entries tile the payload exactly; it never unpickles. The `Channel`
encodes, counts the bytes per (round, client, direction) and decodes every message, so reported
communication is measured, including headers.

Evaluation is not protocol traffic. Per-site metrics are taken by the experiment harness and do
not pass through the channel: in a deployment, predictions sent to a server would themselves
leak, and counting them would inflate the cost.

## Determinism (`seeding.py`)

`derive_seed(seed, *names)` hashes a base seed and a path of names into an independent stream.
Every client has its own data-order generator, the server's sampling has its own stream, and
the initial model depends only on the seed. Deterministic kernels are requested, including on
the GPU. Re-running a configuration with the same seed reproduces saved predictions bit for bit.
Dirichlet partitions use `dataset.split_seed`, so run seeds vary only training.

## Configurations and run records

A config file (YAML, validated by pydantic with unknown keys rejected) describes one experiment.
An optional `grid` expands it into named variants: dotted keys with lists of values, and
`variants*` keys holding labelled overlays for settings that change several keys at once.

`federated-audit run <config>` writes, for each variant and seed,
`$FEDERATED_AUDIT_HOME/runs/<name>/seed<k>/record.json` (config, seed, git commit and dirty
flag, package versions, per-round metrics and bytes, final metrics, resolved privacy
parameters) and `predictions.npz` (final test scores and labels per site). Every table in
`results/` is computed from these by `federated-audit report`, with bootstrap intervals that
resample test samples within each site.

`federated-audit tune` refuses configurations without `validation_fraction`, so tuning never
reads test data. Final configurations, which state where their hyper-parameters came from, are
evaluated on test once.

## Extending

- **Dataset:** add a module in `data/` returning a `FederatedDataset` (one `Site` per data
  holder with train and test sets), register it and its input size in `registry.py`, and add a
  test of its sample counts.
- **Model:** add a factory in `models/` returning logits, and a branch in `registry.model_fn`.
  Models used with DP-SGD must not contain BatchNorm.
- **Aggregator:** subclass `aggregators.base.Aggregator`, implement `aggregate`, register it in
  `registry._AGGREGATORS`, and add a property test (for example, a reduction to FedAvg). If it
  needs individual updates or the plaintext aggregate, it is automatically unavailable with
  encryption.
- **Attack:** a data attack wraps the client's training set (`attacks/malicious.poisoned_site`);
  an update attack transforms the reply in `MaliciousClient.fit`. Add the kind to
  `AttackConfig` and a test that checks the manipulated update exactly.
