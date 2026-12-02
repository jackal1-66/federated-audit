# Deployment over MQTT

The same training code that runs in simulation can run as separate processes, one per
hospital plus a server, exchanging messages through an MQTT broker (Eclipse Mosquitto) over
TLS 1.3 with mutual certificate authentication. `deploy/` holds the broker configuration, the
certificate authority script, a Dockerfile and a compose file that runs everything in
containers.

## Topology

```
 cleveland ─┐                         ┌─ server
 hungarian ─┤   TLS 1.3, client cert  │
 switzerland┼──────────► broker ◄─────┘
 va ────────┘   (outbound only)
```

- Every node connects **outbound** to the broker. No container publishes a port to the host,
  and the compose network is `internal` (no route outside it).
- The broker accepts only TLS 1.3 and only clients presenting a certificate signed by our CA.
  The certificate's common name becomes the MQTT identity (`use_identity_as_username`); there
  are no passwords.
- **Topic ACLs** (`deploy/mosquitto/acl`): a hospital may publish only to `fa/up/<its name>/…`
  and read only `fa/down/<its name>/…`; only the server reads all uploads and writes downloads.
  A hospital that publishes under another name is dropped by the broker (tested).
- The server accepts an update only if the sender named inside the message equals the site in
  the topic, so every update is bound to an authenticated certificate.
- Each container mounts only its own bundle (CA certificate, revocation list, its own key and
  certificate) and its own data file.

## Certificates

```bash
export FEDERATED_AUDIT_HOME=/path/with/space
deploy/pki.sh init                              # CA (EC P-256) and an empty revocation list
for n in broker server cleveland hungarian switzerland va; do deploy/pki.sh issue $n; done
deploy/pki.sh revoke <name>                     # revoke and refresh the CRL in every bundle
deploy/pki.sh rotate <name>                     # new certificate, then revoke the old one
deploy/demo_rotation.sh                         # live demonstration of revocation and rotation
```

Keys are mode 600 under `$FEDERATED_AUDIT_HOME/deploy`, never in the repository. The broker
reads the revocation list at start and on `SIGHUP`. Certificates are valid for 30 days.

## Messages

Messages use the same wire format as the simulation (`fl/messages.py`). Payloads larger than
the broker's limit are split into chunks of at most 256 kB; each chunk carries the message id,
its index and count, and the SHA-256 of the whole payload, which the receiver checks after
reassembly.

Because MQTT drops messages sent to a topic nobody subscribes to, the server repeatedly sends
`hello` to every client that has not answered, and starts the first round only after every
client has replied `ready`. Start order does not matter.

## Running

```bash
export FA_HOME=$FEDERATED_AUDIT_HOME RUN_UID=$(id -u) RUN_GID=$(id -g)
docker compose -f deploy/docker-compose.yml up --build --abort-on-container-exit --exit-code-from server
docker compose -f deploy/docker-compose.yml down
federated-audit run configs/deploy/heart-fedavg.yaml          # the same config, simulated
federated-audit deploy-check configs/deploy/heart-fedavg.yaml # compare the two final models
```

The server writes the final model and a per-round log of bytes and seconds to
`runs/deploy-heart-fedavg--deployed/`. Containers start as root only to apply network emulation
(`NETEM_CLIENT`, `NETEM_SERVER`; `tc qdisc … netem` with a delay and a rate) and then drop to
the host user before running any project code.

## Flower

`federated-audit flower <config> --strategy audit|flower` trains a config in Flower's
simulation engine, either with our aggregator inside a Flower strategy (`deploy/flower.py`) or
with Flower's built-in FedAvg or FedMedian. `deploy-check --source flower-audit|flower-flower`
compares the result with our simulation.

## What this shows and what it does not

It shows that the protocol runs across separate processes and containers with authenticated,
encrypted and access-controlled transport, and that the result equals the simulation. It runs on
**one physical host**: network delay and bandwidth are emulated, there is no real firewall or
NAT traversal, and no hospital network. The broker is a single point of failure and sees which
client sends when and how much; TLS protects the content only between each node and the broker.
