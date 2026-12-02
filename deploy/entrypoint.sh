#!/bin/sh
# Apply network emulation as root (needs CAP_NET_ADMIN), then drop to the unprivileged user
# that owns the mounted keys and data, and run federated-audit.
set -eu
if [ -n "${NETEM:-}" ]; then
  tc qdisc add dev eth0 root netem $NETEM
fi
exec setpriv --reuid="${RUN_UID:?}" --regid="${RUN_GID:?}" --clear-groups --inh-caps=-all \
  federated-audit "$@"
