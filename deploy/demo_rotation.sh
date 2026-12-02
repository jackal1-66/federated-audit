#!/usr/bin/env bash
# Demonstrate certificate revocation and rotation against a live broker.
#
#   FEDERATED_AUDIT_HOME=... deploy/demo_rotation.sh
#
# Starts a broker on 127.0.0.1:18883 with deploy/mosquitto, then shows with the project's own
# MQTT client that (1) a new certificate connects, (2) after revocation it is refused, and
# (3) after rotation the old certificate is refused and the new one accepted.
# Exits non-zero if any step behaves differently.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FEDERATED_AUDIT_HOME:?set FEDERATED_AUDIT_HOME}"
NODES="$FEDERATED_AUDIT_HOME/deploy/nodes"
PY=${PYTHON:-.venv/bin/python}
BROKER=fa-rotation-demo

connects() {  # connects <bundle dir> <name>: prints ACCEPTED or REFUSED
  "$PY" - "$1" "$2" <<'PYTHON'
import sys
from pathlib import Path
from federated_audit.deploy.transport import MqttNode, TransportError
try:
    MqttNode(sys.argv[2], "localhost", 18883, Path(sys.argv[1])).close()
    print("ACCEPTED")
except (TransportError, OSError):
    print("REFUSED")
PYTHON
}

expect() {  # expect <label> <wanted> <got>
  printf '%-48s %s\n' "$1" "$3"
  [[ $2 == "$3" ]] || { echo "unexpected result" >&2; exit 1; }
}

reload_broker() { docker kill -s HUP "$BROKER" >/dev/null; sleep 1; }

trap 'docker rm -f "$BROKER" >/dev/null 2>&1 || true' EXIT
docker run -d --rm --name "$BROKER" --user "$(id -u):$(id -g)" -p 127.0.0.1:18883:8883 \
  -v "$NODES/broker:/pki:ro" -v "$PWD/deploy/mosquitto:/mosquitto/config:ro" \
  eclipse-mosquitto:2 >/dev/null
sleep 2

deploy/pki.sh issue demo-client >/dev/null
reload_broker
expect "1. new certificate for demo-client" ACCEPTED "$(connects "$NODES/demo-client" demo-client)"

deploy/pki.sh revoke demo-client >/dev/null
reload_broker
expect "2. same certificate after revocation" REFUSED "$(connects "$NODES/demo-client" demo-client)"

old=$(mktemp -d)
cp -r "$NODES/va/." "$old/"
deploy/pki.sh rotate va >/dev/null
reload_broker
expect "3a. va's previous certificate after rotation" REFUSED "$(connects "$old" va)"
expect "3b. va's new certificate after rotation" ACCEPTED "$(connects "$NODES/va" va)"
rm -rf "$old"
echo "revocation and rotation behave as expected"
