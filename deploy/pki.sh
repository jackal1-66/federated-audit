#!/usr/bin/env bash
# Certificate authority for the MQTT deployment: issue, rotate and revoke certificates.
#
#   deploy/pki.sh init               create the CA and an empty revocation list
#   deploy/pki.sh issue <name>       key + certificate with CN=<name> (the MQTT identity)
#   deploy/pki.sh revoke <name>      revoke <name>'s current certificate and refresh the CRL
#   deploy/pki.sh rotate <name>      issue a new certificate for <name>, then revoke the old one
#
# Each node gets a bundle directory, $FEDERATED_AUDIT_HOME/deploy/nodes/<name>, holding only the
# CA certificate, the current CRL and its own certificate and key; containers mount that
# directory. Bundles are refreshed whenever a certificate or the CRL changes.
#
# Keys and certificates live in $FEDERATED_AUDIT_HOME/deploy/pki, never in the repository.
set -euo pipefail

PKI="${FEDERATED_AUDIT_HOME:?set FEDERATED_AUDIT_HOME}/deploy/pki"
NODES="$FEDERATED_AUDIT_HOME/deploy/nodes"
DAYS=30

conf() {
  cat <<CONF
[ ca ]
default_ca = local
[ local ]
dir = $PKI
database = $PKI/index.txt
serial = $PKI/serial
crlnumber = $PKI/crlnumber
new_certs_dir = $PKI/issued
certificate = $PKI/ca.crt
private_key = $PKI/ca.key
default_md = sha256
default_days = $DAYS
default_crl_days = 7
policy = any
unique_subject = no
[ any ]
commonName = supplied
[ client ]
basicConstraints = CA:FALSE
keyUsage = digitalSignature
extendedKeyUsage = clientAuth
[ broker ]
basicConstraints = CA:FALSE
keyUsage = digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = DNS:broker,DNS:localhost
CONF
}

init() {
  mkdir -p "$PKI/issued" && chmod 700 "$PKI"
  touch "$PKI/index.txt"
  echo 1000 > "$PKI/serial"
  echo 1000 > "$PKI/crlnumber"
  openssl ecparam -name prime256v1 -genkey -noout -out "$PKI/ca.key"
  chmod 600 "$PKI/ca.key"
  openssl req -x509 -new -key "$PKI/ca.key" -sha256 -days 365 -subj "/CN=federated-audit CA" -out "$PKI/ca.crt"
  crl
}

issue() {
  local name=$1 ext=client
  [[ $name == broker ]] && ext=broker
  openssl ecparam -name prime256v1 -genkey -noout -out "$PKI/$name.key"
  chmod 600 "$PKI/$name.key"
  openssl req -new -key "$PKI/$name.key" -subj "/CN=$name" -out "$PKI/$name.csr"
  openssl ca -batch -config <(conf) -extensions "$ext" -in "$PKI/$name.csr" -out "$PKI/$name.crt" 2>/dev/null
  rm "$PKI/$name.csr"
  bundle "$name"
  echo "issued $name: serial $(openssl x509 -in "$PKI/$name.crt" -noout -serial | cut -d= -f2)"
}

revoke_file() {
  openssl ca -config <(conf) -revoke "$1" 2>/dev/null
  crl
}

revoke() {
  revoke_file "$PKI/$1.crt"
  echo "revoked $1"
}

rotate() {
  local name=$1
  cp "$PKI/$name.crt" "$PKI/$name.old.crt"
  issue "$name"
  revoke_file "$PKI/$name.old.crt"
  rm "$PKI/$name.old.crt"
  echo "rotated $name: new certificate issued, previous one revoked"
}

crl() {
  openssl ca -config <(conf) -gencrl -out "$PKI/crl.pem" 2>/dev/null
  if [[ -d $NODES ]]; then
    for dir in "$NODES"/*/; do cp "$PKI/crl.pem" "$dir"; done
  fi
}

bundle() {
  local name=$1 dir="$NODES/$1"
  mkdir -p "$dir" && chmod 700 "$dir"
  cp "$PKI/ca.crt" "$PKI/crl.pem" "$PKI/$name.crt" "$PKI/$name.key" "$dir/"
  chmod 600 "$dir/$name.key"
}

case "${1:-}" in
  init) init ;;
  issue) issue "$2" ;;
  revoke) revoke "$2" ;;
  rotate) rotate "$2" ;;
  *) echo "usage: $0 {init|issue <name>|revoke <name>|rotate <name>}" >&2; exit 2 ;;
esac
