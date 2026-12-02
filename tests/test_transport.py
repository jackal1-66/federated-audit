import os
import random
from pathlib import Path

import pytest

from federated_audit.deploy.transport import MqttNode, Reassembler, TransportError, split

BROKER = os.environ.get("FA_TEST_BROKER")  # host:port of a broker using deploy/mosquitto
PKI = Path(os.environ.get("FEDERATED_AUDIT_HOME", "/nonexistent")) / "deploy" / "pki"


@pytest.mark.parametrize("size", [0, 1, 1000, 4096, 4097, 50_000])
def test_split_and_reassemble_round_trip(size: int) -> None:
    payload = random.Random(size).randbytes(size)
    chunks = split(payload, 4096)
    assert len(chunks) == max(1, -(-size // 4096))
    r = Reassembler()
    out = [r.add(c) for c in reversed(chunks)]  # arrival order must not matter
    assert out[-1] == payload
    assert all(o is None for o in out[:-1])


def test_corrupted_chunk_is_rejected() -> None:
    chunks = split(b"x" * 10_000, 4096)
    bad = bytearray(chunks[1])
    bad[-1] ^= 0xFF
    r = Reassembler()
    r.add(chunks[0])
    r.add(bytes(bad))
    with pytest.raises(TransportError, match="hash"):
        r.add(chunks[2])


def test_invalid_index_is_rejected() -> None:
    chunk = bytearray(split(b"abc", 4096)[0])
    chunk[16:20] = (5).to_bytes(4, "little")  # index 5 of 1
    with pytest.raises(TransportError, match="index"):
        Reassembler().add(bytes(chunk))


needs_broker = pytest.mark.skipif(BROKER is None, reason="set FA_TEST_BROKER=host:port")


def _node(name: str) -> MqttNode:
    assert BROKER is not None
    host, port = BROKER.split(":")
    return MqttNode(name, host, int(port), PKI, chunk_bytes=64 * 1024)


@needs_broker
def test_payload_crosses_the_broker_intact() -> None:
    server, client = _node("server"), _node("va")
    try:
        server.subscribe("fa/up/va/#")
        payload = random.Random(0).randbytes(300_000)  # 5 chunks
        client.publish("fa/up/va/update", payload)
        topic, received = server.receive(timeout=20)
        assert (topic, received) == ("fa/up/va/update", payload)
    finally:
        server.close()
        client.close()


@needs_broker
def test_acl_blocks_publishing_as_another_hospital() -> None:
    server, intruder = _node("server"), _node("va")
    try:
        server.subscribe("fa/up/#")
        intruder.publish("fa/up/hungarian/update", b"forged")  # the broker drops it silently
        with pytest.raises(TransportError, match="nothing received"):
            server.receive(timeout=3)
    finally:
        server.close()
        intruder.close()


@needs_broker
def test_revoked_certificate_cannot_connect() -> None:
    if not (PKI / "revtest.crt").is_file():
        pytest.skip("no revoked test certificate")
    with pytest.raises((TransportError, OSError)):
        _node("revtest")
