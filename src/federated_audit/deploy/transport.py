"""MQTT transport over TLS 1.3 with mutual certificate authentication and chunking.

Every node connects outbound to the broker with its own certificate; the certificate's common
name is its MQTT identity, and the broker's ACL restricts which topics it may use.

Brokers cap message size, so each payload is split into chunks of at most ``chunk_bytes``.
A chunk is

    [16-byte message id][4-byte index][4-byte count][32-byte SHA-256 of the whole payload][data]

The receiver reassembles a message once all chunks have arrived and rejects it if the hash
does not match.
"""

import hashlib
import queue
import ssl
import struct
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

_HEADER = struct.Struct("<16sII32s")
QOS = 1


class TransportError(RuntimeError):
    """A message could not be sent, or arrived incomplete or corrupted."""


def tls_context(pki: Path, name: str) -> ssl.SSLContext:
    """TLS 1.3 only; trust only our CA; present this node's certificate."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_verify_locations(cafile=str(pki / "ca.crt"))
    ctx.load_cert_chain(certfile=str(pki / f"{name}.crt"), keyfile=str(pki / f"{name}.key"))
    ctx.check_hostname = True
    return ctx


def split(payload: bytes, chunk_bytes: int) -> list[bytes]:
    digest = hashlib.sha256(payload).digest()
    message_id = uuid.uuid4().bytes
    pieces = [payload[i : i + chunk_bytes] for i in range(0, len(payload), chunk_bytes)] or [b""]
    return [
        _HEADER.pack(message_id, i, len(pieces), digest) + piece for i, piece in enumerate(pieces)
    ]


@dataclass
class Reassembler:
    """Collects chunks per message id; returns a payload when it is complete and verified."""

    partial: dict[bytes, dict[int, bytes]] = field(default_factory=dict)

    def add(self, chunk: bytes) -> bytes | None:
        if len(chunk) < _HEADER.size:
            raise TransportError("chunk shorter than its header")
        message_id, index, count, digest = _HEADER.unpack_from(chunk)
        if count == 0 or index >= count:
            raise TransportError(f"invalid chunk index {index} of {count}")
        parts = self.partial.setdefault(message_id, {})
        parts[index] = chunk[_HEADER.size :]
        if len(parts) < count:
            return None
        del self.partial[message_id]
        payload = b"".join(parts[i] for i in range(count))
        if hashlib.sha256(payload).digest() != digest:
            raise TransportError("reassembled payload does not match its hash")
        return payload


class MqttNode:
    """One participant: connects to the broker, publishes and receives whole payloads."""

    def __init__(
        self, name: str, host: str, port: int, pki: Path, chunk_bytes: int = 256 * 1024
    ) -> None:
        self.name = name
        self.chunk_bytes = chunk_bytes
        self.inbox: queue.Queue[tuple[str, bytes]] = queue.Queue()
        self.bytes_sent = 0
        self.bytes_received = 0
        self._reassembler = Reassembler()
        self._client = mqtt.Client(
            CallbackAPIVersion.VERSION2, client_id=name, protocol=mqtt.MQTTv311
        )
        self._client.tls_set_context(tls_context(pki, name))
        self._client.on_message = self._on_message
        self._connected = queue.Queue[int]()
        self._client.on_connect = lambda c, u, flags, reason, props: self._connected.put(
            int(reason.value)
        )
        self._client.connect(host, port, keepalive=60)
        self._client.loop_start()
        try:
            code = self._connected.get(timeout=30)
        except queue.Empty as exc:
            raise TransportError(f"{name}: no answer from broker {host}:{port}") from exc
        if code != 0:
            raise TransportError(f"{name}: broker refused the connection (reason {code})")

    def _on_message(self, client: mqtt.Client, userdata: object, msg: mqtt.MQTTMessage) -> None:
        self.bytes_received += len(msg.payload)
        payload = self._reassembler.add(bytes(msg.payload))
        if payload is not None:
            self.inbox.put((msg.topic, payload))

    def subscribe(self, topic: str) -> None:
        result, _ = self._client.subscribe(topic, qos=QOS)
        if result != mqtt.MQTT_ERR_SUCCESS:
            raise TransportError(f"{self.name}: cannot subscribe to {topic}")

    def publish(self, topic: str, payload: bytes) -> None:
        for chunk in split(payload, self.chunk_bytes):
            info = self._client.publish(topic, chunk, qos=QOS)
            info.wait_for_publish(timeout=60)
            if not info.is_published():
                raise TransportError(f"{self.name}: publishing to {topic} failed")
            self.bytes_sent += len(chunk)

    def receive(self, timeout: float) -> tuple[str, bytes]:
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty as exc:
            raise TransportError(f"{self.name}: nothing received within {timeout} s") from exc

    def close(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()
