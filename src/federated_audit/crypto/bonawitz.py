"""Secure aggregation with dropout recovery (Bonawitz et al., CCS 2017), semi-honest version.

Clients are numbered 0..n-1; t is the reconstruction threshold. One instance runs one round:

0. AdvertiseKeys: each client u creates two X25519 key pairs, (c_u) for encrypting shares and
   (s_u) for mask agreement, and sends the public keys. The server forwards all of them.
1. ShareKeys: u draws a 32-byte self-mask seed b_u and splits b_u and its mask secret key
   s_u^SK into t-of-n Shamir shares. The pair of shares for v is encrypted with
   ChaCha20-Poly1305 under a key derived from DH(c_u^SK, c_v^PK) and sent through the
   server. U2 = the clients whose shares were delivered.
2. MaskedInput: u sends, modulo 2^64,

       y_u = x_u + PRG(b_u) + sum_{v in U2, v > u} PRG(s_uv) - sum_{v in U2, v < u} PRG(s_uv)

   with s_uv = HKDF(DH(s_u^SK, s_v^PK)) and PRG a ChaCha20 keystream. U3 = the clients whose
   masked input arrived; clients that drop out here are the case this protocol handles.
3. Unmasking: given U3 (|U3| >= t), each surviving client v returns, for every other u in
   U2, its share of b_u if u survived and its share of s_u^SK if u dropped out. It never
   returns both for the same u: with b_u and s_u^SK together the server could unmask u.
   The server reconstructs the seeds, removes every self mask of U3 and the pairwise masks
   that dropped clients left uncancelled, and obtains sum_{u in U3} x_u.

Security (Bonawitz et al. Theorem 6.2 for the semi-honest setting): the server, even
colluding with fewer than t clients, learns nothing beyond the sum of the inputs of U3.
Not implemented: the signatures and consistency check of the active-adversary version,
which stop a malicious server from claiming a client dropped out to get both of its seeds;
recovery from clients dropping out during unmasking itself (more than n - t aborts).
"""

import secrets
from dataclasses import dataclass, field

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from federated_audit.crypto import shamir

KEY_BYTES = 32
NONCE_BYTES = 12
_RAW = serialization.Encoding.Raw
_RAW_PUBLIC = serialization.PublicFormat.Raw


class ProtocolError(RuntimeError):
    """The round cannot complete (too few clients, or a message failed authentication)."""


def _private_bytes(key: X25519PrivateKey) -> bytes:
    return key.private_bytes(_RAW, serialization.PrivateFormat.Raw, serialization.NoEncryption())


def _public_bytes(key: X25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(_RAW, _RAW_PUBLIC)


def _kdf(secret: bytes, purpose: bytes, context: bytes) -> bytes:
    return HKDF(hashes.SHA256(), KEY_BYTES, salt=None, info=purpose + b"|" + context).derive(secret)


def prg(seed: bytes, length: int) -> np.ndarray:
    """``length`` uniform uint64 values: the ChaCha20 keystream under ``seed`` (zero nonce;
    every seed is used for one vector only)."""
    encryptor = Cipher(algorithms.ChaCha20(seed, bytes(16)), mode=None).encryptor()
    return np.frombuffer(encryptor.update(bytes(8 * length)), dtype="<u8").astype(np.uint64)


def _pair_seed(own: X25519PrivateKey, other_public: bytes, context: bytes) -> bytes:
    shared = own.exchange(X25519PublicKey.from_public_bytes(other_public))
    return _kdf(shared, b"mask", context)


@dataclass
class Client:
    """One client's state for one round."""

    index: int
    n: int
    t: int
    context: bytes  # binds keys to the session and round
    _c: X25519PrivateKey = field(default_factory=X25519PrivateKey.generate, repr=False)
    _s: X25519PrivateKey = field(default_factory=X25519PrivateKey.generate, repr=False)
    _b: bytes = field(default_factory=lambda: secrets.token_bytes(KEY_BYTES), repr=False)
    _keys: dict[int, tuple[bytes, bytes]] = field(default_factory=dict, repr=False)
    _inbox: dict[int, bytes] = field(default_factory=dict, repr=False)
    _u2: set[int] = field(default_factory=set, repr=False)
    _own: tuple[int, int] = field(default=(0, 0), repr=False)  # own shares of b_u, s_u^SK

    def advertise_keys(self) -> tuple[bytes, bytes]:
        return _public_bytes(self._c), _public_bytes(self._s)

    def _aead(self, other: int) -> ChaCha20Poly1305:
        shared = self._c.exchange(X25519PublicKey.from_public_bytes(self._keys[other][0]))
        return ChaCha20Poly1305(_kdf(shared, b"share", self.context))

    def _associated(self, sender: int, recipient: int) -> bytes:
        return self.context + f"|{sender}->{recipient}".encode()

    def share_keys(self, keys: dict[int, tuple[bytes, bytes]]) -> dict[int, bytes]:
        """Encrypted share pairs for every other client in ``keys`` (U1)."""
        if len(keys) < self.t or self.index not in keys:
            raise ProtocolError(f"only {len(keys)} clients advertised keys; need {self.t}")
        self._keys = dict(keys)
        b_shares = dict(shamir.share(shamir.to_int(self._b), self.n, self.t))
        s_shares = dict(shamir.share(shamir.to_int(_private_bytes(self._s)), self.n, self.t))
        out = {}
        for v in keys:
            if v == self.index:
                continue
            plaintext = shamir.to_bytes(b_shares[v + 1], 66) + shamir.to_bytes(s_shares[v + 1], 66)
            nonce = secrets.token_bytes(NONCE_BYTES)
            out[v] = nonce + self._aead(v).encrypt(
                nonce, plaintext, self._associated(self.index, v)
            )
        self._own = (b_shares[self.index + 1], s_shares[self.index + 1])
        return out

    def masked_input(self, x: np.ndarray, inbox: dict[int, bytes]) -> np.ndarray:
        """Mask ``x`` (uint64, arithmetic modulo 2^64); ``inbox`` holds the shares sent to
        this client, keyed by sender, and its keys define U2."""
        self._inbox = dict(inbox)
        self._u2 = set(inbox) | {self.index}
        if len(self._u2) < self.t:
            raise ProtocolError(f"only {len(self._u2)} clients shared keys; need {self.t}")
        y: np.ndarray = x.astype(np.uint64) + prg(self._b, len(x))
        for v in sorted(self._u2 - {self.index}):
            mask = prg(_pair_seed(self._s, self._keys[v][1], self.context), len(x))
            y = y + mask if self.index < v else y - mask
        return y

    def unmask(self, survivors: set[int]) -> dict[int, tuple[str, int]]:
        """Shares the server needs: of b_u for survivors, of s_u^SK for those who dropped."""
        if not survivors <= self._u2 or self.index not in survivors:
            raise ProtocolError("survivor set inconsistent with the clients that shared keys")
        if len(survivors) < self.t:
            raise ProtocolError(f"only {len(survivors)} clients survived; need {self.t}")
        out: dict[int, tuple[str, int]] = {self.index: ("b", self._own[0])}
        for u in sorted(self._u2 - {self.index}):
            blob = self._inbox[u]
            try:
                plaintext = self._aead(u).decrypt(
                    blob[:NONCE_BYTES], blob[NONCE_BYTES:], self._associated(u, self.index)
                )
            except Exception as error:  # cryptography raises InvalidTag
                raise ProtocolError(f"share from client {u} failed authentication") from error
            b_share, s_share = shamir.to_int(plaintext[:66]), shamir.to_int(plaintext[66:])
            out[u] = ("b", b_share) if u in survivors else ("s", s_share)
        return out


def unmask_sum(
    masked: dict[int, np.ndarray],
    keys: dict[int, tuple[bytes, bytes]],
    u2: set[int],
    responses: dict[int, dict[int, tuple[str, int]]],
    t: int,
    context: bytes,
) -> np.ndarray:
    """Server side: sum_{u in U3} x_u modulo 2^64 from the masked inputs of U3 = masked.keys()
    and the unmasking responses of the survivors."""
    survivors = set(masked)
    if len(survivors) < t or len(responses) < t:
        raise ProtocolError(f"{len(survivors)} survivors, {len(responses)} responses; need {t}")
    length = len(next(iter(masked.values())))
    total = np.zeros(length, dtype=np.uint64)
    for y in masked.values():
        total = total + y
    for u in sorted(u2):
        kinds = {r[u][0] for r in responses.values() if u in r}
        if len(kinds) != 1 or kinds != ({"b"} if u in survivors else {"s"}):
            raise ProtocolError(f"inconsistent shares for client {u}")
        points = [(v + 1, r[u][1]) for v, r in responses.items() if u in r]
        secret = shamir.to_bytes(shamir.reconstruct(points, t))
        if u in survivors:
            total = total - prg(secret, length)
            continue
        dropped = X25519PrivateKey.from_private_bytes(secret)
        if _public_bytes(dropped) != keys[u][1]:
            raise ProtocolError(f"reconstructed key of client {u} does not match")
        for v in sorted(survivors):  # masks v added for u that u never cancelled
            mask = prg(_pair_seed(dropped, keys[v][1], context), length)
            total = total - mask if v < u else total + mask
    return total


FRACTION_BITS = 32
LIMIT = 2.0**31  # largest |sum| that decodes correctly


def encode(x: np.ndarray) -> np.ndarray:
    """Fixed point with 32 fractional bits in Z / 2^64."""
    if np.abs(x).max(initial=0) >= LIMIT:
        raise ValueError("value outside the fixed-point range")
    return np.round(np.asarray(x, np.float64) * 2.0**FRACTION_BITS).astype(np.int64).view(np.uint64)


def decode(q: np.ndarray, fraction_bits: int = FRACTION_BITS) -> np.ndarray:
    decoded: np.ndarray = q.view(np.int64).astype(np.float64) / 2.0**fraction_bits
    return decoded


def run_round(
    inputs: dict[int, np.ndarray], n: int, t: int, dropped: set[int], context: bytes
) -> np.ndarray:
    """The whole protocol in one process (for tests and benchmarks): clients in ``dropped``
    send their shares but no masked input. Returns the uint64 sum over the survivors."""
    clients = {u: Client(u, n, t, context) for u in inputs}
    keys = {u: c.advertise_keys() for u, c in clients.items()}
    outgoing = {u: c.share_keys(keys) for u, c in clients.items()}
    inbox = {v: {u: outgoing[u][v] for u in clients if u != v} for v in clients}
    masked = {
        u: c.masked_input(inputs[u], inbox[u]) for u, c in clients.items() if u not in dropped
    }
    responses = {u: clients[u].unmask(set(masked)) for u in masked}
    return unmask_sum(masked, keys, set(clients), responses, t, context)
