"""Threshold CKKS aggregation with OpenFHE (multiparty CKKS; Mouchet et al. 2021, OpenFHE's
threshold FHE with aborts). Optional: ``pip install federated-audit[threshold]``.

Setup (once):
- Every party holds its own secret key share s_i; the joint public key belongs to
  s = s_1 + ... + s_n (generated in a chain: party 0 runs KeyGen, party i runs
  MultipartyKeyGen on party i-1's public key). No party, and not the server, knows s.
- Each party Shamir-shares s_i t-of-n among the others, so that t parties can stand in for a
  party that drops out.

Each round:
- Clients encrypt their weighted deltas under the joint public key; the server adds them.
- Decryption needs a partial decryption from every key share: one party runs
  MultipartyDecryptLead, the others MultipartyDecryptMain, and the server fuses the partial
  results. Fewer than n partials decrypt to noise (tested).
- If a party dropped out, the first surviving party recovers that party's key share from t
  shares and produces its partial decryption too.

The server learns the aggregate (as with pairwise masking), unlike the single-key CKKS
design where clients decrypt. In exchange no client can decrypt another client's update.

Limitations:
- key-share recovery works only up to threshold 5 (``MAX_RECOVERY_THRESHOLD``);
- the recovering party keeps the recovered key share, so after a dropout it holds two shares
  and n - 1 colluding parties suffice instead of n;
- key shares are distributed in process here, where a deployment sends them over
  authenticated encrypted channels;
- OpenFHE's CKKS noise-flooding decryption (against the attack of Li and Micciancio 2021)
  applies to single-key decryption only, and the multiparty decryption used here adds no
  flooding noise.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import openfhe as fhe
except ImportError as error:  # pragma: no cover - optional extra
    raise ImportError(
        "threshold CKKS needs the optional extra: federated-audit[threshold]"
    ) from error

SHARE_TYPE = "shamir"
# OpenFHE 1.6.1 (Python package) recovers wrong key shares for thresholds above 5: decryption
# after a recovery fails for n >= 10 at a majority threshold, whichever parties help, while
# t <= 5 works (tests/test_threshold_ckks.py). Recovery is refused beyond this limit.
MAX_RECOVERY_THRESHOLD = 5


@dataclass(frozen=True)
class Params:
    scaling_bits: int = 50
    first_modulus_bits: int = 60
    multiplicative_depth: int = 1


def context(params: Params = Params()) -> Any:
    """A 128-bit-secure CKKS context with multiparty operations enabled (ring dimension
    chosen by OpenFHE: 16384 for these settings)."""
    p = fhe.CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(params.multiplicative_depth)
    p.SetScalingModSize(params.scaling_bits)
    p.SetFirstModSize(params.first_modulus_bits)
    p.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    cc = fhe.GenCryptoContext(p)
    for feature in (
        fhe.PKESchemeFeature.PKE,
        fhe.PKESchemeFeature.KEYSWITCH,
        fhe.PKESchemeFeature.LEVELEDSHE,
        fhe.PKESchemeFeature.MULTIPARTY,
    ):
        cc.Enable(feature)
    return cc


def slots(cc: Any) -> int:
    return int(cc.GetRingDimension()) // 2


@dataclass
class Party:
    index: int
    secret: Any = field(repr=False)
    held_shares: dict[int, Any] = field(default_factory=dict, repr=False)  # owner -> share
    recovered: dict[int, Any] = field(default_factory=dict, repr=False)  # owner -> key


def setup(cc: Any, n: int, t: int) -> tuple[list[Party], Any]:
    """Key generation for ``n`` parties with recovery threshold ``t``; returns the parties
    and the joint public key."""
    if not 2 <= t <= n:
        raise ValueError(f"need 2 <= t <= n, got t = {t}, n = {n}")
    pairs = [cc.KeyGen()]
    for _ in range(1, n):
        pairs.append(cc.MultipartyKeyGen(pairs[-1].publicKey))
    parties = [Party(i, kp.secretKey) for i, kp in enumerate(pairs)]
    for owner, party in enumerate(parties):
        shares = cc.ShareKeys(party.secret, n, t, owner + 1, SHARE_TYPE)
        for holder_id, share in shares.items():
            parties[holder_id - 1].held_shares[owner] = share
    return parties, pairs[-1].publicKey


def _serialise(ciphertext: Any) -> bytes:
    return bytes(fhe.Serialize(ciphertext, fhe.BINARY))


def _deserialise(data: bytes) -> Any:
    return fhe.DeserializeCiphertextString(data, fhe.BINARY)


def encrypt(cc: Any, public_key: Any, values: np.ndarray) -> list[bytes]:
    n = slots(cc)
    return [
        _serialise(cc.Encrypt(public_key, cc.MakeCKKSPackedPlaintext(values[i : i + n].tolist())))
        for i in range(0, len(values), n)
    ]


def add(cc: Any, ciphertexts: list[list[bytes]]) -> list[bytes]:
    total = [_deserialise(c) for c in ciphertexts[0]]
    for client in ciphertexts[1:]:
        if len(client) != len(total):
            raise ValueError("clients sent different numbers of ciphertexts")
        total = [cc.EvalAdd(a, _deserialise(b)) for a, b in zip(total, client, strict=True)]
    return [_serialise(c) for c in total]


def recover(cc: Any, holder: Party, owner: int, helpers: list[Party], n: int, t: int) -> None:
    """``holder`` reconstructs party ``owner``'s key share from the shares of ``helpers``."""
    if t > MAX_RECOVERY_THRESHOLD:
        raise NotImplementedError(
            f"key-share recovery with threshold {t} > {MAX_RECOVERY_THRESHOLD} gives wrong keys "
            "in this OpenFHE version"
        )
    if len(helpers) < t:
        raise ValueError(f"need {t} parties to recover a key share, got {len(helpers)}")
    shares = {h.index + 1: h.held_shares[owner] for h in helpers[:t]}
    key = cc.KeyGen().secretKey  # a key object of the right shape, overwritten below
    cc.RecoverSharedKey(key, shares, n, t, SHARE_TYPE)
    holder.recovered[owner] = key


def partial_decrypt(cc: Any, key: Any, ciphertexts: list[bytes], lead: bool) -> list[bytes]:
    decrypt = cc.MultipartyDecryptLead if lead else cc.MultipartyDecryptMain
    return [_serialise(decrypt([_deserialise(c)], key)[0]) for c in ciphertexts]


def fuse(cc: Any, partials: list[list[bytes]], length: int) -> np.ndarray:
    """Server side: combine one partial decryption per key share into the plaintext."""
    values = []
    for parts in zip(*partials, strict=True):
        plaintext = cc.MultipartyDecryptFusion([_deserialise(p) for p in parts])
        plaintext.SetLength(slots(cc))
        values.append(np.array(plaintext.GetRealPackedValue()))
    return np.concatenate(values)[:length]
