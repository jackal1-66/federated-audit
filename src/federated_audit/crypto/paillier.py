"""Additively homomorphic Paillier encryption of updates (phe), for overhead comparison.

Each value becomes one ciphertext of 2 * key bits. Values are encoded with a fixed exponent
so that ciphertexts add without re-encoding.
"""

import phe

EXPONENT = -16  # fixed-point precision 16**-16


def keypair(bits: int = 2048) -> tuple[phe.PaillierPublicKey, phe.PaillierPrivateKey]:
    public, private = phe.paillier.generate_paillier_keypair(n_length=bits)
    return public, private


def encrypt(public: phe.PaillierPublicKey, values: list[float]) -> list[phe.EncryptedNumber]:
    return [
        public.encrypt(phe.EncodedNumber.encode(public, v, precision=None, max_exponent=EXPONENT))
        for v in values
    ]


def ciphertext_bytes(public: phe.PaillierPublicKey) -> int:
    bits: int = public.nsquare.bit_length()
    return (bits + 7) // 8
