"""Federated averaging with encrypted (CKKS) or masked (pairwise SecAgg) client updates.

Per round each client trains as usual, then flattens its delta, optionally clips it (honest
clients only: a malicious client controls its own code), multiplies it by n_k / n and
encodes it. Only the encoded bytes cross the channel.

- CKKS: the server adds ciphertexts with its public context and returns the encrypted sum;
  clients decrypt it and update their copy of the model. The server never sees the
  aggregate or any single update.
- SecAgg: the server sums masked vectors; the masks cancel and it learns only the sum,
  updates the model and broadcasts it.

The harness (not the protocol) also forms the plaintext aggregate from the same deltas and
records the largest absolute error of the secure aggregate every round, plus timings.
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from federated_audit.aggregators.base import State, flatten, unflatten
from federated_audit.attacks.malicious import MaliciousClient
from federated_audit.config import EncryptionConfig
from federated_audit.crypto import ckks, secagg
from federated_audit.fl.client import Client, pack, unpack
from federated_audit.fl.messages import Channel, Message


def _clip(vector: np.ndarray, bound: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector * min(1.0, bound / (norm + 1e-12))


def run(
    enc: EncryptionConfig,
    clients: list[Client],
    initial: State,
    rounds: int,
    seed: int,
    on_round: Callable[[int, State], dict[str, Any]] | None = None,
) -> tuple[State, list[dict[str, Any]], Channel]:
    """Run ``rounds`` rounds; return the final global state, the per-round log and channel."""
    channel = Channel()
    total = sum(c.num_samples for c in clients)
    state = {k: v.clone() for k, v in initial.items()}
    params = ckks.CKKSParams(
        enc.poly_modulus_degree, tuple(enc.coeff_mod_bit_sizes), enc.scale_bits
    )
    if enc.scheme == "ckks":
        authority = ckks.KeyAuthority(params)
        client_ctx = ckks.load_context(authority.client_context())
        server_ctx = ckks.load_context(authority.server_context())
    length = int(flatten(state).numel())
    pending: list[bytes] = []  # encrypted aggregate the clients have not yet applied
    log: list[dict[str, Any]] = []

    def apply_pending(r: int) -> float:
        """Clients receive and decrypt the encrypted aggregate; returns decrypt time."""
        nonlocal state, pending
        blobs = {f"agg/{i}": b for i, b in enumerate(pending)}
        for c in clients:
            channel.send(Message("aggregate", r, "server", blobs=blobs), c.name, "down")
        started = time.perf_counter()
        vector = ckks.decrypt(client_ctx, pending, length)
        elapsed = time.perf_counter() - started
        state = _add(state, vector)
        pending = []
        return elapsed

    for r in range(rounds):
        entry: dict[str, Any] = {"round": r}
        if enc.scheme == "ckks" and pending:
            entry["decrypt_seconds"] = apply_pending(r)
        elif r == 0 or enc.scheme == "secagg":
            down = Message("model", r, "server", tensors=pack(state, "model/"))
            for c in clients:
                channel.send(down, c.name, "down")
        plain, encoded, encode_seconds = [], [], []
        for index, c in enumerate(clients):
            reply = c.fit(Message("model", r, "server", tensors=pack(state, "model/")))
            vector = flatten(unpack(reply.tensors, "delta/")).double().numpy()
            if enc.client_clip is not None and not isinstance(c, MaliciousClient):
                vector = _clip(vector, enc.client_clip)
            vector = vector * (c.num_samples / total)
            plain.append(vector)
            started = time.perf_counter()
            if enc.scheme == "ckks":
                blobs = {
                    f"ct/{i}": b
                    for i, b in enumerate(ckks.encrypt(client_ctx, vector, params.slots))
                }
            else:
                masked = secagg.mask(vector, index, len(clients), seed, r).astype(np.uint32)
                blobs = {"masked": masked.tobytes()}
            encode_seconds.append(time.perf_counter() - started)
            up = Message("update", r, c.name, blobs=blobs, meta={"num_samples": c.num_samples})
            encoded.append(channel.send(up, c.name, "up").blobs)
        reference = np.sum(plain, axis=0)
        started = time.perf_counter()
        if enc.scheme == "ckks":
            pending = ckks.add(server_ctx, [[b[f"ct/{i}"] for i in range(len(b))] for b in encoded])
            entry["aggregate_seconds"] = time.perf_counter() - started
            check = ckks.decrypt(client_ctx, pending, length)  # harness-only measurement
        else:
            vectors = [
                np.frombuffer(b["masked"], dtype=np.uint32).astype(np.uint64) for b in encoded
            ]
            check = secagg.unmask_sum(vectors)
            entry["aggregate_seconds"] = time.perf_counter() - started
            state = _add(state, check)
        entry["max_abs_error"] = float(np.abs(check - reference).max())
        entry["encode_seconds_per_client"] = float(np.mean(encode_seconds))
        entry["bytes_up"] = sum(
            n for (rr, _, d), n in channel.traffic.items() if rr == r and d == "up"
        )
        entry["bytes_down"] = sum(
            n for (rr, _, d), n in channel.traffic.items() if rr == r and d == "down"
        )
        if enc.scheme == "ckks" and r == rounds - 1:
            entry["decrypt_seconds"] = apply_pending(r)  # clients receive the final model
            entry["bytes_down"] = sum(
                n for (rr, _, d), n in channel.traffic.items() if rr == r and d == "down"
            )
        if on_round is not None:
            entry |= on_round(r, state)
        log.append(entry)
    return state, log, channel


def _add(state: State, vector: np.ndarray) -> State:
    delta = unflatten(torch.from_numpy(vector), state)
    return {
        k: state[k] + delta[k].to(state[k].dtype) if state[k].is_floating_point() else state[k]
        for k in state
    }
