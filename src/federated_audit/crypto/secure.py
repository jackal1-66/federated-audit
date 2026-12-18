"""Federated averaging with encrypted or masked client updates.

Per round each client trains as usual, then flattens its delta and encodes it. Only the
encoded bytes cross the channel.

- ckks: clients multiply their delta by n_k / n and encrypt it under a shared key; the server
  adds ciphertexts with its public context and returns the encrypted sum; clients decrypt it.
  The server never sees the aggregate or any single update.
- secagg: pairwise masking (no dropout recovery); the server learns only the sum.
- bonawitz: the protocol of Bonawitz et al. 2017 (``crypto.bonawitz``); clients that drop out
  after key sharing are recovered as long as t survive. With ``distributed_dp`` each client
  adds a Skellam noise share (``privacy.distributed_dp``) and the server learns only the
  noisy sum.
- threshold-ckks: multiparty CKKS (``crypto.threshold_ckks``); the server adds ciphertexts and
  fuses one partial decryption per key share, recovering the shares of dropped clients.

With the two recovering schemes a client drops out with probability ``dropout`` per round
(after key sharing, before sending its input) and the aggregate is the weighted mean over
the survivors: each client also sends its weight n_k / n as an extra coordinate. A round
with fewer than t survivors aborts and leaves the model unchanged.

Clipping (``client_clip`` and the clipping of distributed DP) is applied by honest clients
only: a malicious client controls its own code. The harness (not the protocol) also forms
the plaintext aggregate from the same deltas and records the largest absolute error of the
secure aggregate every round, plus timings and bytes.
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from federated_audit.aggregators.base import State, flatten, unflatten
from federated_audit.attacks.malicious import MaliciousClient
from federated_audit.config import EncryptionConfig
from federated_audit.crypto import bonawitz, ckks, secagg
from federated_audit.fl.client import Client, pack, unpack
from federated_audit.fl.messages import Channel, Message
from federated_audit.privacy import distributed_dp
from federated_audit.seeding import derive_seed

SHARE_BYTES = 66  # one GF(2^521 - 1) element


def _clip(vector: np.ndarray, bound: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector * min(1.0, bound / (norm + 1e-12))


def threshold_for(enc: EncryptionConfig, n: int) -> int:
    t = enc.threshold if enc.threshold is not None else n // 2 + 1
    if t > n:
        raise ValueError(f"threshold {t} exceeds the {n} clients")
    return t


def run(
    enc: EncryptionConfig,
    clients: list[Client],
    initial: State,
    rounds: int,
    seed: int,
    on_round: Callable[[int, State], dict[str, Any]] | None = None,
    calibration: distributed_dp.Calibration | None = None,
) -> tuple[State, list[dict[str, Any]], Channel]:
    """Run ``rounds`` rounds; return the final global state, the per-round log and channel."""
    if (enc.distributed_dp is None) != (calibration is None):
        raise ValueError("distributed_dp needs a calibration, and only it")
    if enc.scheme in ("bonawitz", "threshold-ckks"):
        return _run_recovering(enc, clients, initial, rounds, seed, on_round, calibration)
    return _run_basic(enc, clients, initial, rounds, seed, on_round)


def _traffic(channel: Channel, r: int, direction: str) -> int:
    return sum(n for (rr, _, d), n in channel.traffic.items() if rr == r and d == direction)


def _run_basic(
    enc: EncryptionConfig,
    clients: list[Client],
    initial: State,
    rounds: int,
    seed: int,
    on_round: Callable[[int, State], dict[str, Any]] | None,
) -> tuple[State, list[dict[str, Any]], Channel]:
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
        entry["bytes_up"] = _traffic(channel, r, "up")
        entry["bytes_down"] = _traffic(channel, r, "down")
        if enc.scheme == "ckks" and r == rounds - 1:
            entry["decrypt_seconds"] = apply_pending(r)  # clients receive the final model
            entry["bytes_down"] = _traffic(channel, r, "down")
        if on_round is not None:
            entry |= on_round(r, state)
        log.append(entry)
    return state, log, channel


def _run_recovering(
    enc: EncryptionConfig,
    clients: list[Client],
    initial: State,
    rounds: int,
    seed: int,
    on_round: Callable[[int, State], dict[str, Any]] | None,
    calibration: distributed_dp.Calibration | None,
) -> tuple[State, list[dict[str, Any]], Channel]:
    channel = Channel()
    n = len(clients)
    names = [c.name for c in clients]
    t = threshold_for(enc, n)
    total = sum(c.num_samples for c in clients)
    state = {k: v.clone() for k, v in initial.items()}
    log: list[dict[str, Any]] = []
    fhe: Any = None
    if enc.scheme == "threshold-ckks":
        from federated_audit.crypto import threshold_ckks

        if enc.dropout > 0 and t > threshold_ckks.MAX_RECOVERY_THRESHOLD:
            raise ValueError(
                f"threshold-ckks recovers dropped clients only up to threshold "
                f"{threshold_ckks.MAX_RECOVERY_THRESHOLD}; got {t}"
            )
        started = time.perf_counter()
        cc = threshold_ckks.context()
        parties, public_key = threshold_ckks.setup(cc, n, t)
        fhe = (cc, parties, public_key, time.perf_counter() - started)

    for r in range(rounds):
        entry: dict[str, Any] = {"round": r, "threshold": t}
        if r == 0 and fhe is not None:
            entry["setup_seconds"] = fhe[3]
        down = Message("model", r, "server", tensors=pack(state, "model/"))
        for c in clients:
            channel.send(down, c.name, "down")
        draw = np.random.default_rng(derive_seed(seed, "dropout", r)).random(n)
        survivors = [i for i in range(n) if draw[i] >= enc.dropout]
        entry["survivors"] = len(survivors)

        # every survivor trains; dropped clients leave after key sharing
        vectors: dict[int, np.ndarray] = {}
        plain: dict[int, np.ndarray] = {}
        for i in survivors:
            c = clients[i]
            reply = c.fit(Message("model", r, "server", tensors=pack(state, "model/")))
            delta = flatten(unpack(reply.tensors, "delta/")).double().numpy()
            honest = not isinstance(c, MaliciousClient)
            if calibration is not None:
                plain[i] = _clip(delta, calibration.max_norm) if honest else delta
                rng = distributed_dp.generator(derive_seed(seed, "distributed_dp", r, i))
                if honest:
                    vectors[i] = distributed_dp.privatise(delta, calibration, rng)
                else:  # skips clipping and noise
                    vectors[i] = np.round(delta * calibration.scale).astype(np.int64)
                continue
            if enc.client_clip is not None and honest:
                delta = _clip(delta, enc.client_clip)
            weight = c.num_samples / total
            vectors[i] = np.append(delta * weight, weight)
            plain[i] = vectors[i]

        if enc.scheme == "bonawitz":
            result, seconds = bonawitz_round(channel, names, r, t, seed, survivors, vectors)
        else:
            result, seconds = threshold_round(channel, names, r, t, survivors, vectors, fhe)
        entry |= seconds
        if result is None:
            entry["aborted"] = True
        elif calibration is not None:
            mean = distributed_dp.decode_mean(result, calibration, len(survivors))
            reference = np.mean([plain[i] for i in survivors], axis=0)
            entry["noise_rms"] = float(np.sqrt(np.mean((mean - reference) ** 2)))
            state = _add(state, mean)
        else:
            weights = float(result[-1])
            mean = result[:-1] / weights
            reference = np.sum([plain[i] for i in survivors], axis=0)
            entry["max_abs_error"] = float(np.abs(result - reference).max())
            state = _add(state, mean)
        entry["bytes_up"] = _traffic(channel, r, "up")
        entry["bytes_down"] = _traffic(channel, r, "down")
        if on_round is not None:
            entry |= on_round(r, state)
        log.append(entry)
    return state, log, channel


def bonawitz_round(
    channel: Channel,
    names: list[str],
    r: int,
    t: int,
    seed: int,
    survivors: list[int],
    vectors: dict[int, np.ndarray],
) -> tuple[np.ndarray | None, dict[str, float]]:
    """One round of the protocol over the channel; returns the uint64 sum (or float sum if
    the inputs are floating point) over the survivors, or None if the round aborts."""
    context = f"{seed}|{r}".encode()
    n = len(names)
    protocol = {i: bonawitz.Client(i, n, t, context) for i in range(n)}
    started = time.perf_counter()

    # round 0: advertise keys
    keys: dict[int, tuple[bytes, bytes]] = {}
    for i, p in protocol.items():
        c_pk, s_pk = p.advertise_keys()
        msg = channel.send(
            Message("keys", r, names[i], blobs={"c": c_pk, "s": s_pk}), names[i], "up"
        )
        keys[i] = (msg.blobs["c"], msg.blobs["s"])
    blobs = {f"{kind}/{i}": k for i, (c, s) in keys.items() for kind, k in (("c", c), ("s", s))}
    received: dict[int, dict[int, tuple[bytes, bytes]]] = {}
    for i in protocol:
        msg = channel.send(Message("keys", r, "server", blobs=blobs), names[i], "down")
        received[i] = {
            int(k[2:]): (msg.blobs[f"c/{k[2:]}"], v) for k, v in msg.blobs.items() if k[0] == "s"
        }

    # round 1: share keys
    routed: dict[int, dict[int, bytes]] = {v: {} for v in protocol}
    for u, p in protocol.items():
        out = p.share_keys(received[u])
        msg = channel.send(
            Message("shares", r, names[u], blobs={f"to/{v}": ct for v, ct in out.items()}),
            names[u],
            "up",
        )
        for key, ct in msg.blobs.items():
            routed[int(key.split("/")[1])][u] = ct
    inboxes = {}
    for v in protocol:
        msg = channel.send(
            Message("shares", r, "server", blobs={f"from/{u}": ct for u, ct in routed[v].items()}),
            names[v],
            "down",
        )
        inboxes[v] = {int(k.split("/")[1]): ct for k, ct in msg.blobs.items()}

    # round 2: masked input (only survivors send)
    masked: dict[int, np.ndarray] = {}
    encode_seconds = []
    floating = vectors and next(iter(vectors.values())).dtype.kind == "f"
    for u in survivors:
        tick = time.perf_counter()
        x = bonawitz.encode(vectors[u]) if floating else vectors[u].astype(np.int64).view(np.uint64)
        y = protocol[u].masked_input(x, inboxes[u])
        encode_seconds.append(time.perf_counter() - tick)
        msg = channel.send(Message("masked", r, names[u], blobs={"y": y.tobytes()}), names[u], "up")
        masked[u] = np.frombuffer(msg.blobs["y"], dtype=np.uint64).copy()
    seconds = {
        "encode_seconds_per_client": float(np.mean(encode_seconds)) if encode_seconds else 0.0
    }
    if len(masked) < t:
        seconds["protocol_seconds"] = time.perf_counter() - started
        return None, seconds

    # round 3: unmasking
    listing = ",".join(str(u) for u in sorted(masked))
    responses: dict[int, dict[int, tuple[str, int]]] = {}
    for v in masked:
        msg = channel.send(
            Message("survivors", r, "server", meta={"u3": listing}), names[v], "down"
        )
        u3 = {int(u) for u in str(msg.meta["u3"]).split(",")}
        shares = protocol[v].unmask(u3)
        msg = channel.send(
            Message(
                "unmask",
                r,
                names[v],
                blobs={
                    f"{kind}/{u}": value.to_bytes(SHARE_BYTES, "big")
                    for u, (kind, value) in shares.items()
                },
            ),
            names[v],
            "up",
        )
        responses[v] = {
            int(k.split("/")[1]): (k.split("/")[0], int.from_bytes(b, "big"))
            for k, b in msg.blobs.items()
        }
    tick = time.perf_counter()
    total = bonawitz.unmask_sum(masked, keys, set(protocol), responses, t, context)
    seconds["aggregate_seconds"] = time.perf_counter() - tick
    seconds["protocol_seconds"] = time.perf_counter() - started
    return (bonawitz.decode(total) if floating else total), seconds


def threshold_round(
    channel: Channel,
    names: list[str],
    r: int,
    t: int,
    survivors: list[int],
    vectors: dict[int, np.ndarray],
    fhe: Any,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """One round of threshold-CKKS aggregation; None if fewer than t clients survive.
    ``fhe`` is (context, parties, joint public key, setup seconds)."""
    from federated_audit.crypto import threshold_ckks as module

    cc, parties, public_key, _ = fhe
    n = len(names)
    seconds: dict[str, float] = {}
    encrypted, encode_seconds = [], []
    for u in survivors:
        tick = time.perf_counter()
        cts = module.encrypt(cc, public_key, vectors[u])
        encode_seconds.append(time.perf_counter() - tick)
        msg = channel.send(
            Message("update", r, names[u], blobs={f"ct/{i}": b for i, b in enumerate(cts)}),
            names[u],
            "up",
        )
        encrypted.append([msg.blobs[f"ct/{i}"] for i in range(len(msg.blobs))])
    seconds["encode_seconds_per_client"] = float(np.mean(encode_seconds)) if encode_seconds else 0.0
    if len(survivors) < t:
        return None, seconds
    tick = time.perf_counter()
    aggregate = module.add(cc, encrypted)
    seconds["aggregate_seconds"] = time.perf_counter() - tick

    holder = parties[survivors[0]]
    helpers = [parties[i] for i in survivors]
    for owner in range(n):
        if owner not in survivors and owner not in holder.recovered:
            module.recover(cc, holder, owner, helpers, n, t)
    partials: list[list[bytes]] = []
    decrypt_seconds = []
    for u in survivors:
        msg = channel.send(
            Message(
                "aggregate", r, "server", blobs={f"agg/{i}": b for i, b in enumerate(aggregate)}
            ),
            names[u],
            "down",
        )
        cts = [msg.blobs[f"agg/{i}"] for i in range(len(msg.blobs))]
        keys = [parties[u].secret]
        if parties[u] is holder:
            keys += [holder.recovered[o] for o in range(n) if o not in survivors]
        tick = time.perf_counter()
        mine = [
            module.partial_decrypt(cc, k, cts, lead=not partials and j == 0)
            for j, k in enumerate(keys)
        ]
        decrypt_seconds.append(time.perf_counter() - tick)
        blobs = {f"p/{j}/{i}": b for j, part in enumerate(mine) for i, b in enumerate(part)}
        msg = channel.send(Message("partial", r, names[u], blobs=blobs), names[u], "up")
        for j in range(len(mine)):
            partials.append([msg.blobs[f"p/{j}/{i}"] for i in range(len(cts))])
    seconds["decrypt_seconds_per_client"] = float(np.mean(decrypt_seconds))
    tick = time.perf_counter()
    result = module.fuse(cc, partials, len(next(iter(vectors.values()))))
    seconds["fuse_seconds"] = time.perf_counter() - tick
    return result, seconds


def _add(state: State, vector: np.ndarray) -> State:
    delta = unflatten(torch.from_numpy(vector), state)
    return {
        k: state[k] + delta[k].to(state[k].dtype) if state[k].is_floating_point() else state[k]
        for k in state
    }
