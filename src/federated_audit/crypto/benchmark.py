"""Overhead of secure aggregation per model, scheme and ring dimension.

For each configuration: number of values sent, ciphertexts per client, bytes per client per
round (serialised messages, as counted by the channel), and the time to encrypt (one client),
aggregate (server, all clients) and decrypt (one client). Paillier runs on the smallest model
only: it encrypts one value per ciphertext.
"""

import functools
import operator
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch
from torch import nn

from federated_audit.crypto import ckks, secagg
from federated_audit.fl.messages import Message, encode
from federated_audit.models import lora, tabular, vision, vision_small


def _efficientnet() -> nn.Module:
    return vision.efficientnet(8, pretrained=False)


def model_vectors() -> dict[str, int]:
    """Number of floating-point values each model variant sends per round."""
    mlp = tabular.mlp(13, 64)
    cnn = vision_small.small_cnn(8, 64, 32)
    effnet = _efficientnet()
    adapted = lora.apply_lora(_efficientnet())
    count: Callable[[nn.Module], int] = lambda m: sum(  # noqa: E731
        v.numel() for v in m.state_dict().values() if v.is_floating_point()
    )
    heads = [m for m in effnet.modules() if isinstance(m, nn.Linear)]
    if len(heads) != 1:
        raise ValueError("expected EfficientNet to have exactly one Linear layer (its head)")
    head = heads[0]
    return {
        "mlp (heart)": count(mlp),
        "small cnn (64 px)": count(cnn),
        "efficientnet-b0, all": count(effnet),
        "efficientnet-b0, head only": sum(p.numel() for p in head.parameters()),
        "efficientnet-b0, lora r=4": sum(
            p.numel() for n, p in adapted.named_parameters() if n in lora.adapter_names(adapted)
        ),
    }


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - started


def bench_ckks(length: int, n: int, clients: int) -> dict[str, Any]:
    params = ckks.CKKSParams(poly_modulus_degree=n)
    authority = ckks.KeyAuthority(params)
    client = ckks.load_context(authority.client_context())
    server = ckks.load_context(authority.server_context())
    rng = np.random.default_rng(0)
    vector = rng.normal(0, 1e-3, length)
    blobs, t_enc = _timed(lambda: ckks.encrypt(client, vector, params.slots))
    message = Message("update", 0, "c", blobs={f"ct/{i}": b for i, b in enumerate(blobs)})
    total, t_agg = _timed(lambda: ckks.add(server, [blobs] * clients))
    _, t_dec = _timed(lambda: ckks.decrypt(client, total, length))
    return {
        "ciphertexts": len(blobs),
        "bytes": len(encode(message)),
        "encrypt_s": t_enc,
        "aggregate_s": t_agg,
        "decrypt_s": t_dec,
    }


def bench_secagg(length: int, clients: int) -> dict[str, Any]:
    vector = np.random.default_rng(0).normal(0, 1e-3, length)
    masked, t_enc = _timed(lambda: secagg.mask(vector, 0, clients, 0, 0).astype(np.uint32))
    message = Message("update", 0, "c", blobs={"masked": masked.tobytes()})
    vectors = [masked.astype(np.uint64)] * clients
    _, t_agg = _timed(lambda: secagg.unmask_sum(vectors))
    return {
        "ciphertexts": 0,
        "bytes": len(encode(message)),
        "encrypt_s": t_enc,
        "aggregate_s": t_agg,
        "decrypt_s": 0.0,
    }


def _paillier_chunk(args: tuple[Any, list[float]]) -> list[Any]:
    from federated_audit.crypto import paillier  # optional extra (GPL-3.0)

    public, values = args
    return paillier.encrypt(public, values)


def bench_paillier(length: int, clients: int, workers: int) -> dict[str, Any]:
    from federated_audit.crypto import paillier  # optional extra (GPL-3.0)

    public, private = paillier.keypair(2048)
    values = np.random.default_rng(0).normal(0, 1e-3, length).tolist()
    chunks = [values[i : i + 256] for i in range(0, length, 256)]
    started = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        encrypted = [
            c for part in pool.map(_paillier_chunk, [(public, ch) for ch in chunks]) for c in part
        ]
    t_enc = time.perf_counter() - started
    total, t_agg = _timed(
        lambda: [functools.reduce(operator.add, [c] * clients) for c in encrypted]
    )
    _, t_dec = _timed(lambda: [private.decrypt(c) for c in total])
    return {
        "ciphertexts": length,
        "bytes": length * paillier.ciphertext_bytes(public),
        "encrypt_s": t_enc,
        "encrypt_workers": workers,
        "aggregate_s": t_agg,
        "decrypt_s": t_dec,
    }


def run(clients: int = 6, paillier_workers: int = 16) -> list[dict[str, Any]]:
    torch.manual_seed(0)
    rows: list[dict[str, Any]] = []
    vectors = model_vectors()
    for model, length in vectors.items():
        plain = len(encode(Message("update", 0, "c", tensors={"w": torch.zeros(length)})))
        rows.append({"model": model, "values": length, "scheme": "plaintext", "bytes": plain})
        rows.append(
            {"model": model, "values": length, "scheme": "secagg", **bench_secagg(length, clients)}
        )
        for n in (8192, 16384):
            rows.append(
                {
                    "model": model,
                    "values": length,
                    "scheme": f"ckks N={n}",
                    **bench_ckks(length, n, clients),
                }
            )
    mlp = vectors["mlp (heart)"]
    rows.append(
        {
            "model": "mlp (heart)",
            "values": mlp,
            "scheme": "paillier 2048",
            **bench_paillier(mlp, clients, paillier_workers),
        }
    )
    return rows


def scaling(
    clients: list[int], lengths: dict[str, int], threshold_lengths: dict[str, int]
) -> list[dict[str, Any]]:
    """Cost of the recovering schemes as the number of clients grows, with no dropouts and
    with 10% (at least one) of 8 or more clients dropping out after key sharing
    (t = n // 2 + 1).

    Bytes are all protocol messages of one round (keys, shares, inputs, unmasking or partial
    decryptions; not the model broadcast) divided by n. Client seconds: one client's
    masking or encryption plus its partial decryption; server seconds: unmasking or adding
    and fusing.
    """
    from federated_audit.crypto import secure
    from federated_audit.fl.messages import Channel

    rows: list[dict[str, Any]] = []
    plans = [("bonawitz", lengths), ("threshold-ckks", threshold_lengths)]
    for scheme, models in plans:
        for model, length in models.items():
            for n in clients:
                for dropped in sorted({0, max(1, n // 10)} if n >= 8 else {0}):
                    if dropped and scheme == "threshold-ckks" and n // 2 + 1 > 5:
                        continue  # OpenFHE key-share recovery is limited to threshold 5
                    rows.append(_scaling_row(secure, Channel, scheme, model, length, n, dropped))
    return rows


def _scaling_row(
    secure: Any, channel_type: Any, scheme: str, model: str, length: int, n: int, dropped: int
) -> dict[str, Any]:
    t = n // 2 + 1
    names = [f"c{i}" for i in range(n)]
    survivors = list(range(dropped, n))
    rng = np.random.default_rng(0)
    vectors = {i: np.append(rng.normal(0, 1e-3, length), 1.0 / n) for i in survivors}
    channel = channel_type()
    started = time.perf_counter()
    if scheme == "bonawitz":
        result, seconds = secure.bonawitz_round(channel, names, 0, t, 0, survivors, vectors)
        client_s = seconds["encode_seconds_per_client"]
        server_s = seconds["aggregate_seconds"]
    else:
        from federated_audit.crypto import threshold_ckks

        cc = threshold_ckks.context()
        parties, public_key = threshold_ckks.setup(cc, n, t)
        fhe = (cc, parties, public_key, 0.0)
        result, seconds = secure.threshold_round(channel, names, 0, t, survivors, vectors, fhe)
        client_s = seconds["encode_seconds_per_client"] + seconds["decrypt_seconds_per_client"]
        server_s = seconds["aggregate_seconds"] + seconds["fuse_seconds"]
    wall = time.perf_counter() - started
    expected = np.sum([vectors[i] for i in survivors], axis=0)
    return {
        "scheme": scheme,
        "model": model,
        "values": length,
        "clients": n,
        "threshold": t,
        "dropped": dropped,
        "bytes_per_client": channel.total() / n,
        "client_s": client_s,
        "server_s": server_s,
        "round_s": wall,
        "max_abs_error": float(np.abs(result - expected).max()),
    }
