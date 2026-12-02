import json
import struct

import pytest
import torch

from federated_audit.fl.messages import Channel, Message, MessageError, decode, encode


def _sample() -> Message:
    return Message(
        kind="update",
        round=3,
        sender="site-a",
        tensors={
            "w": torch.randn(5, 7),
            "b": torch.arange(4, dtype=torch.int64),
            "h": torch.randn(3).half(),
            "mask": torch.tensor([True, False]),
        },
        blobs={"ct": b"\x00\x01ciphertext"},
        meta={"num_samples": 42, "loss": 0.25, "note": "x", "flag": True},
    )


def test_round_trip_is_exact() -> None:
    msg = _sample()
    out = decode(encode(msg))
    assert (out.kind, out.round, out.sender, out.meta) == (
        msg.kind,
        msg.round,
        msg.sender,
        msg.meta,
    )
    assert out.blobs == msg.blobs
    for name, t in msg.tensors.items():
        assert out.tensors[name].dtype == t.dtype
        assert torch.equal(out.tensors[name], t)


def test_size_is_prefix_plus_header_plus_raw_bytes() -> None:
    n = 1000
    msg = Message("update", 0, "a", tensors={"w": torch.zeros(n)}, blobs={"c": b"x" * 37})
    data = encode(msg)
    (header_len,) = struct.unpack_from("<Q", data)
    assert len(data) == 8 + header_len + 4 * n + 37
    header = json.loads(data[8 : 8 + header_len])
    assert [e["length"] for e in header["entries"]] == [4 * n, 37]


def test_channel_counts_bytes_per_round_client_and_direction() -> None:
    ch = Channel()
    down = Message("model", 1, "server", tensors={"w": torch.zeros(10)})
    up = Message("update", 1, "a", tensors={"w": torch.zeros(10)}, meta={"n": 5})
    ch.send(down, "a", "down")
    ch.send(down, "b", "down")
    ch.send(up, "a", "up")
    assert ch.traffic[(1, "a", "down")] == len(encode(down))
    assert ch.traffic[(1, "a", "up")] == len(encode(up))
    assert ch.total("down") == 2 * len(encode(down))
    assert ch.total() == 2 * len(encode(down)) + len(encode(up))


def _tamper(data: bytes, edit: dict[str, object]) -> bytes:
    (header_len,) = struct.unpack_from("<Q", data)
    header = json.loads(data[8 : 8 + header_len])
    header["entries"][0].update(edit)
    new = json.dumps(header).encode()
    return struct.pack("<Q", len(new)) + new + data[8 + header_len :]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d[:4],
        lambda d: d[:-1],
        lambda d: d + b"\x00",
        lambda d: struct.pack("<Q", 10**12) + d[8:],
        lambda d: _tamper(d, {"shape": [3, 3]}),
        lambda d: _tamper(d, {"dtype": "object"}),
        lambda d: _tamper(d, {"offset": 4}),
        lambda d: _tamper(d, {"shape": [-20, -1]}),
    ],
)
def test_malformed_messages_are_rejected(corrupt: object) -> None:
    data = encode(Message("update", 0, "a", tensors={"w": torch.zeros(2, 4)}))
    with pytest.raises(MessageError):
        decode(corrupt(data))  # type: ignore[operator]


def test_unsupported_dtype_is_rejected_on_encode() -> None:
    with pytest.raises(MessageError):
        encode(Message("update", 0, "a", tensors={"w": torch.zeros(2, dtype=torch.complex64)}))
