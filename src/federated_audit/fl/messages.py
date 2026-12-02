"""Wire format for every client-server message, with byte accounting.

Layout: an 8-byte little-endian header length, a UTF-8 JSON header, then the payload.
The header lists each tensor (dtype, shape, offset, length) and each opaque blob (offset,
length); the payload is their raw bytes back to back. Decoding validates the header against
the payload before building any tensor, so a malformed message fails with ``MessageError``.
Pickle is deliberately not used: decoding a message must never execute code.
"""

import json
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

Direction = Literal["up", "down"]
MetaValue = int | float | str | bool

_LEN = struct.Struct("<Q")
_MAX_HEADER = 16 * 1024 * 1024

# Wire name -> (torch dtype, numpy dtype). Only these dtypes may cross the wire.
_DTYPES: dict[str, tuple[torch.dtype, type[np.generic]]] = {
    "float16": (torch.float16, np.float16),
    "float32": (torch.float32, np.float32),
    "float64": (torch.float64, np.float64),
    "int64": (torch.int64, np.int64),
    "int32": (torch.int32, np.int32),
    "uint8": (torch.uint8, np.uint8),
    "bool": (torch.bool, np.bool_),
}
_NAMES = {torch_dtype: name for name, (torch_dtype, _) in _DTYPES.items()}


class MessageError(ValueError):
    """A message could not be decoded or failed validation."""


@dataclass
class Message:
    kind: str
    round: int
    sender: str
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    blobs: dict[str, bytes] = field(default_factory=dict)
    meta: dict[str, MetaValue] = field(default_factory=dict)


def encode(msg: Message) -> bytes:
    entries: list[dict[str, object]] = []
    chunks: list[bytes] = []
    offset = 0
    for name, t in msg.tensors.items():
        if t.dtype not in _NAMES:
            raise MessageError(f"unsupported dtype {t.dtype} for tensor {name!r}")
        raw = t.detach().cpu().contiguous().numpy().tobytes()
        entries.append(
            {
                "name": name,
                "type": "tensor",
                "dtype": _NAMES[t.dtype],
                "shape": list(t.shape),
                "offset": offset,
                "length": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
    for name, blob in msg.blobs.items():
        entries.append({"name": name, "type": "blob", "offset": offset, "length": len(blob)})
        chunks.append(blob)
        offset += len(blob)
    header = json.dumps(
        {
            "kind": msg.kind,
            "round": msg.round,
            "sender": msg.sender,
            "meta": msg.meta,
            "entries": entries,
        },
        separators=(",", ":"),
    ).encode()
    return _LEN.pack(len(header)) + header + b"".join(chunks)


def decode(data: bytes) -> Message:
    if len(data) < _LEN.size:
        raise MessageError("message shorter than its length prefix")
    (header_len,) = _LEN.unpack_from(data)
    if header_len > _MAX_HEADER or _LEN.size + header_len > len(data):
        raise MessageError(f"invalid header length {header_len}")
    try:
        header = json.loads(data[_LEN.size : _LEN.size + header_len])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MessageError(f"header is not valid JSON: {exc}") from exc
    payload = memoryview(data)[_LEN.size + header_len :]
    msg = Message(
        kind=_field(header, "kind", str),
        round=_field(header, "round", int),
        sender=_field(header, "sender", str),
        meta=_field(header, "meta", dict),
    )
    end = 0
    for entry in _field(header, "entries", list):
        name = _field(entry, "name", str)
        start, length = _field(entry, "offset", int), _field(entry, "length", int)
        if start != end or length < 0 or start + length > len(payload):
            raise MessageError(f"entry {name!r} lies outside the payload")
        end = start + length
        raw = bytes(payload[start:end])
        if name in msg.tensors or name in msg.blobs:
            raise MessageError(f"duplicate entry {name!r}")
        if _field(entry, "type", str) == "blob":
            msg.blobs[name] = raw
            continue
        dtypes = _DTYPES.get(_field(entry, "dtype", str))
        shape = _field(entry, "shape", list)
        if dtypes is None or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise MessageError(f"invalid dtype or shape for tensor {name!r}")
        np_dtype = np.dtype(dtypes[1])
        if int(np.prod(shape)) * np_dtype.itemsize != length:
            raise MessageError(f"tensor {name!r}: shape and byte length disagree")
        array = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        msg.tensors[name] = torch.from_numpy(array.copy())
    if end != len(payload):
        raise MessageError("trailing bytes after the last entry")
    return msg


def _field[T](obj: object, key: str, kind: type[T]) -> T:
    if not isinstance(obj, dict) or key not in obj:
        raise MessageError(f"header is missing {key!r}")
    value = obj[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise MessageError(f"header field {key!r} has the wrong type")
    return value


@dataclass
class Channel:
    """Passes messages through ``encode``/``decode`` and records their size.

    ``traffic[(round, client, direction)]`` is the total number of bytes sent.
    """

    traffic: dict[tuple[int, str, Direction], int] = field(default_factory=lambda: defaultdict(int))

    def send(self, msg: Message, client: str, direction: Direction) -> Message:
        data = encode(msg)
        self.traffic[(msg.round, client, direction)] += len(data)
        return decode(data)

    def total(self, direction: Direction | None = None) -> int:
        return sum(n for (_, _, d), n in self.traffic.items() if direction in (None, d))
