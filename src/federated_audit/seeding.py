"""Seeding and deterministic execution."""

import hashlib
import os
import random

import numpy as np
import torch


def derive_seed(seed: int, *keys: str | int) -> int:
    """Derive an independent 63-bit seed from a base seed and a path of names.

    The same (seed, keys) always gives the same result, and different keys give
    unrelated streams, so a client's randomness does not depend on how many other
    clients exist or in which order they run.
    """
    text = "/".join(str(k) for k in (seed, *keys))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") >> 1


def generator(seed: int, *keys: str | int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(derive_seed(seed, *keys))
    return g


def seed_everything(seed: int) -> None:
    """Seed global RNGs and request deterministic kernels.

    cuBLAS needs a fixed workspace size to be deterministic; the variable must be set
    before the first CUDA call, so this is called at program start.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 -- for third-party code using the global RNG
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
