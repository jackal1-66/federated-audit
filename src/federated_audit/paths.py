"""Location of every artefact written outside the repository.

All datasets, checkpoints, run records and caches live under one root directory, read from
the ``FEDERATED_AUDIT_HOME`` environment variable. Library code asks this module for paths
and never builds absolute paths itself.
"""

import os
import tempfile
from pathlib import Path

ENV_VAR = "FEDERATED_AUDIT_HOME"

_CACHE_VARS = {
    "HF_HOME": "hf",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "xdg",
    "PIP_CACHE_DIR": "pip",
}


def home() -> Path:
    """Return the artefact root, defaulting to the per-user data directory."""
    configured = os.environ.get(ENV_VAR)
    if configured:
        return Path(configured).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg_data) / "federated-audit"


def data_dir() -> Path:
    return home() / "data"


def runs_dir() -> Path:
    return home() / "runs"


def checkpoints_dir() -> Path:
    return home() / "checkpoints"


def cache_dir() -> Path:
    return home() / "cache"


def configure_caches() -> None:
    """Point third-party library caches inside the artefact root.

    Variables the user has already set are left alone.
    """
    for var, sub in _CACHE_VARS.items():
        os.environ.setdefault(var, str(cache_dir() / sub))


def ensure_writable() -> Path:
    """Create the artefact root if needed and fail early if it cannot be written."""
    root = home()
    root.mkdir(parents=True, exist_ok=True)
    try:
        # A uniquely named probe: concurrent processes must not delete each other's.
        with tempfile.NamedTemporaryFile(dir=root, prefix=".write-probe-"):
            pass
    except OSError as exc:
        raise RuntimeError(f"{ENV_VAR}={root} is not writable: {exc}") from exc
    return root
