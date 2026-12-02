"""Run records: everything needed to regenerate a reported number without retraining.

Layout: ``runs/<config name>/seed<k>/record.json`` plus ``predictions.npz`` with the final
test (or validation) scores and labels per site.
"""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from federated_audit import paths
from federated_audit.eval.evaluate import Predictions


def run_dir(name: str, seed: int) -> Path:
    return paths.runs_dir() / name / f"seed{seed}"


def provenance() -> dict[str, Any]:
    src = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("federated-audit", "torch", "numpy", "tenseal", "opacus")
        },
    }


def save(name: str, seed: int, record: dict[str, Any], predictions: Predictions) -> Path:
    out = run_dir(name, seed)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{site}/{kind}": arr
        for site, pair in predictions.items()
        for kind, arr in zip(("scores", "labels"), pair, strict=True)
    }
    tmp = out / "predictions.tmp.npz"
    np.savez_compressed(tmp, allow_pickle=False, **arrays)
    tmp.replace(out / "predictions.npz")
    tmp_json = out / "record.json.tmp"
    tmp_json.write_text(json.dumps(record, indent=1, allow_nan=True))
    tmp_json.replace(out / "record.json")
    return out


def load(name: str, seed: int) -> tuple[dict[str, Any], Predictions]:
    out = run_dir(name, seed)
    record = json.loads((out / "record.json").read_text())
    with np.load(out / "predictions.npz") as z:
        sites = sorted({key.split("/")[0] for key in z.files})
        preds = {s: (z[f"{s}/scores"], z[f"{s}/labels"]) for s in sites}
    return record, preds
