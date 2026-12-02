import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from federated_audit import paths


def test_home_reads_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.home() == tmp_path
    assert paths.runs_dir() == tmp_path / "runs"


def test_home_falls_back_to_xdg_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert paths.home() == tmp_path / "federated-audit"


def test_configure_caches_keeps_user_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    monkeypatch.setenv("HF_HOME", "/somewhere/else")
    monkeypatch.delenv("TORCH_HOME", raising=False)
    paths.configure_caches()
    assert os.environ["HF_HOME"] == "/somewhere/else"
    assert os.environ["TORCH_HOME"] == str(tmp_path / "cache" / "torch")


def test_ensure_writable_creates_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "new"
    monkeypatch.setenv(paths.ENV_VAR, str(root))
    assert paths.ensure_writable() == root
    assert root.is_dir()
    assert list(root.iterdir()) == []


def test_ensure_writable_is_safe_when_called_concurrently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda _: paths.ensure_writable(), range(200)))
    assert results == [tmp_path] * 200
    assert list(tmp_path.iterdir()) == []
