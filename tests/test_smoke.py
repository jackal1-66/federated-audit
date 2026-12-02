import json
from pathlib import Path

import pytest

from federated_audit import cli

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def test_cli_runs_and_reports_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FEDERATED_AUDIT_HOME", str(tmp_path / "home"))
    assert cli.main(["run", str(CONFIG)]) == 0
    runs = tmp_path / "home" / "runs"
    for variant in ("fedavg", "median", "ckks", "dp"):
        for seed in (0, 1):
            record = json.loads(
                (runs / f"smoke--{variant}" / f"seed{seed}" / "record.json").read_text()
            )
            assert record["final"]["site_macro"]["auc"] > 0.6
    assert cli.main(["run", str(CONFIG)]) == 0  # existing records are skipped, not overwritten
    assert cli.main(["report", "--out", str(tmp_path / "results"), "--resamples", "50"]) == 0
