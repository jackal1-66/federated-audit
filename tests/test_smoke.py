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


def test_tune_refuses_to_overwrite_another_experiments_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FEDERATED_AUDIT_HOME", str(tmp_path / "home"))
    config = tmp_path / "tune-x.yaml"
    config.write_text(
        "name: mine\ndataset: {name: synthetic}\nmodel: {name: logistic}\nrounds: 1\n"
        "local: {steps: 1}\nseeds: [0]\nvalidation_fraction: 0.2\ndevice: cpu\n"
    )
    out = tmp_path / "results"
    out.mkdir()
    table = out / "tuning_tune-x.md"
    table.write_text("| other-experiment--a | 0.9 | 0.0 |\n")
    assert cli.main(["tune", str(config), "--out", str(out)]) == 2
    assert table.read_text() == "| other-experiment--a | 0.9 | 0.0 |\n"  # untouched
    assert not (tmp_path / "home" / "runs" / "mine").exists()  # refused before training
    table.unlink()
    assert cli.main(["tune", str(config), "--out", str(out)]) == 0
    assert "| mine |" in table.read_text()
    assert cli.main(["tune", str(config), "--out", str(out)]) == 0  # its own table: rewritten
