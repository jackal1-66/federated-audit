import pytest
from pydantic import ValidationError

from federated_audit.config import ExperimentConfig
from federated_audit.crypto import ckks, secagg
from federated_audit.experiment import run

ROUNDS = 5


def _config(**extra: object) -> ExperimentConfig:
    raw: dict[str, object] = {
        "name": "secure",
        "dataset": {"name": "synthetic"},
        "model": {"name": "logistic"},
        "rounds": ROUNDS,
        "local": {"steps": 5, "batch_size": 16, "lr": 0.1},
        "device": "cpu",
    }
    raw.update(extra)
    return ExperimentConfig.model_validate(raw)


@pytest.fixture(scope="module")
def plaintext() -> dict[str, object]:
    return run(_config(), 0)[0]


def _auc(record: dict[str, object]) -> float:
    return float(record["final"]["site_macro"]["auc"])  # type: ignore[index]


def test_ckks_fedavg_matches_plaintext_within_the_noise_bound(plaintext: dict[str, object]) -> None:
    record, _ = run(_config(encryption={"scheme": "ckks"}), 0)
    bound = 3 * ckks.fresh_noise_bound(ckks.CKKSParams())  # 3 clients
    assert all(e["max_abs_error"] <= bound for e in record["rounds"])
    assert _auc(record) == pytest.approx(_auc(plaintext), abs=1e-4)
    up = record["rounds"][0]["bytes_up"] / 3
    assert 100_000 < up < 400_000  # one ciphertext per client for 11 parameters


def test_secagg_fedavg_matches_plaintext_within_fixed_point_error(
    plaintext: dict[str, object],
) -> None:
    record, _ = run(_config(encryption={"scheme": "secagg"}), 0)
    bound = 3 / 2 ** (secagg.FRACTION_BITS + 1)
    assert all(e["max_abs_error"] <= bound for e in record["rounds"])
    assert _auc(record) == pytest.approx(_auc(plaintext), abs=1e-4)


@pytest.mark.parametrize("name", ["median", "krum", "trimmed_mean", "fedopt", "scaffold"])
def test_aggregators_needing_plaintext_are_rejected_with_encryption(name: str) -> None:
    with pytest.raises(ValidationError, match="not available with encryption"):
        _config(aggregator={"name": name}, encryption={"scheme": "ckks"})


def test_client_side_clipping_does_not_stop_an_attacker_who_skips_it(
    plaintext: dict[str, object],
) -> None:
    attack = {"kind": "sign_flip", "clients": ["site0"], "scale": 10.0}
    enc = {"scheme": "ckks", "client_clip": 0.05}
    attacked = run(_config(attack=attack, encryption=enc), 0)[0]
    assert _auc(attacked) < _auc(plaintext) - 0.2


def test_bonawitz_without_dropouts_equals_pairwise_masking() -> None:
    masked = run(_config(encryption={"scheme": "secagg"}), 0)[0]
    full = run(_config(encryption={"scheme": "bonawitz"}), 0)[0]
    assert _auc(full) == pytest.approx(_auc(masked), abs=1e-6)
    assert all(e["max_abs_error"] < 1e-8 for e in full["rounds"])
    assert full["final"]["encryption"]["threshold"] == 2  # majority of 3


def test_bonawitz_recovers_dropouts_and_aborts_below_the_threshold() -> None:
    enc = {"scheme": "bonawitz", "threshold": 3, "dropout": 0.4}
    record = run(_config(encryption=enc), 0)[0]
    rounds = record["rounds"]
    assert any(e.get("aborted") for e in rounds)
    assert all(e["survivors"] < 3 for e in rounds if e.get("aborted"))
    assert all(e["max_abs_error"] < 1e-8 for e in rounds if not e.get("aborted"))


def test_threshold_ckks_matches_bonawitz_under_the_same_dropouts() -> None:
    pytest.importorskip("openfhe")
    enc = {"dropout": 0.3}
    a = run(_config(encryption={"scheme": "bonawitz", **enc}), 0)[0]
    b = run(_config(encryption={"scheme": "threshold-ckks", **enc}), 0)[0]
    assert [e["survivors"] for e in a["rounds"]] == [e["survivors"] for e in b["rounds"]]
    assert _auc(a) == pytest.approx(_auc(b), abs=1e-6)


def test_distributed_dp_records_an_untrusted_server_guarantee() -> None:
    enc = {"scheme": "bonawitz", "distributed_dp": {"epsilon": 4.0, "max_norm": 0.5}}
    record = run(_config(encryption=enc), 0)[0]
    privacy = record["final"]["privacy"]
    assert privacy["server_trusted"] is False
    assert privacy["epsilon"] <= 4.0
    assert all(e["noise_rms"] > 0 for e in record["rounds"])


@pytest.mark.parametrize(
    ("enc", "match"),
    [
        ({"scheme": "ckks", "dropout": 0.1}, "need scheme bonawitz"),
        ({"scheme": "secagg", "threshold": 2}, "need scheme bonawitz"),
        (
            {"scheme": "threshold-ckks", "distributed_dp": {"epsilon": 1, "max_norm": 1}},
            "distributed_dp needs scheme bonawitz",
        ),
    ],
)
def test_recovery_options_are_validated(enc: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _config(encryption=enc)
