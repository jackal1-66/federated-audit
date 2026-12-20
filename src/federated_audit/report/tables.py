"""Markdown tables computed from saved run records.

Three kinds of table:

- ``SiteTable``: one row per run; per-site, site-macro and pooled metric with intervals.
- ``GridTable``: rows x columns of runs, one metric per cell (e.g. methods x alpha).
- ``EfficiencyTable``: rounds and bytes until a run's site-macro metric reaches a target.
- ``MembershipTable``: membership-inference results next to the bound implied by epsilon.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score

from federated_audit import paths, records
from federated_audit.eval import metrics
from federated_audit.eval.bootstrap import Metric, site_intervals


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties get average ranks).

    Equal to sklearn's ``roc_auc_score`` but much cheaper inside a bootstrap loop.
    """
    positives = labels == 1
    n1 = int(positives.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(scores)
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    pred = scores.argmax(1) if scores.ndim == 2 else (scores > 0.5).astype(np.int64)
    return float((pred == labels).mean())


def _balanced_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(balanced_accuracy_score(labels, scores.argmax(1)))


def _brier(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((scores - labels) ** 2))


METRICS: dict[str, Metric] = {
    "auc": auc,
    "accuracy": _accuracy,
    "balanced_accuracy": _balanced_accuracy,
    "brier": _brier,
    "c_index": metrics.concordance_index,
}


def seeds_of(name: str) -> list[int]:
    run = paths.runs_dir() / name
    return sorted(
        int(p.name.removeprefix("seed")) for p in run.glob("seed*") if (p / "record.json").is_file()
    )


def _require(name: str) -> list[int]:
    seeds = seeds_of(name)
    if not seeds:
        raise FileNotFoundError(f"no run records for {name}")
    return seeds


def _cell(value: tuple[float, float, float]) -> str:
    point, low, high = value
    return f"{point:.3f} [{low:.2f}, {high:.2f}]"


def _intervals(name: str, metric: str, resamples: int) -> dict[str, tuple[float, float, float]]:
    preds = [records.load(name, s)[1] for s in _require(name)]
    return site_intervals(METRICS[metric], preds, num_resamples=resamples)


@dataclass(frozen=True)
class SiteTable:
    metric: str
    rows: Sequence[tuple[str, str]]  # (label, run name)
    # add the standard deviation of the site-macro metric over seeds, for runs whose
    # training noise (DP) varies more between seeds than the test-set interval shows
    seed_spread: bool = False

    def runs(self) -> list[str]:
        return [name for _, name in self.rows]

    def render(self, resamples: int) -> str:
        lines: list[str] = []
        sites: list[str] = []
        for label, name in self.rows:
            result = _intervals(name, self.metric, resamples)
            if not sites:
                sites = [k for k in result if k not in ("site_macro", "pooled")]
                spread = " site-macro sd over seeds |" if self.seed_spread else ""
                lines += [
                    "| | " + " | ".join([*sites, "site-macro", "pooled"]) + f" |{spread} seeds |",
                    "|---" * (len(sites) + 4 + self.seed_spread) + "|",
                ]
            cells = [_cell(result[k]) for k in [*sites, "site_macro", "pooled"]]
            if self.seed_spread:
                per_seed = [
                    records.load(name, s)[0]["final"]["site_macro"][self.metric]
                    for s in _require(name)
                ]
                cells.append(f"{np.std(per_seed, ddof=1):.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {len(_require(name))} |")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class GridTable:
    metric: str
    aggregate: str  # "pooled" or "site_macro"
    rows: Sequence[str]
    columns: Sequence[str]
    pattern: str  # run name with {row} and {column} placeholders
    seed_spread: bool = False  # append the standard deviation over seeds to each cell

    def runs(self) -> list[str]:
        return [self.pattern.format(row=r, column=c) for r in self.rows for c in self.columns]

    def _cell(self, name: str, resamples: int) -> str:
        cell = _cell(_intervals(name, self.metric, resamples)[self.aggregate])
        if not self.seed_spread:
            return cell
        per_seed = [
            records.load(name, s)[0]["final"][self.aggregate][self.metric] for s in _require(name)
        ]
        return f"{cell} sd {np.std(per_seed, ddof=1):.3f}"

    def render(self, resamples: int) -> str:
        lines = [
            "| | " + " | ".join(self.columns) + " |",
            "|---" * (len(self.columns) + 1) + "|",
        ]
        for r in self.rows:
            cells = [
                self._cell(self.pattern.format(row=r, column=c), resamples) for c in self.columns
            ]
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class EfficiencyTable:
    metric: str
    target: float
    rows: Sequence[tuple[str, str]]

    def runs(self) -> list[str]:
        return [name for _, name in self.rows]

    def render(self, resamples: int) -> str:
        del resamples
        lines = [
            f"| | rounds to {self.metric} >= {self.target} | bytes to target | "
            "upload per round per client | download per round per client |",
            "|---|---|---|---|---|",
        ]
        for label, name in self.rows:
            rounds, volume = [], []
            for seed in _require(name):
                log = records.load(name, seed)[0]["rounds"]
                total = 0
                reached = None
                for entry in log:
                    total += entry["bytes_up"] + entry["bytes_down"]
                    value = entry.get("metrics", {}).get("site_macro", {}).get(self.metric)
                    if value is not None and value >= self.target:
                        reached = entry["round"] + 1
                        break
                if reached is not None:
                    rounds.append(reached)
                    volume.append(total)
            first = records.load(name, _require(name)[0])[0]["rounds"][0]
            clients = len(first["clients"])
            n_seeds = len(_require(name))
            reach = (
                f"{np.mean(rounds):.1f} ({len(rounds)}/{n_seeds} seeds)"
                if rounds
                else "not reached"
            )
            vol = f"{np.mean(volume) / 1e3:.1f} kB" if volume else "-"
            lines.append(
                f"| {label} | {reach} | {vol} | {first['bytes_up'] / clients:.0f} B | "
                f"{first['bytes_down'] / clients:.0f} B |"
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class MembershipTable:
    rows: Sequence[tuple[str, str]]  # (label, run name with membership.json)

    def runs(self) -> list[str]:
        return [name for _, name in self.rows]

    def available(self) -> list[str]:
        return [n for n in self.runs() if (paths.runs_dir() / n / "membership.json").is_file()]

    def render(self, resamples: int) -> str:
        del resamples
        lines = [
            "| | epsilon | loss AUC | LiRA AUC | LiRA TPR @ 1% FPR | LiRA TPR @ 5% FPR "
            "| bound AUC | bound TPR @ 1% | bound TPR @ 5% |",
            "|---" * 9 + "|",
        ]
        for label, name in self.rows:
            r = json.loads((paths.runs_dir() / name / "membership.json").read_text())
            lira, loss, bound = r["attacks"]["lira"], r["attacks"]["loss"], r["bound"]
            eps = "inf" if r["epsilon"] == float("inf") else f"{r['epsilon']:.2f}"
            lines.append(
                f"| {label} | {eps} | {loss['auc']:.3f} | {lira['auc']:.3f} | "
                f"{lira['tpr_at_1pct']:.3f} | {lira['tpr_at_5pct']:.3f} | {bound['auc']:.3f} | "
                f"{bound['tpr_at_1pct']:.3f} | {bound['tpr_at_5pct']:.3f} |"
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class AuditTable(MembershipTable):
    """Proven epsilon next to the epsilon the LiRA attack demonstrates (attacks/audit.py)."""

    def render(self, resamples: int) -> str:
        del resamples
        from federated_audit.attacks import audit, membership

        lines = [
            "| | proven epsilon | delta | LiRA AUC | demonstrated epsilon (heuristic lower "
            "bound) | TPR lower | FPR upper |",
            "|---" * 7 + "|",
        ]
        for label, name in self.rows:
            run = paths.runs_dir() / name
            r = json.loads((run / "membership.json").read_text())
            data = np.load(run / "membership.npz")
            phi, member = data["phi"], data["member"]
            scores = np.concatenate(
                [membership.lira_scores(phi, member, t) for t in range(r["targets"])]
            )
            truth = np.concatenate([member[t] for t in range(r["targets"])])
            result = audit.epsilon_lower_bound(scores, truth, delta=r["delta"])
            eps = "inf" if r["epsilon"] == float("inf") else f"{r['epsilon']:.2f}"
            delta = f"{r['delta']:.1e}" if r["delta"] > 0 else "-"
            # with no informative threshold the rates belong to an arbitrary one: omit them
            rates = (
                f"{result.tpr_lower:.3f} | {result.fpr_upper:.3f}"
                if result.epsilon_lower > 0
                else "- | -"
            )
            lines.append(
                f"| {label} | {eps} | {delta} | {r['attacks']['lira']['auc']:.3f} | "
                f"{result.epsilon_lower:.2f} | {rates} |"
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class OverheadTable:
    """Secure-aggregation overhead from ``runs/he_bench.json``."""

    def runs(self) -> list[str]:
        return []

    def available(self) -> bool:
        return (paths.runs_dir() / "he_bench.json").is_file()

    def render(self, resamples: int) -> str:
        del resamples
        data = json.loads((paths.runs_dir() / "he_bench.json").read_text())
        plain = {r["model"]: r["bytes"] for r in data["rows"] if r["scheme"] == "plaintext"}
        lines = [
            "| model | values | scheme | ciphertexts | bytes per client per round | x plaintext "
            "| encrypt (1 client) | aggregate (all clients) | decrypt |",
            "|---" * 9 + "|",
        ]
        for r in data["rows"]:
            lines.append(
                f"| {r['model']} | {r['values']:,} | {r['scheme']} | {r.get('ciphertexts', '-')} | "
                f"{_size(r['bytes'])} | {r['bytes'] / plain[r['model']]:.1f} | "
                + " | ".join(_seconds(r, k) for k in ("encrypt_s", "aggregate_s", "decrypt_s"))
                + " |"
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ScalingTable:
    """Cost of dropout-tolerant secure aggregation from ``runs/secure_scaling.json``."""

    def runs(self) -> list[str]:
        return []

    def available(self) -> bool:
        return (paths.runs_dir() / "secure_scaling.json").is_file()

    def render(self, resamples: int) -> str:
        del resamples
        data = json.loads((paths.runs_dir() / "secure_scaling.json").read_text())
        lines = [
            "| scheme | model | values | clients | t | dropped | bytes per client | client "
            "| server | max abs error |",
            "|---" * 10 + "|",
        ]
        for r in data["rows"]:
            lines.append(
                f"| {r['scheme']} | {r['model']} | {r['values']:,} | {r['clients']} | "
                f"{r['threshold']} | {r['dropped']} | {_size(round(r['bytes_per_client']))} | "
                f"{_seconds(r, 'client_s')} | {_seconds(r, 'server_s')} | "
                f"{r['max_abs_error']:.1e} |"
            )
        return "\n".join(lines) + "\n"


def _seconds(row: dict[str, Any], key: str) -> str:
    return f"{row[key]:.3f} s" if key in row else "-"


def _size(n: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} B"


@dataclass(frozen=True)
class InversionTable:
    """Gradient-inversion quality from ``runs/inversion.json`` (mean and std over trials)."""

    def runs(self) -> list[str]:
        return []

    def available(self) -> bool:
        return (paths.runs_dir() / "inversion.json").is_file()

    def render(self, resamples: int) -> str:
        del resamples
        data = json.loads((paths.runs_dir() / "inversion.json").read_text())
        settings = list(dict.fromkeys(r["setting"] for r in data["rows"]))
        lines = [
            "| batch size | " + " | ".join(settings) + " |",
            "|---" * (len(settings) + 1) + "|",
        ]
        for b in data["batch_sizes"]:
            cells = []
            for s in settings:
                rows = [r for r in data["rows"] if r["batch"] == b and r["setting"] == s]
                psnr = [r["psnr"] for r in rows]
                ssim = [r["ssim"] for r in rows]
                cells.append(
                    f"{np.mean(psnr):.1f} ± {np.std(psnr):.1f} dB, "
                    f"SSIM {np.mean(ssim):.2f} ± {np.std(ssim):.2f}"
                )
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


def _mean_sd(values: list[float]) -> str:
    """Mean, with the sample standard deviation over seeds when there is more than one."""
    mean = f"{np.mean(values):.3f}"
    return mean if len(values) < 2 else f"{mean} ± {np.std(values, ddof=1):.3f}"


@dataclass(frozen=True)
class BackdoorTable:
    """Attack success rate and clean utility per (attack, aggregator) run."""

    rows: Sequence[tuple[str, str, str]]  # (attack label, aggregator label, run name)

    def runs(self) -> list[str]:
        return [name for _, _, name in self.rows]

    def render(self, resamples: int) -> str:
        del resamples
        lines = [
            "| attack | aggregator | attack success rate | site-macro balanced accuracy | seeds |",
            "|---|---|---|---|---|",
        ]
        for attack, aggregator, name in self.rows:
            finals = [records.load(name, s)[0]["final"] for s in _require(name)]
            asr = _mean_sd([f["attack"]["asr"] for f in finals])
            acc = _mean_sd([f["site_macro"]["balanced_accuracy"] for f in finals])
            lines.append(f"| {attack} | {aggregator} | {asr} | {acc} | {len(finals)} |")
        return "\n".join(lines) + "\n"


Table = (
    SiteTable
    | GridTable
    | EfficiencyTable
    | MembershipTable
    | AuditTable
    | OverheadTable
    | ScalingTable
    | InversionTable
    | BackdoorTable
)
