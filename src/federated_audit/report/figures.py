"""Figures computed from saved run records (static PNGs for the README).

Colours follow a fixed categorical order; every series also has its own marker and a legend,
so identity never relies on colour alone.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from federated_audit import paths, records
from federated_audit.data import heart
from federated_audit.report.tables import seeds_of

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
EPSILONS = ["inf", "8", "4", "2", "1"]


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _mean_metric(name: str, site: str, metric: str) -> float:
    return float(np.mean([records.load(name, s)[0]["final"][site][metric] for s in seeds_of(name)]))


def dp_utility(out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    x = np.arange(len(EPSILONS))
    for ax, (level, title) in zip(
        axes, [("sample", "Sample-level DP-SGD"), ("client", "Client-level DP-FedAvg")], strict=True
    ):
        for i, site in enumerate(heart.SITES):
            y = [_mean_metric(f"heart-s2-{level}--eps-{e}", site, "auc") for e in EPSILONS]
            ax.plot(
                x, y, color=COLOURS[i], marker=MARKERS[i], markersize=6, linewidth=2, label=site
            )
        ax.set_xticks(x, ["∞", "8", "4", "2", "1"])
        ax.set_xlabel("ε (δ = 1/(10 n) per site; client-level δ = 1e-5)", color=TEXT)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        _style(ax)
    axes[0].set_ylabel("test AUC (mean of 3 seeds)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("Fed-Heart-Disease: utility per hospital vs ε", color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = out / "dp_utility.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def membership(out: Path) -> Path:
    def lira(name: str) -> float:
        return float(
            json.loads((paths.runs_dir() / name / "membership.json").read_text())["attacks"][
                "lira"
            ]["auc"]
        )

    def bound(name: str) -> float:
        return float(
            json.loads((paths.runs_dir() / name / "membership.json").read_text())["bound"]["auc"]
        )

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(EPSILONS))
    series = [
        (
            "logistic, sample-level",
            ["logistic-nodp"] + [f"logistic-sample-eps{e}" for e in EPSILONS[1:]],
        ),
        (
            "logistic, client-level",
            ["logistic-nodp"] + [f"logistic-client-eps{e}" for e in EPSILONS[1:]],
        ),
    ]
    for i, (label, variants) in enumerate(series):
        ax.plot(
            x,
            [lira(f"heart-s2-mia--{v}") for v in variants],
            color=COLOURS[i],
            marker=MARKERS[i],
            markersize=6,
            linewidth=2,
            label=f"LiRA, {label}",
        )
    mlp_x = [0, 1, 4]
    mlp = ["mlp-nodp", "mlp-sample-eps8", "mlp-sample-eps1"]
    ax.plot(
        mlp_x,
        [lira(f"heart-s2-mia--{v}") for v in mlp],
        color=COLOURS[2],
        marker=MARKERS[2],
        markersize=6,
        linewidth=2,
        label="LiRA, overfitting MLP (sample-level)",
    )
    sample = ["logistic-nodp"] + [f"logistic-sample-eps{e}" for e in EPSILONS[1:]]
    ax.plot(
        x,
        [bound(f"heart-s2-mia--{v}") for v in sample],
        color=MUTED,
        linestyle="--",
        linewidth=1.5,
        label="largest AUC allowed by (ε, δ)",
    )
    ax.axhline(0.5, color=MUTED, linewidth=0.8)
    ax.text(-0.25, 0.505, "chance", color=MUTED, fontsize=8, va="bottom")
    ax.set_xticks(x, ["∞", "8", "4", "2", "1"])
    ax.set_xlabel("ε", color=TEXT)
    ax.set_ylabel("membership attack AUC", color=TEXT)
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Measured membership leakage vs the DP bound", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    _style(ax)
    fig.tight_layout()
    path = out / "membership.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def overhead(out: Path) -> Path:
    rows = json.loads((paths.runs_dir() / "he_bench.json").read_text())["rows"]
    models = list(dict.fromkeys(r["model"] for r in rows))
    schemes = [
        ("plaintext", "plaintext"),
        ("secagg", "SecAgg"),
        ("ckks N=8192", "CKKS N=8192"),
        ("paillier 2048", "Paillier 2048"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(models))[::-1]
    for i, (key, label) in enumerate(schemes):
        pts = [(y[models.index(r["model"])], r["bytes"]) for r in rows if r["scheme"] == key]
        ax.scatter(
            [b for _, b in pts],
            [yy + (i - 1.5) * 0.12 for yy, _ in pts],
            color=COLOURS[i],
            marker=MARKERS[i],
            s=40,
            label=label,
            zorder=3,
            edgecolors="white",
            linewidths=1,
        )
    ax.set_xscale("log")
    ax.set_yticks(y, models)
    ax.set_xlabel("bytes per client per round (log scale)", color=TEXT)
    ax.set_title("Communication cost of secure aggregation", color=TEXT, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path = out / "overhead.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


FIGURES = {"dp_utility": dp_utility, "membership": membership, "overhead": overhead}
