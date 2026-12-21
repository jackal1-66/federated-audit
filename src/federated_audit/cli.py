"""Command-line entry point.

federated-audit prepare {heart,isic2019,tcga_brca}   download and preprocess a dataset
federated-audit run <config> [--jobs N]    run every variant and seed, save run records
federated-audit tune <config> --metric M   run a validation-only grid and rank it
federated-audit report                     regenerate tables from saved run records
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from federated_audit import paths

if TYPE_CHECKING:
    from federated_audit.config import ExperimentConfig
    from federated_audit.deploy.transport import MqttNode


def _run_one(raw: dict[str, Any], seed: int) -> str:
    from federated_audit import experiment, records
    from federated_audit.config import ExperimentConfig

    cfg = ExperimentConfig.model_validate(raw)
    record, preds = experiment.run(cfg, seed)
    record["provenance"] = records.provenance()
    records.save(cfg.name, seed, record, preds)
    summary = ", ".join(f"{k}={v:.4f}" for k, v in record["final"]["site_macro"].items())
    return f"{cfg.name} seed={seed}: site-macro {summary} ({record['wall_seconds']:.1f}s)"


def _hide_gpu() -> None:
    # PyTorch's Adam queries the CUDA stream on every step when a GPU is visible, even for CPU
    # tensors, so each CPU worker would create a CUDA context and fail when the GPU is full.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _run_configs(
    path: Path, seeds: list[int] | None, force: bool, jobs: int, only: list[str] | None = None
) -> list[Any]:
    from federated_audit import config, records

    configs = [c for c in config.load(path) if not only or any(o in c.name for o in only)]
    tasks = []
    for cfg in configs:
        for seed in seeds or cfg.seeds:
            if (records.run_dir(cfg.name, seed) / "record.json").exists() and not force:
                print(f"{cfg.name} seed={seed}: record exists, skipped (use --force to rerun)")
                continue
            tasks.append((cfg.model_dump(mode="json"), seed))
    cpu_only = all(c.device == "cpu" for c in configs)
    if jobs == 1:
        if cpu_only:
            _hide_gpu()
        for raw, seed in tasks:
            print(_run_one(raw, seed), flush=True)
    else:
        with ProcessPoolExecutor(jobs, initializer=_hide_gpu if cpu_only else None) as pool:
            for line in pool.map(_run_one, *zip(*tasks, strict=True)) if tasks else []:
                print(line, flush=True)
    return configs


def _run(args: argparse.Namespace) -> int:
    _run_configs(args.config, args.seed, args.force, args.jobs, args.only)
    return 0


def _tune(args: argparse.Namespace) -> int:
    from federated_audit import config, records
    from federated_audit.report.tables import seeds_of

    configs = config.load(args.config)
    if any(c.validation_fraction is None for c in configs):
        print("tune: every variant must set validation_fraction (test data is never used)")
        return 2
    # the table is named after the config file, which need not be unique across datasets;
    # refuse before training rather than overwrite another experiment's table
    out = args.out / f"tuning_{args.config.stem}.md"
    if out.exists() and not any(f"| {c.name} |" in out.read_text() for c in configs):
        print(f"tune: {out} holds another experiment's table; rename {args.config.name}")
        return 2
    _run_configs(args.config, None, args.force, args.jobs)
    rows = []
    for cfg in configs:
        values = [
            records.load(cfg.name, s)[0]["final"]["site_macro"][args.metric]
            for s in seeds_of(cfg.name)
        ]
        rows.append((float(np.mean(values)), float(np.std(values)), cfg.name))
    rows.sort(reverse=True)
    lines = [
        f"Validation site-macro {args.metric} (mean and std over seeds), best first.\n",
        "| variant | mean | std |",
        "|---|---|---|",
        *[f"| {name} | {mean:.4f} | {std:.4f} |" for mean, std, name in rows],
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"best: {rows[0][2]} ({rows[0][0]:.4f}); table in {out}")
    return 0


def _membership(args: argparse.Namespace) -> int:
    from federated_audit import config, paths
    from federated_audit.attacks import membership_experiment

    for cfg in config.load(args.config):
        if (paths.runs_dir() / cfg.name / "membership.json").exists() and not args.force:
            print(f"{cfg.name}: membership results exist, skipped (use --force to rerun)")
            continue
        s = membership_experiment.run(cfg, args.models, args.targets, args.jobs)
        lira, bound = s["attacks"]["lira"], s["bound"]
        print(
            f"{cfg.name}: eps={s['epsilon']:.2f} LiRA AUC {lira['auc']:.3f} "
            f"TPR@1% {lira['tpr_at_1pct']:.3f} (bound AUC {bound['auc']:.3f}, "
            f"TPR@1% {bound['tpr_at_1pct']:.3f})",
            flush=True,
        )
    return 0


def _he_bench(args: argparse.Namespace) -> int:
    import json

    from federated_audit import records
    from federated_audit.crypto import benchmark

    rows = benchmark.run(clients=args.clients, paillier_workers=args.workers)
    out = paths.runs_dir() / "he_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"clients": args.clients, "rows": rows, "provenance": records.provenance()}, indent=1
        )
    )
    for r in rows:
        print(f"{r['model']:28s} {r['scheme']:14s} {r['bytes'] / 1e6:10.3f} MB")
    print(f"written to {out}")
    return 0


def _scaling_bench(args: argparse.Namespace) -> int:
    import json

    from federated_audit import records
    from federated_audit.crypto import benchmark

    vectors = benchmark.model_vectors()
    lengths = {m: vectors[m] for m in ("mlp (heart)", "efficientnet-b0, lora r=4")}
    rows = benchmark.scaling(
        args.clients, lengths, {"mlp (heart)": vectors["mlp (heart)"]} if args.threshold else {}
    )
    out = paths.runs_dir() / "secure_scaling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "provenance": records.provenance()}, indent=1))
    for r in rows:
        print(
            f"{r['scheme']:15s} {r['model']:26s} n={r['clients']:3d} dropped={r['dropped']:2d} "
            f"{r['bytes_per_client'] / 1e6:9.3f} MB/client {r['client_s']:8.3f} s client "
            f"{r['server_s']:8.3f} s server"
        )
    print(f"written to {out}")
    return 0


def _inversion(args: argparse.Namespace) -> int:
    import torch

    from federated_audit.attacks import inversion_experiment

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = inversion_experiment.run(
        args.batch, args.trials, args.iterations, device, args.out / "figures"
    )
    for row in res["rows"]:
        print(
            f"batch {row['batch']:2d} trial {row['trial']} {row['setting']:10s} "
            f"PSNR {row['psnr']:6.2f} SSIM {row['ssim']:.3f}",
            flush=True,
        )
    return 0


def _single(path: Path) -> "ExperimentConfig":
    from federated_audit import config

    configs = config.load(path)
    if len(configs) != 1:
        raise SystemExit(f"{path}: deployment needs a config without a grid")
    return configs[0]


def _node(args: argparse.Namespace, name: str) -> "MqttNode":
    from federated_audit.deploy.transport import MqttNode

    host, port = args.broker.rsplit(":", 1)
    return MqttNode(name, host, int(port), args.pki)


def _serve(args: argparse.Namespace) -> int:
    import json

    from federated_audit import records
    from federated_audit.deploy import node
    from federated_audit.fl.client import pack
    from federated_audit.fl.messages import Message, encode

    cfg = _single(args.config)
    seed = cfg.seeds[0]
    mqtt = _node(args, "server")
    try:
        state, log = node.serve(cfg, args.sites, mqtt, seed, args.timeout)
    finally:
        mqtt.close()
    out = paths.runs_dir() / f"{cfg.name}--deployed" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_model.bin").write_bytes(
        encode(Message("model", cfg.rounds, "server", tensors=pack(state, "model/")))
    )
    (out / "deploy.json").write_text(
        json.dumps(
            {
                "config": cfg.model_dump(mode="json"),
                "sites": args.sites,
                "rounds": log,
                "provenance": records.provenance(),
            },
            indent=1,
        )
    )
    total = sum(e["seconds"] for e in log)
    print(f"{cfg.name}: {cfg.rounds} rounds in {total:.1f} s; final model in {out}")
    return 0


def _join(args: argparse.Namespace) -> int:
    from federated_audit.deploy import node

    cfg = _single(args.config)
    mqtt = _node(args, args.site)
    try:
        rounds = node.join(cfg, args.site, mqtt, cfg.seeds[0], args.timeout)
    finally:
        mqtt.close()
    print(f"{args.site}: served {rounds} rounds")
    return 0


def _flower(args: argparse.Namespace) -> int:
    from federated_audit.deploy import flower

    cfg = _single(args.config)
    out = paths.runs_dir() / f"{cfg.name}--flower-{args.strategy}" / f"seed{cfg.seeds[0]}"
    out.mkdir(parents=True, exist_ok=True)
    flower.run(cfg, args.strategy, out / "final_model.bin")
    print(f"{cfg.name}: Flower run ({args.strategy} aggregation) saved in {out}")
    return 0


def _deploy_check(args: argparse.Namespace) -> int:
    import numpy as np

    from federated_audit import experiment, records, registry
    from federated_audit.eval.evaluate import evaluate
    from federated_audit.fl.client import unpack
    from federated_audit.fl.messages import decode

    cfg = _single(args.config)
    seed = cfg.seeds[0]
    source = paths.runs_dir() / f"{cfg.name}--{args.source}" / f"seed{seed}" / "final_model.bin"
    state = unpack(decode(source.read_bytes()).tensors, "model/")
    data = registry.dataset(cfg.dataset, "site")
    model = registry.model_fn(cfg.model, data)()
    model.load_state_dict(state)
    scores, preds = evaluate(model, data.sites, data.task, experiment.device_for(cfg))
    _, simulated = records.load(cfg.name, seed)
    gap = max(float(np.abs(preds[s][0] - simulated[s][0]).max()) for s in simulated)
    print(f"deployed model: site-macro {scores['site_macro']}")
    print(f"largest difference from the simulated run's test predictions: {gap:.3g}")
    return 0 if gap <= args.tolerance else 1


def _prepare(args: argparse.Namespace) -> int:
    from federated_audit.data import heart, isic, tcga_brca

    target = paths.data_dir() / args.dataset
    if args.dataset == "heart":
        heart.prepare(target)
    elif args.dataset == "tcga_brca":
        tcga_brca.prepare(target)
    else:
        isic.prepare(target, workers=args.workers)
    print(f"{args.dataset} ready in {target}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from federated_audit.report import spec, tables

    args.out.mkdir(parents=True, exist_ok=True)
    for name, report in spec.REPORTS.items():
        if args.only and name not in args.only:
            continue
        if isinstance(
            report.table, tables.OverheadTable | tables.InversionTable | tables.ScalingTable
        ):
            missing = [] if report.table.available() else ["a benchmark result file"]
        elif isinstance(report.table, tables.MembershipTable):
            missing = sorted(set(report.table.runs()) - set(report.table.available()))
        else:
            missing = [run for run in report.table.runs() if not tables.seeds_of(run)]
        if missing:
            print(f"{name}: skipped, no records for {len(missing)} run(s), e.g. {missing[0]}")
            continue
        body = report.table.render(args.resamples)
        (args.out / f"{name}.md").write_text(report.caption + "\n\n" + body)
        print(f"{name}: written to {args.out / (name + '.md')}")
    from federated_audit.report import figures

    (args.out / "figures").mkdir(exist_ok=True)
    for name, draw in figures.FIGURES.items():
        try:
            print(f"figure {name}: written to {draw(args.out / 'figures')}")
        except FileNotFoundError as exc:
            print(f"figure {name}: skipped, missing records ({exc.filename})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="federated-audit")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a config (all grid variants and seeds)")
    run.add_argument("config", type=Path)
    run.add_argument("--seed", type=int, action="append", help="override the config's seeds")
    run.add_argument("--force", action="store_true", help="overwrite existing records")
    run.add_argument("--jobs", type=int, default=1, help="runs executed in parallel")
    run.add_argument("--only", action="append", help="run only variants whose name contains this")
    run.set_defaults(func=_run)

    tune = sub.add_parser("tune", help="run a validation-only grid and rank its variants")
    tune.add_argument("config", type=Path)
    tune.add_argument("--metric", default="auc")
    tune.add_argument("--force", action="store_true")
    tune.add_argument("--jobs", type=int, default=1)
    tune.add_argument("--out", type=Path, default=Path("results"))
    tune.set_defaults(func=_tune)

    mia = sub.add_parser("membership", help="train shadow models and run membership attacks")
    mia.add_argument("config", type=Path)
    mia.add_argument("--models", type=int, default=32, help="models trained per variant")
    mia.add_argument("--targets", type=int, default=4, help="models attacked (others are shadows)")
    mia.add_argument("--jobs", type=int, default=8)
    mia.add_argument("--force", action="store_true")
    mia.set_defaults(func=_membership)

    bench = sub.add_parser("he-bench", help="measure secure-aggregation overhead per model")
    bench.add_argument("--clients", type=int, default=6)
    bench.add_argument("--workers", type=int, default=16, help="processes for Paillier encryption")
    bench.set_defaults(func=_he_bench)

    scale = sub.add_parser("scaling-bench", help="cost of dropout-tolerant secure aggregation")
    scale.add_argument("--clients", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    scale.add_argument(
        "--no-threshold", dest="threshold", action="store_false", help="skip threshold CKKS"
    )
    scale.set_defaults(func=_scaling_bench)

    inv = sub.add_parser("inversion", help="gradient inversion of ISIC client updates")
    inv.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16])
    inv.add_argument("--trials", type=int, default=4)
    inv.add_argument("--iterations", type=int, default=2000)
    inv.add_argument("--out", type=Path, default=Path("results"))
    inv.set_defaults(func=_inversion)

    for name, func, help_ in (
        ("serve", _serve, "run the federated server over MQTT"),
        ("join", _join, "run one client over MQTT"),
    ):
        cmd = sub.add_parser(name, help=help_)
        cmd.add_argument("config", type=Path)
        cmd.add_argument("--broker", default="broker:8883")
        cmd.add_argument("--pki", type=Path, default=Path("/pki"))
        cmd.add_argument("--timeout", type=float, default=600.0)
        cmd.set_defaults(func=func)
        if name == "serve":
            cmd.add_argument("--sites", nargs="+", required=True)
        else:
            cmd.add_argument("--site", required=True)
    check = sub.add_parser("deploy-check", help="compare a deployed run with its simulation")
    check.add_argument("config", type=Path)
    check.add_argument("--tolerance", type=float, default=0.0)
    check.add_argument(
        "--source", default="deployed", choices=["deployed", "flower-audit", "flower-flower"]
    )
    fl = sub.add_parser("flower", help="train a config inside Flower's simulation engine")
    fl.add_argument("config", type=Path)
    fl.add_argument("--strategy", choices=["audit", "flower"], default="audit")
    fl.set_defaults(func=_flower)
    check.set_defaults(func=_deploy_check)

    prep = sub.add_parser("prepare", help="download and preprocess a dataset")
    prep.add_argument("dataset", choices=["heart", "isic2019", "tcga_brca"])
    prep.add_argument("--workers", type=int, default=16)
    prep.set_defaults(func=_prepare)

    rep = sub.add_parser("report", help="regenerate tables from saved run records")
    rep.add_argument("--out", type=Path, default=Path("results"))
    rep.add_argument("--resamples", type=int, default=1000)
    rep.add_argument("--only", action="append", help="regenerate only these tables")
    rep.set_defaults(func=_report)

    args = parser.parse_args(argv)
    paths.ensure_writable()
    paths.configure_caches()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
