"""Command-line entry point: ``federated-audit run <config>``."""

import argparse
import sys
from pathlib import Path

from federated_audit import paths


def _run(args: argparse.Namespace) -> int:
    from federated_audit import config, experiment, records

    cfg = config.load(args.config)
    seeds = args.seed or cfg.seeds
    for seed in seeds:
        out = records.run_dir(cfg.name, seed)
        if (out / "record.json").exists() and not args.force:
            print(f"{out} exists; skipping (use --force to rerun)")
            continue
        record, preds = experiment.run(cfg, seed)
        record["provenance"] = records.provenance()
        records.save(cfg.name, seed, record, preds)
        pooled = record["final"]["pooled"]
        summary = ", ".join(f"{k}={v:.4f}" for k, v in pooled.items())
        print(f"{cfg.name} seed={seed}: pooled {summary} ({record['wall_seconds']:.1f}s)")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from federated_audit.data import heart, isic

    target = paths.data_dir() / args.dataset
    if args.dataset == "heart":
        heart.prepare(target)
    else:
        isic.prepare(target, workers=args.workers)
    print(f"{args.dataset} ready in {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="federated-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run an experiment config and save run records")
    run.add_argument("config", type=Path)
    run.add_argument("--seed", type=int, action="append", help="override the config's seeds")
    run.add_argument("--force", action="store_true", help="overwrite existing records")
    run.set_defaults(func=_run)
    prep = sub.add_parser("prepare", help="download and preprocess a dataset")
    prep.add_argument("dataset", choices=["heart", "isic2019"])
    prep.add_argument("--workers", type=int, default=16)
    prep.set_defaults(func=_prepare)

    args = parser.parse_args(argv)
    paths.ensure_writable()
    paths.configure_caches()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
