"""Command line interface for SimuScan-Drift."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .configuration import DriftConfig, load_config
from .training import PRESETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_BANK = PROJECT_ROOT / "data" / "drift_bank.npz"
DEFAULT_TWIN = PROJECT_ROOT.parent / "afm_thermal_digital_twin"


def _cmd_make_bank(args: argparse.Namespace) -> int:
    from .drift_bank import build_bank_from_twin

    out = Path(args.out)
    if out.exists() and not args.force:
        raise FileExistsError(f"Drift bank already exists: {out}. Use --force to overwrite.")
    bank = build_bank_from_twin(
        Path(args.twin_root), out, tuple(args.protocols)
    )
    print(f"Wrote drift bank: {out}")
    for name, protocol in bank.protocols.items():
        print(
            f"  {name}: {len(protocol.t_s)} points, "
            f"hold {protocol.hold_start_s:g}-{protocol.hold_end_s:g} s"
        )
    return 0


def _resolve_config(args: argparse.Namespace) -> DriftConfig:
    config_path = Path(args.config) if getattr(args, "config", None) else None
    config = load_config(config_path)
    if getattr(args, "variants_train", None) is not None:
        config.variants_train = int(args.variants_train)
    if getattr(args, "variants_val", None) is not None:
        config.variants_val = int(args.variants_val)
    if getattr(args, "variants_test", None) is not None:
        config.variants_test = int(args.variants_test)
    if getattr(args, "seed", None) is not None:
        config.seed = int(args.seed)
    if config.variants_train < 0 or config.variants_val < 0 or config.variants_test < 1:
        raise ValueError(
            "variants_train/variants_val must be >= 0 and variants_test >= 1"
        )
    return config


def _cmd_build_dataset(args: argparse.Namespace) -> int:
    from .dataset_builder import build_dataset
    from .drift_bank import load_bank

    config = _resolve_config(args)
    bank = load_bank(Path(args.bank))
    result = build_dataset(
        source_dir=Path(args.source),
        output_dir=Path(args.out),
        bank=bank,
        config=config,
        bank_path=Path(args.bank),
        overwrite=bool(args.overwrite),
    )
    print(f"Dataset written: {result.output_dir}")
    print(json.dumps(result.manifest["counts"], indent=2))
    print(f"Manifest: {result.output_dir / 'manifest.json'}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .training import train_yolo

    preset = PRESETS[args.preset]
    epochs = int(args.epochs) if args.epochs is not None else preset["epochs"]
    imgsz = int(args.imgsz) if args.imgsz is not None else preset["imgsz"]
    batch = int(args.batch) if args.batch is not None else preset["batch"]
    freeze = int(args.freeze) if args.freeze is not None else preset["freeze"]
    if epochs < 1 or imgsz < 32 or batch < 1 or freeze < 0:
        raise ValueError("epochs >= 1, imgsz >= 32, batch >= 1 and freeze >= 0 required")
    run_name = args.run_name or args.preset
    result = train_yolo(
        data_yaml=Path(args.data),
        weights=Path(args.weights),
        out_dir=Path(args.out),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        freeze=freeze,
        seed=int(args.seed),
        device=args.device,
        run_name=run_name,
        allow_class_mismatch=bool(args.allow_class_mismatch),
    )
    print(f"Run directory: {result.save_dir}")
    print(f"Best weights: {result.best_weights}")
    print(f"Training manifest: {result.manifest_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluation import evaluate_weights
    from .reporting import build_rows

    payload = evaluate_weights(
        data_dir=Path(args.data),
        weight_args=list(args.weights),
        out_dir=Path(args.out),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        device=args.device,
    )
    rows = build_rows(payload)
    if rows:
        for row in rows:
            print(
                f"{row['weight']} / {row['subset']}: "
                f"mAP50-95(B)={row.get('mAP50-95 (B)')}, "
                f"mAP50-95(M)={row.get('mAP50-95 (M)')}"
            )
    else:
        print("No successful evaluations. See report for errors.")
    print(f"Reports written to {Path(args.out)}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    out = run_demo(Path(args.out), seed=int(args.seed))
    print(f"Demo output: {out}")
    print(f"Comparison image: {out / 'overlay_comparison.png'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m simuscan_drift",
        description=(
            "Thermal-drift augmentation and CPU fine-tuning for AFM segmentation "
            "(SimuScan-Drift)."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_bank = subparsers.add_parser(
        "make-bank", help="Generate a thermal drift bank from afm_thermal_digital_twin."
    )
    make_bank.add_argument("--twin-root", default=str(DEFAULT_TWIN))
    make_bank.add_argument("--out", default=str(DEFAULT_BANK))
    make_bank.add_argument(
        "--protocols",
        nargs="+",
        default=["fast_heating", "slow_heating"],
    )
    make_bank.add_argument("--force", action="store_true")
    make_bank.set_defaults(func=_cmd_make_bank)

    build_dataset = subparsers.add_parser(
        "build-dataset",
        help="Build clean and thermally drifted YOLO datasets from SimuScan data.",
    )
    build_dataset.add_argument("--source", required=True)
    build_dataset.add_argument("--out", required=True)
    build_dataset.add_argument("--bank", default=str(DEFAULT_BANK))
    build_dataset.add_argument("--config", default=str(DEFAULT_CONFIG))
    build_dataset.add_argument("--variants-train", type=int, default=None)
    build_dataset.add_argument("--variants-val", type=int, default=None)
    build_dataset.add_argument("--variants-test", type=int, default=None)
    build_dataset.add_argument("--seed", type=int, default=None)
    build_dataset.add_argument("--overwrite", action="store_true")
    build_dataset.set_defaults(func=_cmd_build_dataset)

    train = subparsers.add_parser(
        "train", help="Fine-tune a YOLO segmentation model on CPU."
    )
    train.add_argument("--data", required=True)
    train.add_argument("--weights", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--imgsz", type=int, default=None)
    train.add_argument("--batch", type=int, default=None)
    train.add_argument("--freeze", type=int, default=None)
    train.add_argument("--seed", type=int, default=2025)
    train.add_argument("--run-name", default=None)
    train.add_argument("--device", default="cpu")
    train.add_argument("--allow-class-mismatch", action="store_true")
    train.set_defaults(func=_cmd_train)

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate one or more YOLO weights on clean and drift tests."
    )
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--weights", action="extend", nargs="+", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--imgsz", type=int, default=256)
    evaluate.add_argument("--batch", type=int, default=8)
    evaluate.add_argument("--device", default="cpu")
    evaluate.set_defaults(func=_cmd_evaluate)

    demo = subparsers.add_parser(
        "demo", help="Run a self-contained synthetic shapes demo."
    )
    demo.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "demo"))
    demo.add_argument("--seed", type=int, default=2025)
    demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
