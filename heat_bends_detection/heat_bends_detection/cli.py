"""Command-line entry point for the thermal-drift detection integration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .config import load_bridge_config
from .utils import read_json, write_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m heat_bends_detection",
        description=(
            "Reproduce the controlled AFM thermal-drift A/B comparison and evaluate "
            "paired detector replay."
        ),
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to bridge.yaml.")
    parser.add_argument("--presentation-root", type=Path, default=None, help="Override presentation package root.")
    parser.add_argument("--simuscan-root", type=Path, default=None, help="Override upstream SimuScan-AFMtools root.")
    parser.add_argument("--simuscan-drift-root", type=Path, default=None, help="Override historical simuscan_drift root.")
    parser.add_argument("--outputs-root", type=Path, default=None, help="Override outputs root.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("physics", "Recompute A/B forward physics and export trajectories."),
        ("assets", "Inspect checkpoints and verify the class mapping."),
        ("replay", "Build the deterministic clean/A/B paired replay dataset."),
        ("evaluate", "Evaluate all available arms on paired and severity protocols."),
        ("report", "Regenerate Figure 5, tables, report, and manifest without retraining."),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--run-id", required=True, help="Fresh run identifier or existing validated run.")
        if name in {"physics", "replay"}:
            sub.add_argument("--overwrite", action="store_true", help="Replace existing output for this run.")

    train = subparsers.add_parser(
        "train-clean-control",
        help="Opt-in CPU training of the matched clean-only control.",
    )
    train.add_argument("--run-id", required=True)
    train.add_argument("--overwrite", action="store_true", help="Rebuild the dataset and retrain the control.")

    run = subparsers.add_parser(
        "run",
        help="Run physics, asset verification, replay, evaluation, and report (no training).",
    )
    run.add_argument("--run-id", required=True)
    run.add_argument("--overwrite", action="store_true", help="Replace output for this run.")

    segment = subparsers.add_parser(
        "segment-check",
        help="Run the public SimuScan segmentation checkpoint as a visualization-only diagnostic.",
    )
    segment.add_argument("--run-id", required=True)
    segment.add_argument("--conf", type=float, default=0.25, help="Display confidence for the diagnostic.")
    return parser


def _config_from_args(args: argparse.Namespace) -> Any:
    return load_bridge_config(
        args.config,
        presentation_root=args.presentation_root,
        simuscan_root=args.simuscan_root,
        simuscan_drift_root=args.simuscan_drift_root,
        outputs_root=args.outputs_root,
    )


def _print_relative(config: Any, path: Path, label: str) -> None:
    print(f"{label}: {config.relative_to_project(path)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        config = _config_from_args(args)
        run_id = getattr(args, "run_id", None)
        if args.command == "physics":
            from .forward import execute_physics

            result = execute_physics(config, run_id, overwrite=bool(getattr(args, "overwrite", False)))
            _print_relative(config, result["physics_dir"], "physics_dir")
            _print_relative(config, result["trajectories_dir"], "trajectories_dir")
            print(f"verification_matched: {result['verification']['matched']}")
        elif args.command == "assets":
            from .assets import inspect_assets

            payload = inspect_assets(config, run_id)
            print(f"available_arms: {payload['available_arms']}")
            print(f"class_mapping_verified: {payload['class_mapping']['verified']}")
            _print_relative(config, config.run_dir(run_id) / "assets.json", "assets")
        elif args.command == "replay":
            from .replay import execute_replay

            payload = execute_replay(config, run_id, overwrite=bool(getattr(args, "overwrite", False)))
            print(f"selected_display_source_id: {payload['selected_display_source_id']}")
            _print_relative(config, config.run_dir(run_id) / "paired_ab" / "manifest.json", "paired_manifest")
        elif args.command == "evaluate":
            from .evaluation import evaluate_arms

            payload = evaluate_arms(config, run_id, overwrite=True)
            print(f"available_arms: {payload['arms']['available_arms']}")
            _print_relative(config, config.run_dir(run_id) / "evaluation" / "detection_metrics.json", "detection_metrics")
        elif args.command == "train-clean-control":
            from .training import run_clean_control_training

            payload = run_clean_control_training(
                config, run_id, overwrite=bool(getattr(args, "overwrite", False))
            )
            _print_relative(config, config.run_dir(run_id) / "clean_control" / "training_record.json", "training_record")
            print(f"best_weights: {payload['best_weights']}")
        elif args.command == "segment-check":
            from .segmentation_check import run_public_segmentation_check

            payload = run_public_segmentation_check(config, run_id, conf=float(args.conf))
            print(f"segmentation_model: {payload['segmentation_model']['logical_path']}")
            print(
                "condition_prediction_counts: "
                + ", ".join(
                    f"{name}={value['n_predictions']}"
                    for name, value in payload["conditions"].items()
                )
            )
            _print_relative(config, config.run_dir(run_id) / "segmentation_model_check.json", "segmentation_check")
        elif args.command == "report":
            from .report import render_report

            paths = render_report(config, run_id)
            for label, path in paths.items():
                _print_relative(config, path, label)
            print("report_does_not_train: true")
        elif args.command == "run":
            from .assets import inspect_assets
            from .evaluation import evaluate_arms
            from .forward import execute_physics
            from .replay import execute_replay
            from .report import render_report

            overwrite = bool(getattr(args, "overwrite", False))
            execute_physics(config, run_id, overwrite=overwrite)
            inspect_assets(config, run_id)
            execute_replay(config, run_id, overwrite=overwrite)
            evaluate_arms(config, run_id, overwrite=True)
            paths = render_report(config, run_id)
            for label, path in paths.items():
                _print_relative(config, path, label)
        else:
            parser.error(f"Unknown command: {args.command}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
