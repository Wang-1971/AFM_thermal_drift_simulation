"""Command-line entry point for the predictive drift benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .configuration import load_config
from .experiment import run_benchmark
from .plotting import make_figures
from .report import write_report


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (project_root / path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m predictive_drift_bench",
        description=(
            "Offline benchmark of multi-frame XY AFM thermal-drift estimation "
            "using pairwise displacement graphs, global least squares and "
            "causal polynomial prediction."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--skip-experiment", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    config_path = _resolve(project_root, args.config)
    output_dir = _resolve(project_root, args.out)
    config = load_config(config_path)

    if not args.skip_experiment:
        summary = run_benchmark(config, output_dir)
        print(
            "benchmark rows:",
            ", ".join(f"{name}={count}" for name, count in summary["counts"].items()),
        )
    if not args.skip_figures:
        for path in make_figures(output_dir, dpi=config.figure_dpi):
            print("figure:", path)
    if not args.skip_report:
        print("report:", write_report(output_dir))
    return 0
