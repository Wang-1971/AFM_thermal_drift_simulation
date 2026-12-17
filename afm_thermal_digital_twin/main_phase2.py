#!/usr/bin/env python3
"""Single entry point for the Phase 2 AFM thermal-drift inverse-modeling study.

Run from any directory with::

    python main_phase2.py

The default ``all`` stage audits and reproduces the Phase 1 baseline, generates
the synthetic calibration benchmark, runs structural/practical identifiability
and observability analyses, identifies thermal and thermo-mechanical parameters,
propagates uncertainty, validates on held-out protocols and model-mismatch
benchmarks, performs experimental-design analysis, and generates all required
figures.  Individual stages can be selected with ``--stage``; prerequisites for
a selected stage are executed as needed.

No machine learning, Kalman filtering, active drift compensation, or image
correction is implemented in Phase 2.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

from src.phase2_pipeline import Phase2Runner

BASE_DIR = Path(__file__).resolve().parent


def _calibration_prerequisites(runner: Phase2Runner) -> None:
    if "benchmark" not in runner._stage_done:
        runner.run_benchmark()
    if "thermal_fit" not in runner.artifacts:
        runner.run_thermal_identification()
    if "coupling_estimate" not in runner.artifacts:
        runner.run_coupling_identification()
    if "joint_varpro" not in runner.artifacts:
        runner.run_joint_calibration()
    if "practical_identifiability" not in runner.artifacts:
        runner.run_practical_identifiability()


def run_selected_stage(runner: Phase2Runner, stage: str, *, svg: bool) -> None:
    if stage == "all":
        runner.run_all(svg=svg)
        return
    if stage == "audit":
        runner.run_audit()
    elif stage == "state_space":
        runner.run_state_space()
    elif stage == "benchmark":
        runner.run_benchmark()
    elif stage == "identifiability":
        if "benchmark" not in runner._stage_done:
            runner.run_benchmark()
        runner.run_identifiability()
    elif stage == "calibration":
        _calibration_prerequisites(runner)
    elif stage == "validation":
        _calibration_prerequisites(runner)
        runner.run_model_validation()
        runner.run_model_mismatch()
    elif stage == "uncertainty":
        _calibration_prerequisites(runner)
        runner.run_model_validation()
        runner.run_uncertainty()
    elif stage == "design":
        _calibration_prerequisites(runner)
        runner.run_experimental_design()
    elif stage == "figures":
        runner.run_figures(svg=svg)
    else:
        raise ValueError(f"Unknown stage: {stage}")
    runner.write_manifest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "all",
            "audit",
            "state_space",
            "benchmark",
            "identifiability",
            "calibration",
            "validation",
            "uncertainty",
            "design",
            "figures",
        ],
        help="Run the complete study or one named stage.",
    )
    parser.add_argument(
        "--lightweight",
        action="store_true",
        help="Use a smaller ensemble and reduced optional sweeps for a quick smoke run.",
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help="Also save SVG copies of the Phase 2 figures.",
    )
    parser.add_argument(
        "--skip-sensor-subsets",
        action="store_true",
        help="Skip the 15-fold practical sensor-subset analysis (all-stage run only).",
    )
    args = parser.parse_args()

    start = time.perf_counter()
    runner = Phase2Runner(BASE_DIR, lightweight=args.lightweight, stage=args.stage)
    if args.stage == "all":
        runner.run_all(
            svg=args.svg,
            run_sensor_subsets=not args.skip_sensor_subsets,
        )
    else:
        run_selected_stage(runner, args.stage, svg=args.svg)
    elapsed = time.perf_counter() - start
    print(f"Phase 2 stage '{args.stage}' completed in {elapsed:.1f} s")
    print("Results:", runner.results_dir)
    print("Manifest:", runner.results_dir / "phase2_run_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
