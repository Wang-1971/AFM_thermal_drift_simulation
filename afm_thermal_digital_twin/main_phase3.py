#!/usr/bin/env python3
"""Single entry point for the Phase 3 causal forecasting study.

Phase 3A and the Phase 3A.1 development study are enabled::

    python main_phase3.py --stage 3a --mode pilot
    python main_phase3.py --stage 3a1 --mode pilot

Phase 3B/3C and the sealed final confirmation protocols are not executed here.
No neural network is trained.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.phase3_pipeline import Phase3ARunner
from src.phase3a1_audit import audit_phase3a
from src.phase3a1_pipeline import Phase3A1Runner
from src.phase3a1_ridge import Phase3A1RidgeRunner

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="3a",
        choices=["3a", "3a1"],
        help="Run the preserved Phase 3A pilot or the Phase 3A.1 development study.",
    )
    parser.add_argument(
        "--mode",
        default="pilot",
        choices=["quick", "exploratory", "pilot", "research", "audit", "ridge"],
        help=(
            "quick=smoke; exploratory=reuse the original 3A seed namespace for "
            "development; pilot=fresh 10-group replication; research=larger "
            "sizing; audit=Phase 3A reconciliation/reproduction audit; "
            "ridge=optional conditional Ridge residual screen using the existing "
            "exploratory and pilot results."
        ),
    )
    args = parser.parse_args()
    if args.stage == "3a" and args.mode not in {"quick", "pilot", "research"}:
        parser.error("Stage 3A supports only quick, pilot, and research modes")
    if args.stage == "3a1" and args.mode == "ridge":
        started = time.perf_counter()
        ridge = Phase3A1RidgeRunner(BASE_DIR)
        summary = ridge.run()
        print(f"Phase 3A.1 optional Ridge screen completed in {time.perf_counter() - started:.1f} s")
        print("Results:", summary["results_dir"])
        print("Alpha:", summary["alpha"])
        print("Pilot baseline pixel RMSE:", summary["pilot_baseline_pixel_rmse_nm"])
        print("Pilot Ridge pixel RMSE:", summary["pilot_ridge_pixel_rmse_nm"])
        print("Sealed protocols were not accessed. No neural network was trained.")
        return 0
    started = time.perf_counter()
    if args.stage == "3a1" and args.mode == "audit":
        audit = audit_phase3a(BASE_DIR, BASE_DIR / "results" / "phase3" / "3a1" / "audit")
        elapsed = time.perf_counter() - started
        print(f"Phase 3A audit completed in {elapsed:.1f} s")
        print("Reproduction pass:", audit["reproduction_pass"])
        print("Original 3A results unchanged:", audit["original_results_unchanged"])
        print("Sealed protocols accessed:", audit["sealed_protocols_accessed"])
        return 0
    if args.stage == "3a":
        runner = Phase3ARunner(BASE_DIR, mode=args.mode, stage="3a")
        summary = runner.run()
        print(f"Phase 3A mode '{args.mode}' completed in {time.perf_counter() - started:.1f} s")
        print("Results:", summary["results_dir"])
        print("Run cases:", summary["n_cases"])
        print("Metric rows:", summary["n_metric_rows"])
        print("Prediction rows:", summary["n_prediction_rows"])
        print("Final confirmation protocols remain sealed.")
        return 0
    runner = Phase3A1Runner(BASE_DIR, mode=args.mode, stage="3a1")
    summary = runner.run()
    print(f"Phase 3A.1 mode '{args.mode}' completed in {time.perf_counter() - started:.1f} s")
    print("Results:", summary["results_dir"])
    print("Runs:", summary["n_runs"])
    print("Metric rows:", summary["n_metric_rows"])
    print("Prediction rows:", summary["n_prediction_rows"])
    print("Sealed protocols were not accessed. Phase 3B/3C were not run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
