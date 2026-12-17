#!/usr/bin/env python3
"""Phase 3A.2 entry point: measurement-aware adaptive forecasting study.

The study is synthetic and development-only.  It does not access the sealed
Phase 3 confirmation protocols, does not train a neural network, does not
implement scan correction, and does not start Phase 3B or 3C.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.phase3a2_analysis import run_phase3a2_analysis
from src.phase3a2_application import run_phase3a2_application
from src.phase3a2_audit import run_phase3a2_audit
from src.phase3a2_pipeline import Phase3A2Runner
from src.phase3a2_visualization import make_phase3a2_figures

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        default="pilot",
        choices=["audit", "pilot", "evaluation", "analysis", "all"],
        help=(
            "audit=preserve and reproduce Phase 3A.1 plus cache audit; "
            "pilot=development measurement/stability pilot and rule selection; "
            "evaluation=independent 30-group evaluation using the frozen design; "
            "analysis=statistics, application metrics, figures; all=run the full "
            "Phase 3A.2 chain."
        ),
    )
    args = parser.parse_args()
    started = time.perf_counter()
    if args.mode in {"audit", "all"}:
        audit = run_phase3a2_audit(BASE_DIR)
        print("Phase 3A.2 audit:", audit["phase3a1_reproduction"]["reproduction_pass"])
        print("Sealed protocols accessed:", audit["preservation"]["sealed_protocols_accessed"])
    if args.mode in {"pilot", "all"}:
        runner = Phase3A2Runner(BASE_DIR, mode="pilot", stage="3a2")
        summary = runner.run_pilot()
        print("Pilot:", summary)
    if args.mode in {"evaluation", "all"}:
        runner = Phase3A2Runner(BASE_DIR, mode="evaluation", stage="3a2")
        summary = runner.run_evaluation()
        print("Evaluation:", summary)
    if args.mode in {"analysis", "all"}:
        analysis = run_phase3a2_analysis(BASE_DIR)
        application = run_phase3a2_application(BASE_DIR)
        figures = make_phase3a2_figures(BASE_DIR)
        print("Analysis comparisons:", len(analysis["comparison_summary"]))
        print("Application image rows:", application["n_image_rows"])
        print("Figures:", len(figures["figures"]))
    print(f"Phase 3A.2 mode '{args.mode}' completed in {time.perf_counter() - started:.1f} s")
    print("Sealed protocols were not accessed. No neural network was trained.")
    print("No scan correction or Phase 3B/3C work was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
