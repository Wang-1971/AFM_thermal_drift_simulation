#!/usr/bin/env python3
"""Phase 3A.3 entry point: prior-aware online update gating.

Phase 3A.3 only.  The study is synthetic.  No sealed protocol is accessed, no
neural network is trained, no scan correction is implemented, and Phase 3B/3C
are not started.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.phase3a3_analysis import run_phase3a3_analysis
from src.phase3a3_audit import run_phase3a3_audit
from src.phase3a3_historical import run_phase3a3_historical
from src.phase3a3_pipeline import Phase3A3Runner
from src.phase3a3_visualization import make_phase3a3_figures

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        default="pilot",
        choices=["audit", "historical", "pilot", "evaluation", "analysis", "all"],
        help=(
            "audit=preservation, cache, historical, and protocol-access audit; "
            "historical=recompute preserved Phase 3A.2 checks from raw artifacts; "
            "pilot=development pilot and freeze; evaluation=one-time independent "
            "evaluation; analysis=pre-specified statistics; all=full chain."
        ),
    )
    args = parser.parse_args()
    started = time.perf_counter()
    if args.mode in {"historical", "audit", "all"}:
        historical = run_phase3a3_historical(BASE_DIR)
        print(
            "Historical recheck:",
            historical["n_comparisons_recomputed"],
            "comparisons; reported means reproduced:",
            historical["all_reported_means_reproduced"],
        )
    if args.mode in {"audit", "all"}:
        audit = run_phase3a3_audit(BASE_DIR)
        print("Historical unchanged:", audit["preservation"]["historical_unchanged"])
        print("Cache equivalent:", audit["cache_audit"]["history_aware_temperature_cache"]["cached_vs_uncached_equivalent"])
        print("Sealed protocols accessed:", audit["scope"]["sealed_protocols_accessed"])
    if args.mode in {"pilot", "all"}:
        runner = Phase3A3Runner(BASE_DIR, mode="pilot")
        print("Pilot:", runner.run_pilot())
        print("Selected gate:", runner.selected_gate_rule)
    if args.mode in {"evaluation", "all"}:
        runner = Phase3A3Runner(BASE_DIR, mode="evaluation")
        print("Evaluation:", runner.run_evaluation())
    if args.mode in {"analysis", "all"}:
        analysis = run_phase3a3_analysis(BASE_DIR)
        print("Candidate:", analysis["selected_candidate"])
        print("Decision:", analysis["decision"]["decision_categories"])
        figures = make_phase3a3_figures(BASE_DIR)
        print("Figures:", len(figures["figures"]))
    print(f"Phase 3A.3 mode '{args.mode}' completed in {time.perf_counter() - started:.1f} s")
    print("Sealed protocols were not accessed. No neural network was trained.")
    print("No scan correction, active feedback, or Phase 3B/3C work was performed.")
    print("Phase 3A.3 stops after the decision and the Phase 3C validation plan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
