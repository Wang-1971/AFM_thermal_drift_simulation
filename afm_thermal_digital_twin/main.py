#!/usr/bin/env python3
"""Single entry point for the Phase 1 AFM thermal-drift digital twin.

Run from any directory with::

    python main.py

The script builds the synthetic reference surface once, runs the fast and slow
heating protocols with the same instrument/surface/scan settings, exports all
datasets and metrics, generates Figures 1-10, and runs the preliminary
one-at-a-time sensitivity analysis (Figures S1-S2).

Phase 2 methods (neural networks, PINNs, recurrent predictors, Kalman filters,
experimental parameter fitting, real-time compensation) are intentionally not
implemented here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd  # noqa: E402

from src.configuration import (  # noqa: E402
    load_instrument_configs,
    load_scan_config,
    load_temperature_program,
)
from src.evaluation import flatten_metrics  # noqa: E402
from src.export import (  # noqa: E402
    export_protocol_run,
    export_reference_surface_npz,
    write_json,
    write_run_metadata,
)
from src.pipeline import ProtocolRun, run_protocol_comparison  # noqa: E402
from src.reference_surface import build_synthetic_reference_surface  # noqa: E402
from src.sensitivity import run_oat_sensitivity  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_all_main_figures,
    plot_sensitivity_figures,
)


BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
RESULTS_DIR = BASE_DIR / "results"


SELECTED_COMPARISON_METRICS = [
    "max_abs_dx_nm_full",
    "max_abs_dy_nm_full",
    "max_abs_dz_nm_full",
    "max_lateral_displacement_nm_full",
    "max_drift_speed_nm_s_full",
    "mean_drift_speed_nm_s_full",
    "absolute_dx_at_scan_start_nm",
    "absolute_dy_at_scan_start_nm",
    "absolute_dz_at_scan_start_nm",
    "absolute_lateral_at_scan_start_nm",
    "max_intra_scan_lateral_displacement_nm",
    "max_intra_scan_abs_dz_nm",
    "intra_scan_vertical_range_nm",
    "mean_drift_speed_nm_s_scan",
    "max_drift_speed_nm_s_scan",
    "mean_lateral_speed_nm_s_scan",
    "max_lateral_speed_nm_s_scan",
    "holding_residual_holding_lateral_drift_during_hold_nm",
    "holding_residual_holding_vertical_drift_during_hold_nm",
    "holding_residual_holding_end_speed_nm_s",
    "holding_residual_holding_max_speed_nm_s",
    "image_metrics_combined_xyz_rmse_nm",
    "image_metrics_combined_xyz_mae_nm",
    "image_metrics_combined_xyz_ssim",
    "image_metrics_xy_only_rmse_nm",
    "image_metrics_z_only_rmse_nm",
    "feature_localization_combined_xyz_mean_error_nm",
    "feature_localization_combined_xyz_max_error_nm",
    "feature_localization_xy_only_mean_error_nm",
    "out_of_bounds_count",
    "out_of_bounds_fraction",
]


def _relative_difference(slow: Any, fast: Any) -> float | None:
    try:
        slow_value = float(slow)
        fast_value = float(fast)
    except (TypeError, ValueError):
        return None
    denominator = abs(fast_value)
    if denominator <= 1.0e-15:
        return None
    return 100.0 * (slow_value - fast_value) / denominator


def write_comparison_exports(
    fast: ProtocolRun, slow: ProtocolRun, output_dir: Path
) -> None:
    """Write machine-readable protocol comparison tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fast_flat = flatten_metrics(fast.metrics)
    slow_flat = flatten_metrics(slow.metrics)

    flat_path = output_dir / "all_metrics_flat.csv"
    pd.DataFrame(
        [
            {"protocol": "fast_heating", **fast_flat},
            {"protocol": "slow_heating", **slow_flat},
        ]
    ).to_csv(flat_path, index=False)

    rows = []
    for metric in SELECTED_COMPARISON_METRICS:
        fast_value = fast_flat.get(metric)
        slow_value = slow_flat.get(metric)
        difference = None
        if isinstance(fast_value, (int, float)) and isinstance(slow_value, (int, float)):
            difference = float(slow_value) - float(fast_value)
        rows.append(
            {
                "metric": metric,
                "fast_heating": fast_value,
                "slow_heating": slow_value,
                "slow_minus_fast": difference,
                "slow_vs_fast_percent": _relative_difference(slow_value, fast_value),
            }
        )
    selected_path = output_dir / "selected_metrics_comparison.csv"
    pd.DataFrame(rows).to_csv(selected_path, index=False, float_format="%.10g")

    payload = {
        "fast_heating": fast.metrics,
        "slow_heating": slow.metrics,
        "note": "Synthetic forward-simulation comparison; no experimental validation.",
    }
    write_json(payload, output_dir / "protocol_comparison_metrics.json")
    write_json(fast_flat, output_dir / "fast_heating_flat_metrics.json")
    write_json(slow_flat, output_dir / "slow_heating_flat_metrics.json")


def write_run_manifest(
    output_dir: Path,
    fast: ProtocolRun,
    slow: ProtocolRun,
    figure_paths: dict[str, Path],
    sensitivity_paths: dict[str, Path] | None = None,
) -> None:
    manifest: dict[str, Any] = {
        "data_origin": "synthetic forward simulation (Phase 1)",
        "protocols": ["fast_heating", "slow_heating"],
        "fast_heating_scan_start_s": fast.scan.scan_start_time_s,
        "slow_heating_scan_start_s": slow.scan.scan_start_time_s,
        "common_instrument": True,
        "common_reference_surface": fast.surface is slow.surface,
        "figures": {key: str(path.relative_to(output_dir)) for key, path in figure_paths.items()},
        "note": (
            "All observations and images are synthetic. The repository is a "
            "digital-twin prototype, not an experimentally calibrated replica."
        ),
    }
    if sensitivity_paths:
        manifest["sensitivity_figures"] = {
            key: str(path.relative_to(output_dir))
            for key, path in sensitivity_paths.items()
        }
    write_json(manifest, output_dir / "run_manifest.json")


def print_summary(fast: ProtocolRun, slow: ProtocolRun) -> None:
    def row(label: str, fast_value: float, slow_value: float) -> str:
        return f"{label:<42} {fast_value:>12.4f} {slow_value:>12.4f}"

    print("\nProtocol comparison (synthetic forward model)")
    print(f"{'Metric':<42} {'Fast heating':>12} {'Slow heating':>12}")
    print("-" * 70)
    print(
        row(
            "Max intra-scan lateral drift (nm)",
            fast.metrics["max_intra_scan_lateral_displacement_nm"],
            slow.metrics["max_intra_scan_lateral_displacement_nm"],
        )
    )
    print(
        row(
            "Intra-scan vertical range (nm)",
            fast.metrics["intra_scan_vertical_range_nm"],
            slow.metrics["intra_scan_vertical_range_nm"],
        )
    )
    print(
        row(
            "Max scan drift speed (nm/s)",
            fast.metrics["max_drift_speed_nm_s_scan"],
            slow.metrics["max_drift_speed_nm_s_scan"],
        )
    )
    print(
        row(
            "Combined-image RMSE (nm)",
            fast.metrics["image_metrics"]["combined_xyz"]["rmse_nm"],
            slow.metrics["image_metrics"]["combined_xyz"]["rmse_nm"],
        )
    )
    print(
        row(
            "Combined-image MAE (nm)",
            fast.metrics["image_metrics"]["combined_xyz"]["mae_nm"],
            slow.metrics["image_metrics"]["combined_xyz"]["mae_nm"],
        )
    )
    print(
        row(
            "Combined-image SSIM",
            fast.metrics["image_metrics"]["combined_xyz"]["ssim"],
            slow.metrics["image_metrics"]["combined_xyz"]["ssim"],
        )
    )
    print(
        row(
            "Mean feature localization error (nm)",
            fast.metrics["feature_localization"]["combined_xyz"]["mean_error_nm"],
            slow.metrics["feature_localization"]["combined_xyz"]["mean_error_nm"],
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Skip the 84-run preliminary one-at-a-time sensitivity screen.",
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help="Also save SVG copies of the figures.",
    )
    args = parser.parse_args()

    instrument = load_instrument_configs(CONFIG_DIR / "instrument.yaml")
    scan_config = load_scan_config(CONFIG_DIR / "scan.yaml")
    fast_program = load_temperature_program(CONFIG_DIR / "fast_heating.yaml")
    slow_program = load_temperature_program(CONFIG_DIR / "slow_heating.yaml")

    print("Building high-resolution synthetic reference surface...")
    surface = build_synthetic_reference_surface(instrument.reference_surface)
    print(
        f"  reference grid {surface.height_nm.shape}, "
        f"domain {surface.domain_extent_nm} nm, "
        f"spacing {surface.grid_spacing_nm}"
    )

    print("Running fast and slow heating protocols with shared instrument/surface...")
    fast_run, slow_run = run_protocol_comparison(
        fast_program,
        slow_program,
        instrument,
        scan_config,
        reference_surface=surface,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reference_path = RESULTS_DIR / "reference_surface_highres.npz"
    export_reference_surface_npz(surface, reference_path)
    print(f"  wrote {reference_path.relative_to(BASE_DIR)}")

    for name, run in (("fast_heating", fast_run), ("slow_heating", slow_run)):
        protocol_dir = RESULTS_DIR / name
        print(f"Exporting {name}...")
        export_protocol_run(run, protocol_dir)
        write_run_metadata(run, protocol_dir / "run_metadata.json")
        print(f"  wrote {protocol_dir.relative_to(BASE_DIR)}")

    print("Writing protocol comparison...")
    comparison_dir = RESULTS_DIR / "comparison"
    write_comparison_exports(fast_run, slow_run, comparison_dir)

    print("Generating Figures 1-10...")
    figure_paths = plot_all_main_figures(
        fast_run,
        slow_run,
        RESULTS_DIR / "figures",
        save_svg=args.svg,
    )
    for key, path in figure_paths.items():
        print(f"  {key}: {path.relative_to(BASE_DIR)}")

    sensitivity_paths: dict[str, Path] | None = None
    if not args.skip_sensitivity:
        print("Running preliminary one-at-a-time sensitivity screen (84 protocol runs)...")
        programs = {"fast_heating": fast_program, "slow_heating": slow_program}
        sensitivity_frame, sensitivity_summary = run_oat_sensitivity(
            programs=programs,
            instrument=instrument,
            scan_config=scan_config,
            reference_surface=surface,
        )
        sensitivity_dir = RESULTS_DIR / "sensitivity"
        sensitivity_dir.mkdir(parents=True, exist_ok=True)
        sensitivity_csv = sensitivity_dir / "oat_sensitivity.csv"
        sensitivity_frame.to_csv(sensitivity_csv, index=False, float_format="%.10g")
        write_json(sensitivity_summary, sensitivity_dir / "oat_sensitivity_summary.json")
        sensitivity_paths = plot_sensitivity_figures(
            sensitivity_frame,
            RESULTS_DIR / "figures",
            save_svg=args.svg,
        )
        print(f"  wrote {sensitivity_csv.relative_to(BASE_DIR)}")
        for key, path in sensitivity_paths.items():
            print(f"  {key}: {path.relative_to(BASE_DIR)}")

    write_run_manifest(
        RESULTS_DIR,
        fast_run,
        slow_run,
        figure_paths,
        sensitivity_paths=sensitivity_paths,
    )

    print_summary(fast_run, slow_run)
    print("\nDone. Results are in:", RESULTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
