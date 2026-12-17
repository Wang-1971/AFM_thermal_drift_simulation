"""Preliminary one-at-a-time sensitivity analysis (Phase 1).

Each thermal time constant and each of the 15 effective coupling coefficients
is perturbed by +/-20 % around its baseline while all other parameters remain
fixed.  Both fast and slow heating protocols are evaluated with identical
surface and scan settings.  This is a screening analysis, not a calibrated
uncertainty quantification: the perturbations are chosen arbitrarily and the
parameters are uncalibrated.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .configuration import InstrumentConfigs
from .drift_model import AXIS_NAMES, MODE_NAMES, DriftModelConfig
from .pipeline import ProtocolRun, run_protocol
from .raster_scan import ScanConfig
from .reference_surface import ReferenceSurface
from .temperature_program import TemperatureProgramConfig
from .thermal_model import ThermalConfig


def _metrics_from_run(run: ProtocolRun) -> dict[str, float]:
    metrics = run.metrics
    return {
        "max_intra_scan_lateral_displacement_nm": float(
            metrics["max_intra_scan_lateral_displacement_nm"]
        ),
        "intra_scan_vertical_range_nm": float(metrics["intra_scan_vertical_range_nm"]),
        "max_drift_speed_nm_s_scan": float(metrics["max_drift_speed_nm_s_scan"]),
        "image_rmse_nm": float(metrics["image_metrics"]["combined_xyz"]["rmse_nm"]),
        "image_mae_nm": float(metrics["image_metrics"]["combined_xyz"]["mae_nm"]),
        "image_ssim": float(metrics["image_metrics"]["combined_xyz"]["ssim"]),
        "feature_localization_mean_nm": float(
            metrics["feature_localization"]["combined_xyz"]["mean_error_nm"]
        ),
    }


def _row(
    *,
    protocol_name: str,
    category: str,
    parameter: str,
    baseline_value: float,
    perturbed_value: float,
    fractional_perturbation: float,
    baseline_metrics: Mapping[str, float],
    variant_metrics: Mapping[str, float],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "protocol": protocol_name,
        "category": category,
        "parameter": parameter,
        "baseline_value": baseline_value,
        "perturbed_value": perturbed_value,
        "fractional_perturbation": fractional_perturbation,
    }
    for metric_name, baseline in baseline_metrics.items():
        value = variant_metrics[metric_name]
        row[metric_name] = value
        if abs(baseline) > 1.0e-15:
            row[f"{metric_name}_change_percent"] = 100.0 * (value - baseline) / abs(baseline)
        else:
            row[f"{metric_name}_change_percent"] = np.nan
        if metric_name == "image_ssim":
            row["image_ssim_change_absolute"] = value - baseline
    return row


def thermal_parameter_entries(
    config: ThermalConfig, fractional_perturbation: float
) -> list[tuple[str, float, ThermalConfig]]:
    """Return ``(name, baseline, perturbed_config)`` for six time constants."""
    entries: list[tuple[str, float, ThermalConfig]] = []
    for idx in range(4):
        name = f"tau_holder_{idx + 1}_s"
        taus = list(config.tau_holder_s)
        baseline = float(taus[idx])
        taus[idx] = baseline * (1.0 + fractional_perturbation)
        entries.append((name, baseline, replace(config, tau_holder_s=tuple(taus))))
    for name in ("tau_frame_s", "tau_scanner_s"):
        baseline = float(getattr(config, name))
        entries.append(
            (
                name,
                baseline,
                replace(config, **{name: baseline * (1.0 + fractional_perturbation)}),
            )
        )
    return entries


def coupling_parameter_entries(
    config: DriftModelConfig, fractional_perturbation: float
) -> list[tuple[str, float, DriftModelConfig]]:
    """Return ``(name, baseline, perturbed_config)`` for all 15 B entries."""
    matrix = config.matrix
    entries: list[tuple[str, float, DriftModelConfig]] = []
    for axis_idx, axis in enumerate(AXIS_NAMES):
        for mode_idx, mode in enumerate(MODE_NAMES):
            perturbed = matrix.copy()
            baseline = float(matrix[axis_idx, mode_idx])
            perturbed[axis_idx, mode_idx] = baseline * (1.0 + fractional_perturbation)
            name = f"B_{axis}_{mode}"
            entries.append(
                (
                    name,
                    baseline,
                    DriftModelConfig(
                        coupling_matrix_nm_per_K=tuple(
                            tuple(float(value) for value in row) for row in perturbed
                        )
                    ),
                )
            )
    return entries


def run_oat_sensitivity(
    *,
    programs: Mapping[str, TemperatureProgramConfig],
    instrument: InstrumentConfigs,
    scan_config: ScanConfig,
    reference_surface: ReferenceSurface,
    perturbation_fraction: float = 0.20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the +/- perturbation screen for both protocols and every parameter.

    Returns the long-form sensitivity table and a compact summary dictionary.
    """
    if not np.isfinite(perturbation_fraction) or perturbation_fraction <= 0.0:
        raise ValueError("perturbation_fraction must be finite and positive")
    rows: list[dict[str, Any]] = []
    baseline_metrics_by_protocol: dict[str, dict[str, float]] = {}
    for protocol_name, program in programs.items():
        baseline_run = run_protocol(
            program, instrument, scan_config, reference_surface=reference_surface
        )
        baseline_metrics = _metrics_from_run(baseline_run)
        baseline_metrics_by_protocol[protocol_name] = baseline_metrics

        for sign in (-1.0, 1.0):
            fraction = sign * perturbation_fraction
            for name, baseline_value, thermal_config in thermal_parameter_entries(
                instrument.thermal, fraction
            ):
                variant_instrument = replace(instrument, thermal=thermal_config)
                variant_run = run_protocol(
                    program,
                    variant_instrument,
                    scan_config,
                    reference_surface=reference_surface,
                )
                rows.append(
                    _row(
                        protocol_name=protocol_name,
                        category="thermal_time_constant",
                        parameter=name,
                        baseline_value=baseline_value,
                        perturbed_value=baseline_value * (1.0 + fraction),
                        fractional_perturbation=fraction,
                        baseline_metrics=baseline_metrics,
                        variant_metrics=_metrics_from_run(variant_run),
                    )
                )
            for name, baseline_value, drift_config in coupling_parameter_entries(
                instrument.thermo_mechanical, fraction
            ):
                variant_instrument = replace(instrument, thermo_mechanical=drift_config)
                variant_run = run_protocol(
                    program,
                    variant_instrument,
                    scan_config,
                    reference_surface=reference_surface,
                )
                rows.append(
                    _row(
                        protocol_name=protocol_name,
                        category="coupling_coefficient",
                        parameter=name,
                        baseline_value=baseline_value,
                        perturbed_value=baseline_value * (1.0 + fraction),
                        fractional_perturbation=fraction,
                        baseline_metrics=baseline_metrics,
                        variant_metrics=_metrics_from_run(variant_run),
                    )
                )

    frame = pd.DataFrame(rows)
    metric_names = [
        "max_intra_scan_lateral_displacement_nm",
        "intra_scan_vertical_range_nm",
        "max_drift_speed_nm_s_scan",
        "image_rmse_nm",
        "image_mae_nm",
        "image_ssim",
        "feature_localization_mean_nm",
    ]
    summary: dict[str, Any] = {
        "perturbation_fraction": float(perturbation_fraction),
        "baseline_metrics": baseline_metrics_by_protocol,
        "max_absolute_percent_change": {},
    }
    for protocol_name in programs:
        summary["max_absolute_percent_change"][protocol_name] = {}
        for category in ("thermal_time_constant", "coupling_coefficient"):
            summary["max_absolute_percent_change"][protocol_name][category] = {}
            subset = frame[
                (frame["protocol"] == protocol_name) & (frame["category"] == category)
            ]
            for metric_name in metric_names:
                column = f"{metric_name}_change_percent"
                if column not in subset:
                    continue
                values = subset[column].abs()
                best_position = int(values.idxmax())
                best_row = subset.loc[best_position]
                summary["max_absolute_percent_change"][protocol_name][category][
                    metric_name
                ] = {
                    "max_abs_percent_change": float(values.loc[best_position]),
                    "parameter": str(best_row["parameter"]),
                    "direction": float(best_row["fractional_perturbation"]),
                }
    return frame, summary
