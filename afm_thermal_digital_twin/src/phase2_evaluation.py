"""Independent validation metrics for calibrated thermal-drift models.

This module compares predicted temperature, XYZ displacement, and AFM images
with synthetic ground truth (or with an independent experimental reference when
one is available).  It does not fit any parameter.  Predicted images are called
predicted images, never "corrected" images, because no image-restoration method
is implemented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import trapezoid

from .drift_model import AXIS_NAMES, drift_at_times, velocity_at_times
from .evaluation import feature_localization_errors, image_error_metrics
from .reference_surface import ReferenceSurface
from .raster_scan import RasterScanResult, ScanConfig, simulate_raster_scan
from .state_space import simulate_thermal_state_space
from .temperature_program import TemperatureProgramConfig
from .thermal_model import ThermalConfig, ThermalResult
from .thermal_network import ThermalNetworkConfig, simulate_network
from .drift_model import DriftModelConfig, compute_drift


@dataclass
class ModelSimulation:
    """Predicted thermal, drift, scan, and single-model metrics."""

    model_name: str
    thermal: ThermalResult
    drift: Any
    scan: RasterScanResult
    metrics: dict[str, Any]
    model_kind: str = "phase1_six_state"
    parameter_summary: dict[str, Any] = field(default_factory=dict)


def simulate_phase1_model(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    scan_config: ScanConfig,
    surface: ReferenceSurface,
    *,
    model_name: str,
    model_kind: str = "phase1_six_state",
    parameter_summary: Mapping[str, Any] | None = None,
) -> ModelSimulation:
    """Simulate one model variant and the associated raster scan."""
    times = np.asarray(program.time_grid(), dtype=float)
    thermal = simulate_thermal_state_space(
        program, thermal_config, output_times_s=times
    )
    coupling = np.asarray(coupling_matrix, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("coupling_matrix must have shape (3, 5)")
    drift = compute_drift(
        thermal,
        DriftModelConfig(tuple(tuple(float(v) for v in row) for row in coupling)),
    )
    scan = simulate_raster_scan(drift, surface, scan_config, program)
    from .evaluation import evaluate_protocol

    metrics = evaluate_protocol(
        program=program, drift=drift, scan=scan, surface=surface
    )
    return ModelSimulation(
        model_name=model_name,
        thermal=thermal,
        drift=drift,
        scan=scan,
        metrics=metrics,
        model_kind=model_kind,
        parameter_summary=dict(parameter_summary or {}),
    )


def simulate_network_model(
    program: Any,
    network: ThermalNetworkConfig,
    coupling_matrix: np.ndarray,
    scan_config: ScanConfig,
    surface: ReferenceSurface,
    *,
    model_name: str = "M4_bidirectional_network",
    parameter_summary: Mapping[str, Any] | None = None,
) -> ModelSimulation:
    """Simulate the optional reciprocal thermal network and its scan."""
    times = np.asarray(program.time_grid(), dtype=float)
    thermal = simulate_network(program, network, output_times_s=times)
    coupling = np.asarray(coupling_matrix, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("coupling_matrix must have shape (3, 5)")
    drift = compute_drift(
        thermal,
        DriftModelConfig(tuple(tuple(float(v) for v in row) for row in coupling)),
    )
    scan = simulate_raster_scan(drift, surface, scan_config, program)
    from .evaluation import evaluate_protocol

    metrics = evaluate_protocol(
        program=program, drift=drift, scan=scan, surface=surface
    )
    return ModelSimulation(
        model_name=model_name,
        thermal=thermal,
        drift=drift,
        scan=scan,
        metrics=metrics,
        model_kind="bidirectional_network",
        parameter_summary=dict(parameter_summary or {}),
    )


def simulate_truth_scan(
    truth: Any,
    scan_config: ScanConfig,
    surface: ReferenceSurface,
    program: Any,
) -> RasterScanResult:
    """Simulate the ground-truth distorted image for an independent validation run."""
    return simulate_raster_scan(
        truth.drift_trajectory(), surface, scan_config, program
    )


# ---------------------------------------------------------------------------
# Thermal, drift, and image metrics
# ---------------------------------------------------------------------------
def _time_to_fraction(
    times: np.ndarray, values: np.ndarray, start: float, threshold: float
) -> float | None:
    above = np.flatnonzero((values >= threshold) & (times >= start))
    if above.size == 0:
        return None
    return float(times[above[0]])


def thermal_metrics(
    predicted_sensor_C: np.ndarray,
    true_sensor_C: np.ndarray,
    times_s: np.ndarray,
    program: Any,
) -> dict[str, Any]:
    """Temperature RMSE/MAE, lag, peak, and holding-relaxation errors."""
    predicted = np.asarray(predicted_sensor_C, dtype=float)
    true = np.asarray(true_sensor_C, dtype=float)
    times = np.asarray(times_s, dtype=float)
    if predicted.shape != true.shape or predicted.ndim != 2 or predicted.shape[1] != 4:
        raise ValueError("Sensor temperature arrays must have shape (n_times, 4)")
    difference = predicted - true
    metrics: dict[str, Any] = {
        "rmse_C": float(np.sqrt(np.mean(difference**2))),
        "mae_C": float(np.mean(np.abs(difference))),
        "max_abs_C": float(np.max(np.abs(difference))),
        "per_sensor_rmse_C": [
            float(np.sqrt(np.mean(difference[:, i] ** 2))) for i in range(4)
        ],
        "per_sensor_mae_C": [
            float(np.mean(np.abs(difference[:, i]))) for i in range(4)
        ],
        "holder_mean_rmse_C": float(
            np.sqrt(np.mean((predicted.mean(axis=1) - true.mean(axis=1)) ** 2))
        ),
        "thermal_lag_error_63pct_s": None,
        "thermal_lag_error_90pct_s": None,
        "peak_holder_mean_error_C": float(
            np.max(predicted.mean(axis=1)) - np.max(true.mean(axis=1))
        ),
        "holding_period_relaxation_error_C": None,
        "holding_period_relaxation_predicted_C": None,
        "holding_period_relaxation_true_C": None,
    }
    initial = float(getattr(program, "initial_temperature_C", np.nan))
    target = float(getattr(program, "target_temperature_C", np.nan))
    if np.isfinite(initial) and np.isfinite(target) and target > initial:
        pred_mean = predicted.mean(axis=1)
        true_mean = true.mean(axis=1)
        for fraction, key in (
            (0.632, "thermal_lag_error_63pct_s"),
            (0.90, "thermal_lag_error_90pct_s"),
        ):
            threshold = initial + fraction * (target - initial)
            pred_time = _time_to_fraction(times, pred_mean, 0.0, threshold)
            true_time = _time_to_fraction(times, true_mean, 0.0, threshold)
            metrics[key] = (
                None if pred_time is None or true_time is None else float(pred_time - true_time)
            )
    if isinstance(program, TemperatureProgramConfig):
        hold_start = program.phase_start_time("holding")
        hold_end = program.phase_end_time("holding")
        inside = (times >= hold_start - 1.0e-9) & (times <= hold_end + 1.0e-9)
        if np.any(inside):
            order = np.argsort(times[inside])
            t_inside = times[inside][order]
            pred_inside = predicted.mean(axis=1)[inside][order]
            true_inside = true.mean(axis=1)[inside][order]
            pred_delta = float(
                np.interp(hold_end, t_inside, pred_inside)
                - np.interp(hold_start, t_inside, pred_inside)
            )
            true_delta = float(
                np.interp(hold_end, t_inside, true_inside)
                - np.interp(hold_start, t_inside, true_inside)
            )
            metrics.update(
                {
                    "holding_period_relaxation_predicted_C": pred_delta,
                    "holding_period_relaxation_true_C": true_delta,
                    "holding_period_relaxation_error_C": float(pred_delta - true_delta),
                }
            )
    return metrics


def _wrap_angle_deg(angle: np.ndarray) -> np.ndarray:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return wrapped


def drift_metrics(
    predicted_drift_nm: np.ndarray,
    true_drift_nm: np.ndarray,
    predicted_velocity_nm_s: np.ndarray,
    true_velocity_nm_s: np.ndarray,
    times_s: np.ndarray,
    *,
    scan_start_time_s: float | None = None,
    scan_end_time_s: float | None = None,
    direction_threshold_nm: float = 2.0,
) -> dict[str, Any]:
    """XYZ error metrics with explicit distinction between absolute and intra-scan drift."""
    predicted = np.asarray(predicted_drift_nm, dtype=float)
    true = np.asarray(true_drift_nm, dtype=float)
    pv = np.asarray(predicted_velocity_nm_s, dtype=float)
    tv = np.asarray(true_velocity_nm_s, dtype=float)
    times = np.asarray(times_s, dtype=float)
    if predicted.shape != true.shape or predicted.shape[1] != 3:
        raise ValueError("Displacement arrays must have shape (n_times, 3)")
    if pv.shape != predicted.shape or tv.shape != true.shape:
        raise ValueError("Velocity arrays must match displacement arrays")
    error = predicted - true
    lateral_error = np.hypot(error[:, 0], error[:, 1])
    metrics: dict[str, Any] = {
        "rmse_x_nm": float(np.sqrt(np.mean(error[:, 0] ** 2))),
        "rmse_y_nm": float(np.sqrt(np.mean(error[:, 1] ** 2))),
        "rmse_z_nm": float(np.sqrt(np.mean(error[:, 2] ** 2))),
        "mae_x_nm": float(np.mean(np.abs(error[:, 0]))),
        "mae_y_nm": float(np.mean(np.abs(error[:, 1]))),
        "mae_z_nm": float(np.mean(np.abs(error[:, 2]))),
        "lateral_vector_error_rmse_nm": float(np.sqrt(np.mean(lateral_error**2))),
        "lateral_vector_error_mae_nm": float(np.mean(lateral_error)),
        "velocity_rmse_nm_s": float(np.sqrt(np.mean((pv - tv) ** 2))),
        "speed_rmse_nm_s": float(
            np.sqrt(
                np.mean(
                    (np.linalg.norm(pv, axis=1) - np.linalg.norm(tv, axis=1)) ** 2
                )
            )
        ),
        "peak_lateral_error_nm": float(
            np.max(np.hypot(predicted[:, 0], predicted[:, 1]))
            - np.max(np.hypot(true[:, 0], true[:, 1]))
        ),
        "peak_vertical_error_nm": float(
            np.max(np.abs(predicted[:, 2])) - np.max(np.abs(true[:, 2]))
        ),
        "direction_error_mean_deg": None,
        "direction_error_median_deg": None,
        "direction_comparison_count": 0,
        "intra_scan_max_lateral_displacement_error_nm": None,
        "intra_scan_vertical_range_error_nm": None,
        "intra_scan_lateral_span_x_error_nm": None,
        "intra_scan_lateral_span_y_error_nm": None,
        "scan_start_time_s": scan_start_time_s,
        "scan_end_time_s": scan_end_time_s,
    }
    true_lateral = np.hypot(true[:, 0], true[:, 1])
    pred_lateral = np.hypot(predicted[:, 0], predicted[:, 1])
    valid = (true_lateral >= direction_threshold_nm) & (
        pred_lateral >= direction_threshold_nm
    )
    if np.any(valid):
        true_angle = np.degrees(np.arctan2(true[valid, 1], true[valid, 0]))
        pred_angle = np.degrees(np.arctan2(predicted[valid, 1], predicted[valid, 0]))
        angular_error = np.abs(_wrap_angle_deg(pred_angle - true_angle))
        metrics["direction_error_mean_deg"] = float(np.mean(angular_error))
        metrics["direction_error_median_deg"] = float(np.median(angular_error))
        metrics["direction_comparison_count"] = int(np.count_nonzero(valid))
    if (
        scan_start_time_s is not None
        and scan_end_time_s is not None
        and scan_start_time_s < scan_end_time_s
    ):
        inside = (times >= scan_start_time_s - 1.0e-9) & (
            times <= scan_end_time_s + 1.0e-9
        )
        if np.any(inside):
            t_in = times[inside]
            pred_rel = predicted[inside] - np.array(
                [np.interp(scan_start_time_s, times, predicted[:, k]) for k in range(3)]
            )
            true_rel = true[inside] - np.array(
                [np.interp(scan_start_time_s, times, true[:, k]) for k in range(3)]
            )
            metrics["intra_scan_max_lateral_displacement_error_nm"] = float(
                np.max(np.hypot(pred_rel[:, 0], pred_rel[:, 1]))
                - np.max(np.hypot(true_rel[:, 0], true_rel[:, 1]))
            )
            metrics["intra_scan_vertical_range_error_nm"] = float(
                (np.max(pred_rel[:, 2]) - np.min(pred_rel[:, 2]))
                - (np.max(true_rel[:, 2]) - np.min(true_rel[:, 2]))
            )
            metrics["intra_scan_lateral_span_x_error_nm"] = float(
                (np.max(pred_rel[:, 0]) - np.min(pred_rel[:, 0]))
                - (np.max(true_rel[:, 0]) - np.min(true_rel[:, 0]))
            )
            metrics["intra_scan_lateral_span_y_error_nm"] = float(
                (np.max(pred_rel[:, 1]) - np.min(pred_rel[:, 1]))
                - (np.max(true_rel[:, 1]) - np.min(true_rel[:, 1]))
            )
    return metrics


def geometric_distortion_error(
    reference_height_nm: np.ndarray,
    predicted_height_nm: np.ndarray,
    ground_truth_height_nm: np.ndarray,
    surface: ReferenceSurface,
    scan: RasterScanResult,
) -> dict[str, Any]:
    """Compare feature-localization errors of predicted and ground-truth images."""
    predicted = feature_localization_errors(
        reference_height_nm,
        predicted_height_nm,
        surface,
        scan,
        image_key="combined_xyz",
    )
    truth = feature_localization_errors(
        reference_height_nm,
        ground_truth_height_nm,
        surface,
        scan,
        image_key="combined_xyz",
    )
    pred_rows = {row["label"]: row for row in predicted["features"]}
    true_rows = {row["label"]: row for row in truth["features"]}
    differences: list[float] = []
    for label in sorted(set(pred_rows) & set(true_rows)):
        p = pred_rows[label]
        t = true_rows[label]
        if (
            p["localization_error_x_nm"] is None
            or p["localization_error_y_nm"] is None
            or t["localization_error_x_nm"] is None
            or t["localization_error_y_nm"] is None
        ):
            continue
        dx = float(p["localization_error_x_nm"] - t["localization_error_x_nm"])
        dy = float(p["localization_error_y_nm"] - t["localization_error_y_nm"])
        differences.append(float(np.hypot(dx, dy)))
    return {
        "geometric_distortion_error_definition": (
            "RMS difference of per-feature localization-error vectors between "
            "predicted and synthetic ground-truth distorted images"
        ),
        "n_features": len(differences),
        "geometric_distortion_error_nm": float(np.sqrt(np.mean(np.square(differences))))
        if differences
        else None,
        "geometric_distortion_error_max_nm": float(np.max(differences))
        if differences
        else None,
        "predicted_feature_localization": predicted,
        "ground_truth_feature_localization": truth,
    }


def image_comparison_metrics(
    reference_height_nm: np.ndarray,
    predicted_height_nm: np.ndarray,
    ground_truth_height_nm: np.ndarray,
    surface: ReferenceSurface,
    scan: RasterScanResult,
    *,
    ssim_data_range_nm: float | None = None,
) -> dict[str, Any]:
    """Image fidelity vs reference surface and vs ground-truth distorted image."""
    reference = np.asarray(reference_height_nm, dtype=float)
    predicted = np.asarray(predicted_height_nm, dtype=float)
    truth = np.asarray(ground_truth_height_nm, dtype=float)
    if ssim_data_range_nm is None:
        finite_ref = reference[np.isfinite(reference)]
        ssim_data_range_nm = float(np.max(finite_ref) - np.min(finite_ref))
    valid = np.isfinite(predicted) & np.isfinite(truth)
    metrics = {
        "predicted_vs_ground_truth_distorted": image_error_metrics(
            truth,
            predicted,
            valid_mask=valid,
            ssim_data_range_nm=ssim_data_range_nm,
        ),
        "predicted_vs_reference_surface": image_error_metrics(
            reference,
            predicted,
            valid_mask=scan.valid_mask,
            ssim_data_range_nm=ssim_data_range_nm,
        ),
        "ground_truth_vs_reference_surface": image_error_metrics(
            reference,
            truth,
            valid_mask=scan.valid_mask,
            ssim_data_range_nm=ssim_data_range_nm,
        ),
        "ssim_data_range_nm": float(ssim_data_range_nm),
        "ssim_reference": "undistorted reference-surface height range, held fixed",
    }
    metrics.update(
        geometric_distortion_error(reference, predicted, truth, surface, scan)
    )
    return metrics


def compare_model_to_truth(
    model: ModelSimulation,
    truth: Any,
    truth_scan: RasterScanResult,
    program: Any,
    surface: ReferenceSurface,
    *,
    scan_start_time_s: float | None = None,
    scan_end_time_s: float | None = None,
) -> dict[str, Any]:
    """Compute thermal, drift, and image metrics of one model against truth.

    ``truth`` is a :class:`synthetic_benchmark.GroundTruthRun`.  The function
    uses object attributes rather than importing the benchmark class, keeping
    the evaluation layer usable for independent experimental references too.
    """
    truth_times = np.asarray(truth.time_s, dtype=float)
    # Thermal predictions at the truth timestamps.
    from .observation_model import states_at_times

    predicted_states = states_at_times(model.thermal, truth_times)
    predicted_sensor = predicted_states[:, :4]
    true_sensor = np.asarray(truth.sensor_true_C, dtype=float)
    temperature_metrics = thermal_metrics(
        predicted_sensor, true_sensor, truth_times, program
    )
    # Drift predictions at the truth timestamps.
    predicted_drift = drift_at_times(model.drift, truth_times)
    predicted_velocity = velocity_at_times(model.drift, truth_times)
    drift = drift_metrics(
        predicted_drift,
        np.asarray(truth.drift_nm, dtype=float),
        predicted_velocity,
        np.asarray(truth.velocity_nm_s, dtype=float),
        truth_times,
        scan_start_time_s=scan_start_time_s,
        scan_end_time_s=scan_end_time_s,
    )
    data_range = float(
        np.max(truth_scan.reference_height_nm) - np.min(truth_scan.reference_height_nm)
    )
    image = image_comparison_metrics(
        truth_scan.reference_height_nm,
        model.scan.image_xyz_nm,
        truth_scan.image_xyz_nm,
        surface,
        truth_scan,
        ssim_data_range_nm=data_range,
    )
    return {
        "model_name": model.model_name,
        "model_kind": model.model_kind,
        "thermal_metrics": temperature_metrics,
        "drift_metrics": drift,
        "image_metrics": image,
    }


__all__ = [
    "ModelSimulation",
    "simulate_phase1_model",
    "simulate_network_model",
    "simulate_truth_scan",
    "thermal_metrics",
    "drift_metrics",
    "geometric_distortion_error",
    "image_comparison_metrics",
    "compare_model_to_truth",
]
