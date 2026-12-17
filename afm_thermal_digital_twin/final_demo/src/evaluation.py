"""Evaluation metrics for simulated AFM drift and image distortion.

The metrics separate three quantities that are often conflated:

1. **Absolute thermal displacement** since the beginning of the temperature
   protocol.  This is a global offset if the scan begins later.
2. **Intra-scan displacement** relative to the scan onset.  This is what
   produces distortion within one frame.
3. **Image error** relative to the same undistorted reference map.  A large
   absolute displacement at scan onset can occur with small intra-scan drift,
   so image error is not a monotonic function of absolute displacement.

Feature-localization errors are measured on isolated Gaussian particles by
comparing sub-pixel intensity-weighted centroids in the observed and reference
maps.  SSIM is a Gaussian-windowed implementation (Wang et al., 2004) with a
fixed data range set from the reference map; the implementation is identified
explicitly rather than being treated as a black-box metric.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter

from .drift_model import (
    AXIS_NAMES,
    DriftTrajectory,
    drift_at_times,
    velocity_at_times,
)
from .raster_scan import RasterScanResult
from .reference_surface import ReferenceSurface


def structural_similarity(
    reference: np.ndarray,
    observed: np.ndarray,
    *,
    data_range: float,
    gaussian_sigma_px: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Gaussian-windowed structural similarity index (SSIM).

    This follows the standard local-statistics formulation

    .. math::

        \\mathrm{SSIM}(x,y) =
        \\frac{(2\\mu_x\\mu_y+C_1)(2\\sigma_{xy}+C_2)}
             {(\\mu_x^2+\\mu_y^2+C_1)(\\sigma_x^2+\\sigma_y^2+C_2)}

    with Gaussian spatial weighting and :math:`C_1=(k_1 L)^2`,
    :math:`C_2=(k_2 L)^2`, where ``L`` is a fixed data range.  Here ``L`` is
    the peak-to-peak height range of the undistorted reference map and is held
    fixed across protocols.  A Gaussian window is a standard variant of the
    original SSIM paper; this implementation is deliberately explicit because
    SSIM values depend on window, constants, and data range.
    """
    x = np.asarray(reference, dtype=float)
    y = np.asarray(observed, dtype=float)
    if x.shape != y.shape:
        raise ValueError("reference and observed images must have the same shape")
    if not np.isfinite(data_range) or data_range <= 0.0:
        raise ValueError("data_range must be finite and strictly positive")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("SSIM requires finite images; handle invalid pixels explicitly")
    if x.size < 4:
        raise ValueError("SSIM requires a non-trivial image")

    mu_x = gaussian_filter(x, sigma=gaussian_sigma_px, mode="reflect")
    mu_y = gaussian_filter(y, sigma=gaussian_sigma_px, mode="reflect")
    sigma_x_sq = gaussian_filter(x * x, sigma=gaussian_sigma_px, mode="reflect") - mu_x**2
    sigma_y_sq = gaussian_filter(y * y, sigma=gaussian_sigma_px, mode="reflect") - mu_y**2
    sigma_xy = gaussian_filter(x * y, sigma=gaussian_sigma_px, mode="reflect") - mu_x * mu_y
    sigma_x_sq = np.maximum(sigma_x_sq, 0.0)
    sigma_y_sq = np.maximum(sigma_y_sq, 0.0)

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return float(np.mean(numerator / denominator))


def image_error_metrics(
    reference_height_nm: np.ndarray,
    observed_height_nm: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    ssim_data_range_nm: float | None = None,
) -> dict[str, Any]:
    """RMSE, MAE, other image errors, and SSIM relative to a reference map.

    Invalid pixels (out-of-bounds sampling or NaNs) are excluded from the error
    metrics and the number excluded is reported.  SSIM is only evaluated when
    the compared image is complete; otherwise it is reported as ``None``.
    """
    reference = np.asarray(reference_height_nm, dtype=float)
    observed = np.asarray(observed_height_nm, dtype=float)
    if reference.shape != observed.shape:
        raise ValueError("reference and observed height maps must have the same shape")
    finite = np.isfinite(reference) & np.isfinite(observed)
    if valid_mask is not None:
        finite &= np.asarray(valid_mask, dtype=bool)
    n_total = reference.size
    n_compared = int(np.count_nonzero(finite))
    metrics: dict[str, Any] = {
        "n_pixels": int(n_total),
        "n_pixels_compared": n_compared,
        "n_pixels_excluded": int(n_total - n_compared),
        "valid_fraction": float(n_compared / n_total),
        "rmse_nm": None,
        "mae_nm": None,
        "mean_signed_error_nm": None,
        "max_abs_error_nm": None,
        "ssim": None,
        "ssim_data_range_nm": None,
    }
    if n_compared == 0:
        return metrics
    difference = observed[finite] - reference[finite]
    metrics["rmse_nm"] = float(np.sqrt(np.mean(difference**2)))
    metrics["mae_nm"] = float(np.mean(np.abs(difference)))
    metrics["mean_signed_error_nm"] = float(np.mean(difference))
    metrics["max_abs_error_nm"] = float(np.max(np.abs(difference)))

    if ssim_data_range_nm is None:
        finite_ref = reference[np.isfinite(reference)]
        reference_range = float(np.max(finite_ref) - np.min(finite_ref))
        ssim_data_range_nm = reference_range if reference_range > 0.0 else 1.0
    metrics["ssim_data_range_nm"] = float(ssim_data_range_nm)
    if n_compared == n_total:
        metrics["ssim"] = structural_similarity(
            reference,
            observed,
            data_range=float(ssim_data_range_nm),
        )
    return metrics


def _feature_centroid(
    image: np.ndarray,
    *,
    x_grid_nm: np.ndarray,
    y_grid_nm: np.ndarray,
    center_x_nm: float,
    center_y_nm: float,
    sigma_nm: float,
    search_radius_nm: float,
    centroid_radius_nm: float,
    smooth_sigma_px: float = 0.8,
) -> dict[str, float] | None:
    """Locate one Gaussian feature by local peak plus intensity-weighted centroid."""
    finite = np.isfinite(image)
    if not np.any(finite):
        return None
    fill_value = float(np.median(image[finite]))
    filled = np.where(finite, image, fill_value)
    smoothed = gaussian_filter(filled, sigma=smooth_sigma_px, mode="nearest")
    distance_expected = np.hypot(x_grid_nm - center_x_nm, y_grid_nm - center_y_nm)
    search_mask = finite & (distance_expected <= search_radius_nm)
    if not np.any(search_mask):
        return None
    search_scores = np.where(search_mask, smoothed, -np.inf)
    peak_flat = int(np.argmax(search_scores))
    peak_row, peak_col = np.unravel_index(peak_flat, image.shape)
    peak_x = float(x_grid_nm[peak_row, peak_col])
    peak_y = float(y_grid_nm[peak_row, peak_col])
    distance_peak = np.hypot(x_grid_nm - peak_x, y_grid_nm - peak_y)
    centroid_mask = finite & (distance_peak <= centroid_radius_nm)
    if np.count_nonzero(centroid_mask) < 3:
        return None
    values = image[centroid_mask]
    baseline = float(np.percentile(values, 10.0))
    weights = np.maximum(values - baseline, 0.0)
    weight_sum = float(weights.sum())
    if weight_sum <= 1.0e-15:
        return None
    centroid_x = float(np.sum(x_grid_nm[centroid_mask] * weights) / weight_sum)
    centroid_y = float(np.sum(y_grid_nm[centroid_mask] * weights) / weight_sum)
    return {
        "x_nm": centroid_x,
        "y_nm": centroid_y,
        "peak_x_nm": peak_x,
        "peak_y_nm": peak_y,
        "baseline_nm": baseline,
    }


def feature_localization_errors(
    reference_height_nm: np.ndarray,
    observed_height_nm: np.ndarray,
    surface: ReferenceSurface,
    scan_result: RasterScanResult,
    *,
    image_key: str = "combined_xyz",
) -> dict[str, Any]:
    """Measure feature localization errors against a fixed reference.

    Only isolated Gaussian particles with catalog labels are used.  The error
    is the observed centroid minus the reference-map centroid, so both maps are
    processed with the same detector.  This isolates image distortion from any
    small rendering bias of the synthetic reference.
    """
    features = [
        item
        for item in surface.feature_catalog
        if item.get("kind") == "gaussian"
    ]
    x_grid = np.asarray(scan_result.x_nominal_nm, dtype=float)
    y_grid = np.asarray(scan_result.y_nominal_nm, dtype=float)
    rows: list[dict[str, Any]] = []
    for item in features:
        sigma = float(item["sigma_nm"])
        search_radius = max(2.5 * sigma + 30.0, 80.0)
        centroid_radius = 2.0 * sigma
        ref_centroid = _feature_centroid(
            reference_height_nm,
            x_grid_nm=x_grid,
            y_grid_nm=y_grid,
            center_x_nm=float(item["center_x_nm"]),
            center_y_nm=float(item["center_y_nm"]),
            sigma_nm=sigma,
            search_radius_nm=search_radius,
            centroid_radius_nm=centroid_radius,
        )
        obs_centroid = _feature_centroid(
            observed_height_nm,
            x_grid_nm=x_grid,
            y_grid_nm=y_grid,
            center_x_nm=float(item["center_x_nm"]),
            center_y_nm=float(item["center_y_nm"]),
            sigma_nm=sigma,
            search_radius_nm=search_radius,
            centroid_radius_nm=centroid_radius,
        )
        row: dict[str, Any] = {
            "label": item["label"],
            "image_key": image_key,
            "catalog_center_x_nm": float(item["center_x_nm"]),
            "catalog_center_y_nm": float(item["center_y_nm"]),
            "search_radius_nm": search_radius,
            "reference_detected_x_nm": None,
            "reference_detected_y_nm": None,
            "observed_detected_x_nm": None,
            "observed_detected_y_nm": None,
            "reference_to_catalog_error_nm": None,
            "observed_to_catalog_error_nm": None,
            "localization_error_x_nm": None,
            "localization_error_y_nm": None,
            "localization_error_nm": None,
        }
        if ref_centroid is not None:
            row["reference_detected_x_nm"] = ref_centroid["x_nm"]
            row["reference_detected_y_nm"] = ref_centroid["y_nm"]
            row["reference_to_catalog_error_nm"] = float(
                np.hypot(
                    ref_centroid["x_nm"] - float(item["center_x_nm"]),
                    ref_centroid["y_nm"] - float(item["center_y_nm"]),
                )
            )
        if obs_centroid is not None:
            row["observed_detected_x_nm"] = obs_centroid["x_nm"]
            row["observed_detected_y_nm"] = obs_centroid["y_nm"]
            row["observed_to_catalog_error_nm"] = float(
                np.hypot(
                    obs_centroid["x_nm"] - float(item["center_x_nm"]),
                    obs_centroid["y_nm"] - float(item["center_y_nm"]),
                )
            )
        if ref_centroid is not None and obs_centroid is not None:
            error_x = obs_centroid["x_nm"] - ref_centroid["x_nm"]
            error_y = obs_centroid["y_nm"] - ref_centroid["y_nm"]
            row["localization_error_x_nm"] = error_x
            row["localization_error_y_nm"] = error_y
            row["localization_error_nm"] = float(np.hypot(error_x, error_y))
        rows.append(row)

    errors = np.array(
        [row["localization_error_nm"] for row in rows if row["localization_error_nm"] is not None],
        dtype=float,
    )
    summary: dict[str, Any] = {
        "image_key": image_key,
        "method": "isolated Gaussian peak + 10th-percentile-subtracted intensity-weighted centroid",
        "n_features_in_catalog": len(features),
        "n_features_localized": int(errors.size),
        "mean_error_nm": float(np.mean(errors)) if errors.size else None,
        "rms_error_nm": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
        "max_error_nm": float(np.max(errors)) if errors.size else None,
        "features": rows,
    }
    return summary


def _window_times(
    drift: DriftTrajectory, start_s: float, end_s: float
) -> np.ndarray:
    inside = drift.time_s[(drift.time_s >= start_s - 1.0e-9) & (drift.time_s <= end_s + 1.0e-9)]
    return np.unique(np.concatenate([[start_s, end_s], inside]))


def _mean_speed(
    drift: DriftTrajectory, times_s: np.ndarray, *, lateral_only: bool = False
) -> float:
    if times_s.size < 2:
        return 0.0
    velocities = velocity_at_times(drift, times_s)
    if lateral_only:
        speed = np.hypot(velocities[:, 0], velocities[:, 1])
    else:
        speed = np.linalg.norm(velocities, axis=1)
    duration = times_s[-1] - times_s[0]
    if duration <= 0.0:
        return 0.0
    return float(trapezoid(speed, times_s) / duration)


def evaluate_protocol(
    *,
    program,
    drift: DriftTrajectory,
    scan: RasterScanResult,
    surface: ReferenceSurface,
) -> dict[str, Any]:
    """Compute the complete metric set for one simulated protocol."""
    trace = scan
    reference = trace.reference_height_nm

    # ------------------------------------------------------------------
    # Absolute drift over the full protocol
    # ------------------------------------------------------------------
    displacement = drift.displacement_nm
    speed = drift.speed_nm_s
    lateral = np.hypot(displacement[:, 0], displacement[:, 1])
    max_abs_axes = np.max(np.abs(displacement), axis=0)
    times_of_axis_max = [
        float(drift.time_s[int(np.argmax(np.abs(displacement[:, idx])))])
        for idx in range(3)
    ]
    full_metrics: dict[str, Any] = {
        "max_abs_dx_nm_full": float(max_abs_axes[0]),
        "max_abs_dy_nm_full": float(max_abs_axes[1]),
        "max_abs_dz_nm_full": float(max_abs_axes[2]),
        "max_lateral_displacement_nm_full": float(np.max(lateral)),
        "max_drift_speed_nm_s_full": float(np.max(speed)),
        "mean_drift_speed_nm_s_full": _mean_speed(
            drift, drift.time_s, lateral_only=False
        ),
        "max_lateral_drift_speed_nm_s_full": float(
            np.max(np.hypot(drift.velocity_nm_s[:, 0], drift.velocity_nm_s[:, 1]))
        ),
        "mean_lateral_drift_speed_nm_s_full": _mean_speed(
            drift, drift.time_s, lateral_only=True
        ),
        "time_of_max_abs_dx_s": times_of_axis_max[0],
        "time_of_max_abs_dy_s": times_of_axis_max[1],
        "time_of_max_abs_dz_s": times_of_axis_max[2],
    }

    # ------------------------------------------------------------------
    # Scan-window metrics from the actual acquisition samples
    # ------------------------------------------------------------------
    scan_start = trace.scan_start_time_s
    scan_end = trace.scan_end_time_s
    displacement_at_scan_start = drift_at_times(
        drift, np.array([scan_start], dtype=float)
    )[0]
    relative = trace.drift_nm
    lateral_rel = np.hypot(relative[..., 0], relative[..., 1])
    vertical = relative[..., 2]
    scan_window_times = _window_times(drift, scan_start, scan_end)
    scan_velocities = velocity_at_times(drift, scan_window_times)
    scan_speed = np.linalg.norm(scan_velocities, axis=1)
    scan_lateral_speed = np.hypot(scan_velocities[:, 0], scan_velocities[:, 1])
    scan_metrics: dict[str, Any] = {
        "scan_start_s": float(scan_start),
        "scan_end_s": float(scan_end),
        "absolute_dx_at_scan_start_nm": float(displacement_at_scan_start[0]),
        "absolute_dy_at_scan_start_nm": float(displacement_at_scan_start[1]),
        "absolute_dz_at_scan_start_nm": float(displacement_at_scan_start[2]),
        "absolute_lateral_at_scan_start_nm": float(
            np.hypot(displacement_at_scan_start[0], displacement_at_scan_start[1])
        ),
        "max_intra_scan_lateral_displacement_nm": float(np.max(lateral_rel)),
        "max_intra_scan_abs_dx_nm": float(np.max(np.abs(relative[..., 0]))),
        "max_intra_scan_abs_dy_nm": float(np.max(np.abs(relative[..., 1]))),
        "max_intra_scan_abs_dz_nm": float(np.max(np.abs(vertical))),
        "intra_scan_vertical_range_nm": float(np.max(vertical) - np.min(vertical)),
        "intra_scan_lateral_span_x_nm": float(
            np.max(relative[..., 0]) - np.min(relative[..., 0])
        ),
        "intra_scan_lateral_span_y_nm": float(
            np.max(relative[..., 1]) - np.min(relative[..., 1])
        ),
        "mean_drift_speed_nm_s_scan": float(np.mean(scan_speed)),
        "max_drift_speed_nm_s_scan": float(np.max(scan_speed)),
        "mean_lateral_speed_nm_s_scan": float(np.mean(scan_lateral_speed)),
        "max_lateral_speed_nm_s_scan": float(np.max(scan_lateral_speed)),
        "mean_velocity_x_nm_s_scan": float(np.mean(scan_velocities[:, 0])),
        "mean_velocity_y_nm_s_scan": float(np.mean(scan_velocities[:, 1])),
        "mean_velocity_z_nm_s_scan": float(np.mean(scan_velocities[:, 2])),
    }

    # ------------------------------------------------------------------
    # Residual drift while the stage temperature is held constant
    # ------------------------------------------------------------------
    hold_start = program.phase_start_time("holding")
    hold_end = program.phase_end_time("holding")
    displacement_at_hold_start = drift_at_times(
        drift, np.array([hold_start], dtype=float)
    )[0]
    displacement_at_hold_end = drift_at_times(
        drift, np.array([hold_end], dtype=float)
    )[0]
    hold_delta = displacement_at_hold_end - displacement_at_hold_start
    hold_times = _window_times(drift, hold_start, hold_end)
    hold_velocities = velocity_at_times(drift, hold_times)
    hold_speed = np.linalg.norm(hold_velocities, axis=1)
    hold_start_velocity = velocity_at_times(
        drift, np.array([hold_start], dtype=float)
    )[0]
    hold_end_velocity = velocity_at_times(
        drift, np.array([hold_end], dtype=float)
    )[0]
    holding_metrics: dict[str, Any] = {
        "holding_start_s": float(hold_start),
        "holding_end_s": float(hold_end),
        "holding_lateral_drift_during_hold_nm": float(
            np.hypot(hold_delta[0], hold_delta[1])
        ),
        "holding_vertical_drift_during_hold_nm": float(hold_delta[2]),
        "holding_dx_during_hold_nm": float(hold_delta[0]),
        "holding_dy_during_hold_nm": float(hold_delta[1]),
        "holding_start_speed_nm_s": float(np.linalg.norm(hold_start_velocity)),
        "holding_end_speed_nm_s": float(np.linalg.norm(hold_end_velocity)),
        "holding_mean_speed_nm_s": float(
            trapezoid(hold_speed, hold_times) / (hold_times[-1] - hold_times[0])
            if hold_times.size > 1
            else 0.0
        ),
        "holding_max_speed_nm_s": float(np.max(hold_speed)),
        "stage_temperature_is_constant_during_hold": True,
    }

    # ------------------------------------------------------------------
    # Images and metrics
    # ------------------------------------------------------------------
    data_range = float(np.max(reference) - np.min(reference))
    if data_range <= 0.0:
        data_range = 1.0
    image_metrics: dict[str, Any] = {
        "reference": image_error_metrics(
            reference,
            reference,
            valid_mask=trace.valid_mask,
            ssim_data_range_nm=data_range,
        )
    }
    for key, image in trace.images.items():
        image_metrics[key] = image_error_metrics(
            reference,
            image,
            valid_mask=trace.valid_mask,
            ssim_data_range_nm=data_range,
        )

    feature_metrics: dict[str, Any] = {}
    for key in ("combined_xyz", "xy_only"):
        feature_metrics[key] = feature_localization_errors(
            reference,
            trace.images[key],
            surface,
            trace,
            image_key=key,
        )

    metrics: dict[str, Any] = {
        "protocol_name": program.name,
        "heating_duration_s": program.heating_duration_s,
        "holding_duration_s": program.holding_duration_s,
        "cooling_duration_s": program.cooling_duration_s,
        "recovery_duration_s": program.recovery_duration_s,
        "initial_temperature_C": program.initial_temperature_C,
        "target_temperature_C": program.target_temperature_C,
        "total_protocol_duration_s": program.total_duration_s,
        "scan_start_relative_to_holding_start_s": float(scan_start - hold_start),
        "ssim_data_range_nm": data_range,
        "out_of_bounds_count": int(trace.out_of_bounds_count),
        "out_of_bounds_fraction": float(
            trace.out_of_bounds_count / trace.valid_mask.size
        ),
        "valid_sampling_fraction": float(np.mean(trace.valid_mask)),
        **full_metrics,
        **scan_metrics,
        "holding_residual": holding_metrics,
        "image_metrics": image_metrics,
        "feature_localization": feature_metrics,
    }
    return metrics


def flatten_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested metric dictionaries for CSV export.

    Lists and dictionaries below scalar leaves are represented by their path;
    the full nested structure remains available in the JSON metrics file.
    """
    flat: dict[str, Any] = {}

    def recurse(value: Any, prefix: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                new_prefix = f"{prefix}_{key}" if prefix else str(key)
                recurse(item, new_prefix)
        elif isinstance(value, (list, tuple, np.ndarray)):
            flat[prefix] = f"<{type(value).__name__} of length {len(value)}>"
        else:
            flat[prefix] = value

    recurse(metrics, "")
    return flat


def localization_table(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect per-feature localization rows from a metrics dictionary."""
    rows: list[dict[str, Any]] = []
    for image_key, summary in metrics.get("feature_localization", {}).items():
        for feature in summary.get("features", []):
            rows.append(dict(feature))
    return rows
