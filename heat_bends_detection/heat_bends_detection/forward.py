"""Reproduce the A/B forward comparison through the presentation public API."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import BridgeConfig
from .rows import physical_row_midpoint_times
from .utils import (
    environment_snapshot,
    read_yaml,
    relative_path,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)

AB_METRIC_FIELDS = (
    "program_id",
    "program_name",
    "heating_rate_C_per_s",
    "heating_duration_s",
    "hold_start_s",
    "hold_end_s",
    "scan_start_s",
    "scan_end_s",
    "hold_lateral_drift_nm",
    "hold_end_speed_nm_s",
    "scan_window_endpoint_xy_nm",
    "scan_window_max_xy_nm",
    "image_height_rmse_nm",
    "valid_fraction",
    "common_valid_fraction",
    "rate_ratio_to_A",
    "lateral_only_rmse_nm",
    "vertical_only_rmse_nm",
    "cross_term_mse_nm2",
    "combined_rmse_nm",
    "decomposition_residual_nm2",
    "max_within_line_xy_deviation_nm",
    "max_within_line_xy_deviation_detector_px",
    "median_within_line_xy_deviation_detector_px",
)

_ORIGINAL_SHARED_COLUMNS = (
    "heating_rate_C_per_s",
    "heating_duration_s",
    "hold_start_s",
    "hold_end_s",
    "scan_start_s",
    "scan_end_s",
    "hold_lateral_drift_nm",
    "hold_end_speed_nm_s",
    "image_height_rmse_nm",
    "valid_fraction",
    "common_valid_fraction",
    "rate_ratio_to_A",
)


@dataclass
class ProgramPhysicsMetrics:
    program_id: str
    program_name: str
    heating_rate_C_per_s: float
    heating_duration_s: float
    hold_start_s: float
    hold_end_s: float
    scan_start_s: float
    scan_end_s: float
    hold_lateral_drift_nm: float
    hold_end_speed_nm_s: float
    scan_window_endpoint_xy_nm: float
    scan_window_max_xy_nm: float
    image_height_rmse_nm: float
    valid_fraction: float
    common_valid_fraction: float
    rate_ratio_to_A: float
    lateral_only_rmse_nm: float
    vertical_only_rmse_nm: float
    cross_term_mse_nm2: float
    combined_rmse_nm: float
    decomposition_residual_nm2: float
    max_within_line_xy_deviation_nm: float
    max_within_line_xy_deviation_detector_px: float
    median_within_line_xy_deviation_detector_px: float


@dataclass
class ForwardComparison:
    config: BridgeConfig
    instrument: Any
    scan: Any
    program_a: Any
    program_b: Any
    run_a: Any
    run_b: Any
    common_mask: np.ndarray
    reference_height_nm: np.ndarray
    metrics_a: ProgramPhysicsMetrics
    metrics_b: ProgramPhysicsMetrics
    rate_ratio: float
    modules: SimpleNamespace


def _presentation_modules(presentation_root: Path) -> SimpleNamespace:
    root = Path(presentation_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Presentation package not found: {root}")
    existing = sys.modules.get("src")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file:
            try:
                Path(existing_file).resolve().relative_to(root)
            except ValueError as exc:
                raise RuntimeError(
                    "A package named 'src' is already imported from a different root; "
                    "run the physics command in a clean Python process."
                ) from exc
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import importlib

    return SimpleNamespace(
        configuration=importlib.import_module("src.configuration"),
        reference_surface=importlib.import_module("src.reference_surface"),
        pipeline=importlib.import_module("src.pipeline"),
        drift_model=importlib.import_module("src.drift_model"),
    )


def _xy_norm(values: np.ndarray) -> float:
    return float(math.hypot(float(values[0]), float(values[1])))


def _program_metrics(
    *,
    program_id: str,
    run: Any,
    common_mask: np.ndarray,
    reference_height_nm: np.ndarray,
    modules: SimpleNamespace,
    rate_ratio: float,
    detector_pixel_pitch_x_nm: float,
    detector_pixel_pitch_y_nm: float,
) -> ProgramPhysicsMetrics:
    program = run.program
    drift_at_times = modules.drift_model.drift_at_times
    velocity_at_times = modules.drift_model.velocity_at_times
    relative_drift = modules.drift_model.relative_drift

    hold_start = float(program.phase_start_time("holding"))
    hold_end = float(program.phase_start_time("holding") + program.holding_duration_s)
    scan_start = float(run.scan.scan_start_time_s)
    scan_end = float(run.scan.scan_end_time_s)

    hold_points = drift_at_times(run.drift, np.asarray([hold_start, hold_end], dtype=float))
    hold_lateral = math.hypot(
        float(hold_points[1, 0] - hold_points[0, 0]),
        float(hold_points[1, 1] - hold_points[0, 1]),
    )
    hold_end_velocity = velocity_at_times(run.drift, np.asarray([hold_end], dtype=float))[0]
    hold_end_speed = float(np.linalg.norm(hold_end_velocity))

    scan_relative = relative_drift(
        run.drift, scan_start, np.asarray([scan_start, scan_end], dtype=float)
    )
    scan_window_endpoint = math.hypot(
        float(scan_relative[1, 0]), float(scan_relative[1, 1])
    )
    scan_window_max = float(
        np.max(
            np.hypot(
                np.asarray(run.scan.drift_nm[..., 0], dtype=float),
                np.asarray(run.scan.drift_nm[..., 1], dtype=float),
            )
        )
    )

    common_mask = np.asarray(common_mask, dtype=bool)
    reference = np.asarray(reference_height_nm, dtype=float)
    image_xyz = np.asarray(run.scan.image_xyz_nm, dtype=float)
    image_xy = np.asarray(run.scan.image_xy_nm, dtype=float)
    image_z = np.asarray(run.scan.image_z_nm, dtype=float)

    squared_xyz = (image_xyz[common_mask] - reference[common_mask]) ** 2
    squared_xy = (image_xy[common_mask] - reference[common_mask]) ** 2
    squared_z = (image_z[common_mask] - reference[common_mask]) ** 2
    lateral_only = float(np.sqrt(np.mean(squared_xy)))
    vertical_only = float(np.sqrt(np.mean(squared_z)))
    combined = float(np.sqrt(np.mean(squared_xyz)))
    cross_term = float(np.mean(2.0 * (image_xy[common_mask] - reference[common_mask]) * (image_z[common_mask] - reference[common_mask])))
    decomposition_residual = float(
        np.mean(squared_xyz) - np.mean(squared_xy) - np.mean(squared_z) - cross_term
    )

    row_midpoint_times = physical_row_midpoint_times(run.scan)
    row_midpoint_drift = (
        drift_at_times(run.drift, row_midpoint_times)
        - drift_at_times(run.drift, np.asarray([scan_start], dtype=float))[0][None, :]
    )
    dx_deviation = (
        np.asarray(run.scan.drift_nm[..., 0], dtype=float)
        - row_midpoint_drift[:, 0][:, None]
    )
    dy_deviation = (
        np.asarray(run.scan.drift_nm[..., 1], dtype=float)
        - row_midpoint_drift[:, 1][:, None]
    )
    deviation_nm = np.hypot(dx_deviation, dy_deviation)
    deviation_px = np.hypot(
        dx_deviation / detector_pixel_pitch_x_nm,
        dy_deviation / detector_pixel_pitch_y_nm,
    )

    return ProgramPhysicsMetrics(
        program_id=program_id,
        program_name=str(program.name),
        heating_rate_C_per_s=float(program.heating_rate_C_per_s),
        heating_duration_s=float(program.heating_duration_s),
        hold_start_s=hold_start,
        hold_end_s=hold_end,
        scan_start_s=scan_start,
        scan_end_s=scan_end,
        hold_lateral_drift_nm=hold_lateral,
        hold_end_speed_nm_s=hold_end_speed,
        scan_window_endpoint_xy_nm=scan_window_endpoint,
        scan_window_max_xy_nm=scan_window_max,
        image_height_rmse_nm=combined,
        valid_fraction=float(np.mean(run.scan.valid_mask)),
        common_valid_fraction=float(np.mean(common_mask)),
        rate_ratio_to_A=float(rate_ratio),
        lateral_only_rmse_nm=lateral_only,
        vertical_only_rmse_nm=vertical_only,
        cross_term_mse_nm2=cross_term,
        combined_rmse_nm=combined,
        decomposition_residual_nm2=decomposition_residual,
        max_within_line_xy_deviation_nm=float(np.max(deviation_nm)),
        max_within_line_xy_deviation_detector_px=float(np.max(deviation_px)),
        median_within_line_xy_deviation_detector_px=float(np.median(deviation_px)),
    )


def _temperature_sensor_summary(program_id: str, run: Any) -> Dict[str, Any]:
    program = run.program
    thermal = run.thermal_main
    times = np.asarray(thermal.time_s, dtype=float)
    hold_start = float(program.phase_start_time("holding"))
    hold_end = float(hold_start + program.holding_duration_s)

    def at(values: np.ndarray, time_s: float) -> float:
        return float(np.interp(time_s, times, np.asarray(values, dtype=float)))

    temperatures = np.asarray(thermal.temperatures_C, dtype=float)
    sensors = run.sensors
    enabled = [index for index, flag in enumerate(sensors.enabled) if flag]
    measurement = np.asarray(sensors.measurements_C, dtype=float)
    truth = np.asarray(sensors.true_temperatures_C, dtype=float)
    if enabled:
        noise = measurement[:, enabled] - truth[:, enabled]
        noise_rms = float(np.sqrt(np.nanmean(noise**2)))
    else:
        noise_rms = float("nan")

    return {
        "program_id": program_id,
        "stage_hold_start_C": at(thermal.stage_temperature_C, hold_start),
        "stage_hold_end_C": at(thermal.stage_temperature_C, hold_end),
        "holder_mean_hold_start_C": at(thermal.holder_mean_C, hold_start),
        "holder_mean_hold_end_C": at(thermal.holder_mean_C, hold_end),
        "frame_hold_end_C": at(temperatures[:, 4], hold_end),
        "scanner_hold_end_C": at(temperatures[:, 5], hold_end),
        "sensor_noise_rms_C": noise_rms,
        "sensor_noise_std_config_C": float(sensors.config.noise_std_C),
        "sensor_sampling_rate_hz": float(sensors.config.sampling_rate_hz),
        "sensor_random_seed": int(sensors.config.random_seed),
    }


def run_forward_comparison(config: BridgeConfig) -> ForwardComparison:
    modules = _presentation_modules(config.presentation_root)
    configuration = modules.configuration
    instrument = configuration.load_instrument_configs(config.instrument_path)
    scan = configuration.load_scan_config(config.scan_path)
    program_a = configuration.load_temperature_program(config.program_a_path)
    program_b = configuration.load_temperature_program(config.program_b_path)
    surface = modules.reference_surface.build_synthetic_reference_surface(
        instrument.reference_surface
    )
    run_a, run_b = modules.pipeline.run_protocol_comparison(
        program_a, program_b, instrument, scan, reference_surface=surface
    )
    common = np.asarray(run_a.scan.valid_mask, dtype=bool) & np.asarray(
        run_b.scan.valid_mask, dtype=bool
    )
    reference = np.asarray(run_a.scan.reference_height_nm, dtype=float)
    pitch_x = float(config.replay["fov_width_nm"]) / float(
        config.replay["detector_image_width_px"]
    )
    pitch_y = float(config.replay["fov_height_nm"]) / float(
        config.replay["detector_image_height_px"]
    )
    rate_ratio = float(program_b.heating_rate_C_per_s / program_a.heating_rate_C_per_s)
    metrics_a = _program_metrics(
        program_id="A",
        run=run_a,
        common_mask=common,
        reference_height_nm=reference,
        modules=modules,
        rate_ratio=1.0,
        detector_pixel_pitch_x_nm=pitch_x,
        detector_pixel_pitch_y_nm=pitch_y,
    )
    metrics_b = _program_metrics(
        program_id="B",
        run=run_b,
        common_mask=common,
        reference_height_nm=reference,
        modules=modules,
        rate_ratio=rate_ratio,
        detector_pixel_pitch_x_nm=pitch_x,
        detector_pixel_pitch_y_nm=pitch_y,
    )
    return ForwardComparison(
        config=config,
        instrument=instrument,
        scan=scan,
        program_a=program_a,
        program_b=program_b,
        run_a=run_a,
        run_b=run_b,
        common_mask=common,
        reference_height_nm=reference,
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        rate_ratio=rate_ratio,
        modules=modules,
    )


def _read_original_metrics(path: Path) -> Dict[str, Dict[str, float]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result: Dict[str, Dict[str, float]] = {}
    for row in rows:
        program = str(row["protocol"])
        result[program] = {key: float(value) for key, value in row.items() if key != "protocol"}
    return result


def _write_ab_outputs(
    comparison: ForwardComparison,
    run_id: str,
    physics_dir: Path,
) -> Dict[str, Any]:
    config = comparison.config
    metrics = {"A": comparison.metrics_a, "B": comparison.metrics_b}
    metric_rows = [asdict(metrics[key]) for key in ("A", "B")]
    write_csv(physics_dir / "ab_metrics.csv", metric_rows, AB_METRIC_FIELDS)

    definitions = {
        "hold_lateral_drift_nm": (
            "Norm of the XY displacement difference between hold start and hold end."
        ),
        "hold_end_speed_nm_s": "Norm of the instantaneous XYZ drift velocity at hold end.",
        "scan_window_endpoint_xy_nm": (
            "Norm of the XY displacement difference between scan start and scan end."
        ),
        "scan_window_max_xy_nm": (
            "Maximum scan-relative XY displacement magnitude over all acquired pixels."
        ),
        "image_height_rmse_nm": (
            "Root-mean-square height error of the combined XYZ distorted scan image "
            "relative to the reference height map on the common valid mask."
        ),
        "valid_fraction": "Fraction of nominally sampled pixels inside the reference surface.",
        "common_valid_fraction": "Fraction of pixels valid in both A and B.",
        "rate_ratio_to_A": "Heating rate of the program divided by the A heating rate.",
        "lateral_only_rmse_nm": "RMSE of the XY-only image residual on the common valid mask.",
        "vertical_only_rmse_nm": "RMSE of the Z-only image residual on the common valid mask.",
        "cross_term_mse_nm2": (
            "Mean of 2 * (XY residual) * (Z residual) in the squared-error decomposition."
        ),
        "combined_rmse_nm": "RMSE of the combined XYZ image residual on the common valid mask.",
        "decomposition_residual_nm2": (
            "Mean combined squared error minus the two residual terms and the cross term."
        ),
        "max_within_line_xy_deviation_nm": (
            "Maximum per-pixel XY drift deviation from the active-line midpoint value."
        ),
        "max_within_line_xy_deviation_detector_px": (
            "Same deviation converted with the declared detector field of view."
        ),
        "median_within_line_xy_deviation_detector_px": (
            "Median per-pixel XY drift deviation from the active-line midpoint value, "
            "in declared detector pixels."
        ),
    }
    units = {
        "time": "s",
        "temperature": "degC",
        "displacement": "nm",
        "speed": "nm/s",
        "mse": "nm^2",
        "fraction": "1",
        "detector_pixel": "px",
    }
    write_json(
        physics_dir / "ab_metrics.json",
        {
            "origin": "newly_computed_in_this_run",
            "run_id": run_id,
            "units": units,
            "definitions": definitions,
            "programs": {key: asdict(value) for key, value in metrics.items()},
        },
    )

    residual_fields = (
        "program_id",
        "lateral_only_rmse_nm",
        "vertical_only_rmse_nm",
        "cross_term_mse_nm2",
        "combined_rmse_nm",
        "decomposition_residual_nm2",
    )
    residual_rows = [
        {
            "program_id": key,
            "lateral_only_rmse_nm": asdict(value)["lateral_only_rmse_nm"],
            "vertical_only_rmse_nm": asdict(value)["vertical_only_rmse_nm"],
            "cross_term_mse_nm2": asdict(value)["cross_term_mse_nm2"],
            "combined_rmse_nm": asdict(value)["combined_rmse_nm"],
            "decomposition_residual_nm2": asdict(value)["decomposition_residual_nm2"],
        }
        for key, value in metrics.items()
    ]
    write_csv(physics_dir / "residual_decomposition.csv", residual_rows, residual_fields)

    sensor_fields = (
        "program_id",
        "stage_hold_start_C",
        "stage_hold_end_C",
        "holder_mean_hold_start_C",
        "holder_mean_hold_end_C",
        "frame_hold_end_C",
        "scanner_hold_end_C",
        "sensor_noise_rms_C",
        "sensor_noise_std_config_C",
        "sensor_sampling_rate_hz",
        "sensor_random_seed",
    )
    sensor_rows = [
        _temperature_sensor_summary("A", comparison.run_a),
        _temperature_sensor_summary("B", comparison.run_b),
    ]
    write_csv(physics_dir / "temperature_sensor_summary.csv", sensor_rows, sensor_fields)

    change_fields = (
        "metric",
        "A",
        "B",
        "B_minus_A",
        "percent_change_B_vs_A",
    )
    change_rows = []
    for field in (
        "hold_lateral_drift_nm",
        "scan_window_endpoint_xy_nm",
        "scan_window_max_xy_nm",
        "image_height_rmse_nm",
        "lateral_only_rmse_nm",
        "vertical_only_rmse_nm",
        "cross_term_mse_nm2",
    ):
        value_a = float(getattr(comparison.metrics_a, field))
        value_b = float(getattr(comparison.metrics_b, field))
        percent = (value_b / value_a - 1.0) * 100.0 if value_a != 0.0 else float("nan")
        change_rows.append(
            {
                "metric": field,
                "A": value_a,
                "B": value_b,
                "B_minus_A": value_b - value_a,
                "percent_change_B_vs_A": percent,
            }
        )
    write_csv(physics_dir / "percentage_changes.csv", change_rows, change_fields)

    try:
        model_summary = asdict(comparison.instrument)
    except TypeError:
        model_summary = {
            "thermal": asdict(comparison.instrument.thermal),
            "thermo_mechanical": asdict(comparison.instrument.thermo_mechanical),
            "sensors": asdict(comparison.instrument.sensors),
            "reference_surface": asdict(comparison.instrument.reference_surface),
        }
    write_json(
        physics_dir / "model_configuration_summary.json",
        {
            "origin": "read_from_presentation_package_configs",
            "source_config": config.relative_to_project(config.instrument_path),
            "config_sha256": sha256_file(config.instrument_path),
            "instrument": model_summary,
        },
    )

    original_metrics = _read_original_metrics(config.original_metrics_path)
    verified_columns = [
        column for column in _ORIGINAL_SHARED_COLUMNS if column in original_metrics.get("A", {})
    ]
    comparison_rows = []
    max_diffs: Dict[str, float] = {}
    for program_id in ("A", "B"):
        computed = asdict(metrics[program_id])
        original = original_metrics.get(program_id, {})
        for column in verified_columns:
            original_value = float(original[column])
            computed_value = float(computed[column])
            difference = abs(computed_value - original_value)
            max_diffs[column] = max(max_diffs.get(column, 0.0), difference)
            comparison_rows.append(
                {
                    "program_id": program_id,
                    "column": column,
                    "original": original_value,
                    "recomputed": computed_value,
                    "absolute_difference": difference,
                }
            )
    write_csv(
        physics_dir / "original_vs_recomputed.csv",
        comparison_rows,
        ("program_id", "column", "original", "recomputed", "absolute_difference"),
    )

    program_a_yaml = read_yaml(config.program_a_path)
    program_b_yaml = read_yaml(config.program_b_path)
    differing_keys = sorted(
        key
        for key in set(program_a_yaml) | set(program_b_yaml)
        if program_a_yaml.get(key) != program_b_yaml.get(key)
    )
    intended_keys = ["heating_duration_s"]
    metadata_keys = ["name"]
    input_difference_ok = sorted(set(differing_keys) - {"name"}) == sorted(intended_keys)

    verification = {
        "origin": "newly_computed_verification_of_imported_reference",
        "original_metrics_file": config.relative_to_project(config.original_metrics_path),
        "original_metrics_sha256": sha256_file(config.original_metrics_path),
        "verified_columns": verified_columns,
        "max_absolute_difference": max_diffs,
        "matched": all(value <= 1.0e-9 for value in max_diffs.values()),
        "program_configuration": {
            "program_a_file": config.relative_to_project(config.program_a_path),
            "program_b_file": config.relative_to_project(config.program_b_path),
            "differing_keys_including_metadata": differing_keys,
            "intended_physical_input_difference": intended_keys,
            "metadata_only_difference": metadata_keys,
            "only_intended_physical_input_differs": input_difference_ok,
            "program_a_sha256": sha256_file(config.program_a_path),
            "program_b_sha256": sha256_file(config.program_b_path),
            "instrument_sha256": sha256_file(config.instrument_path),
            "scan_sha256": sha256_file(config.scan_path),
            "rate_ratio": comparison.rate_ratio,
            "rate_ratio_expected": float(config.physics["expected_rate_ratio"]),
            "heating_duration_ratio": float(
                comparison.program_b.heating_duration_s
                / comparison.program_a.heating_duration_s
            ),
        },
        "user_reported_rounded_crosscheck": {
            "source": "task prompt; rounded user-reported values, not used as computed results",
            "A": {"hold_lateral_drift_nm": 36.06, "image_height_rmse_nm": 1.397},
            "B": {"hold_lateral_drift_nm": 28.59, "image_height_rmse_nm": 1.539},
        },
        "presentation_package": {
            "root": config.relative_to_project(config.presentation_root),
            "notebook": config.relative_to_project(config.original_notebook_path),
            "notebook_sha256": sha256_file(config.original_notebook_path),
            "manifest_sha256": sha256_file(config.presentation_root / "MANIFEST.json")
            if (config.presentation_root / "MANIFEST.json").is_file()
            else None,
        },
    }
    write_json(physics_dir / "verification.json", verification)

    return {
        "metrics": metrics,
        "verification": verification,
    }


def _write_trajectories(
    comparison: ForwardComparison,
    run_id: str,
    trajectories_dir: Path,
) -> Dict[str, Any]:
    config = comparison.config
    rows_by_program: Dict[str, List[Dict[str, Any]]] = {}
    program_metadata: Dict[str, Any] = {}
    for program_id, run in (("A", comparison.run_a), ("B", comparison.run_b)):
        times = np.asarray(run.drift.time_s, dtype=float)
        if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0):
            raise ValueError(f"Program {program_id} trajectory times are not strictly increasing")
        absolute = np.asarray(run.drift.displacement_nm, dtype=float)
        relative = np.asarray(
            comparison.modules.drift_model.relative_drift(
                run.drift, run.scan.scan_start_time_s, times
            ),
            dtype=float,
        )
        hold_start = float(run.program.phase_start_time("holding"))
        scan_start = float(run.scan.scan_start_time_s)
        scan_end = float(run.scan.scan_end_time_s)
        rows = []
        for index, time_s in enumerate(times):
            rows.append(
                {
                    "program_id": program_id,
                    "time_s_abs": float(time_s),
                    "time_s_from_hold_onset": float(time_s - hold_start),
                    "x_nm": float(absolute[index, 0]),
                    "y_nm": float(absolute[index, 1]),
                    "z_nm": float(absolute[index, 2]),
                    "x_nm_scan_relative": float(relative[index, 0]),
                    "y_nm_scan_relative": float(relative[index, 1]),
                    "z_nm_scan_relative": float(relative[index, 2]),
                    "in_scan_window": bool(scan_start <= time_s <= scan_end),
                }
            )
        filename = f"program_{program_id}_trajectory.csv"
        write_csv(
            trajectories_dir / filename,
            rows,
            (
                "program_id",
                "time_s_abs",
                "time_s_from_hold_onset",
                "x_nm",
                "y_nm",
                "z_nm",
                "x_nm_scan_relative",
                "y_nm_scan_relative",
                "z_nm_scan_relative",
                "in_scan_window",
            ),
        )
        rows_by_program[program_id] = rows
        program_metadata[program_id] = {
            "program_name": str(run.program.name),
            "program_file": config.relative_to_project(
                config.program_a_path if program_id == "A" else config.program_b_path
            ),
            "program_file_sha256": sha256_file(
                config.program_a_path if program_id == "A" else config.program_b_path
            ),
            "trajectory_file": config.relative_to_project(trajectories_dir / filename),
            "rows": len(rows),
            "first_time_s": float(times[0]),
            "last_time_s": float(times[-1]),
            "time_step_s": float(np.median(np.diff(times))),
            "monotonic_time": True,
            "hold_start_s": hold_start,
            "hold_end_s": float(hold_start + run.program.holding_duration_s),
            "scan_start_s": scan_start,
            "scan_end_s": scan_end,
            "scan_window_inside_trajectory": bool(
                times[0] <= scan_start and scan_end <= times[-1]
            ),
            "heating_duration_s": float(run.program.heating_duration_s),
            "heating_rate_C_per_s": float(run.program.heating_rate_C_per_s),
            "absolute_total_duration_s": float(run.program.total_duration_s),
        }

    scan_parameters = comparison.scan.scan_parameters
    scan_parameters = {
        key: (value if not isinstance(value, np.generic) else value.item())
        for key, value in scan_parameters.items()
    }
    metadata = {
        "origin": "newly_computed_in_this_run",
        "run_id": run_id,
        "generated_at": utc_now(),
        "time_origin": "seconds from the start of each temperature program (t = 0)",
        "displacement_reference": (
            "absolute displacement is the model displacement relative to the initialized "
            "instrument state; scan_relative displacement subtracts the displacement at "
            "the program scan start"
        ),
        "units": {"time": "s", "displacement": "nm"},
        "trajectory_time_grid": "1 s native program output grid",
        "programs": program_metadata,
        "instrument_file": config.relative_to_project(config.instrument_path),
        "instrument_file_sha256": sha256_file(config.instrument_path),
        "scan_file": config.relative_to_project(config.scan_path),
        "scan_file_sha256": sha256_file(config.scan_path),
        "scan_geometry": scan_parameters,
        "reference_surface": {
            "fov_width_nm": float(comparison.instrument.reference_surface.fov_width_nm),
            "fov_height_nm": float(comparison.instrument.reference_surface.fov_height_nm),
            "grid_resolution_x": int(comparison.instrument.reference_surface.grid_resolution_x),
            "grid_resolution_y": int(comparison.instrument.reference_surface.grid_resolution_y),
        },
        "sensor_configuration": model_sensor_summary(comparison.instrument),
        "drift_reference_mode": str(comparison.run_a.scan.drift_reference_mode),
        "constant_offset_policy": {
            "absolute_offset_retained_in_trajectory": True,
            "scan_start_offset_removed_for_detector_replay": True,
        },
        "presentation_package": {
            "root": config.relative_to_project(config.presentation_root),
            "notebook": config.relative_to_project(config.original_notebook_path),
            "notebook_sha256": sha256_file(config.original_notebook_path),
            "metrics_file": config.relative_to_project(config.original_metrics_path),
            "metrics_sha256": sha256_file(config.original_metrics_path),
        },
        "source": "When Heat Bends the Image Phase 1 public forward API",
        "environment": environment_snapshot(),
    }
    write_json(trajectories_dir / "trajectory_metadata.json", metadata)
    return metadata


def model_sensor_summary(instrument: Any) -> Dict[str, Any]:
    sensors = instrument.sensors
    return {
        "noise_std_C": float(sensors.noise_std_C),
        "sampling_rate_hz": float(sensors.sampling_rate_hz),
        "random_seed": int(sensors.random_seed),
        "enabled": [bool(flag) for flag in sensors.enabled],
        "bias_C": [float(value) for value in sensors.bias_C],
    }


def execute_physics(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    physics_dir = run_dir / "physics"
    trajectories_dir = run_dir / "trajectories"
    if physics_dir.exists() and any(physics_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Physics output already exists: {physics_dir}. Use --overwrite to replace it."
        )
    physics_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    comparison = run_forward_comparison(config)
    result = _write_ab_outputs(comparison, run_id, physics_dir)
    trajectory_metadata = _write_trajectories(comparison, run_id, trajectories_dir)
    write_json(
        physics_dir / "physics_environment.json",
        {
            "run_id": run_id,
            "generated_at": utc_now(),
            "environment": environment_snapshot(),
            "config": {
                "presentation_root": config.relative_to_project(config.presentation_root),
                "program_a": config.relative_to_project(config.program_a_path),
                "program_b": config.relative_to_project(config.program_b_path),
                "instrument": config.relative_to_project(config.instrument_path),
                "scan": config.relative_to_project(config.scan_path),
            },
        },
    )
    return {
        "run_id": run_id,
        "physics_dir": physics_dir,
        "trajectories_dir": trajectories_dir,
        "metrics": result["metrics"],
        "verification": result["verification"],
        "trajectory_metadata": trajectory_metadata,
    }
