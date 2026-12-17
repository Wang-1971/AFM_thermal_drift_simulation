"""Dataset, configuration, and metric export utilities.

The exported data are explicitly synthetic forward-model outputs.  They are
structured so that Phase 2 can introduce previously extracted HS-AFM drift
trajectories and experimental sensor records without changing the reader
conventions: all arrays carry explicit physical units in their names and all
coordinate/drift fields use nanometres, seconds, and degrees Celsius.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime, timezone
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .configuration import SimulationConfig, write_config_snapshot
from .pipeline import ProtocolRun


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(data: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_jsonable(data), handle, indent=2, allow_nan=False, ensure_ascii=False)
        handle.write("\n")


def _channel_arrays(channel, prefix: str = "") -> dict[str, np.ndarray]:
    return {
        f"{prefix}reference_height_nm": channel.reference_height_nm,
        f"{prefix}observed_xy_only_nm": channel.image_xy_nm,
        f"{prefix}observed_z_only_nm": channel.image_z_nm,
        f"{prefix}observed_combined_xyz_nm": channel.image_xyz_nm,
        f"{prefix}pixel_acquisition_time_s": channel.acquisition_time_s,
        f"{prefix}nominal_x_nm": channel.x_nominal_nm,
        f"{prefix}nominal_y_nm": channel.y_nominal_nm,
        f"{prefix}actual_x_nm": channel.x_actual_nm,
        f"{prefix}actual_y_nm": channel.y_actual_nm,
        f"{prefix}drift_relative_xyz_nm": channel.drift_nm,
        f"{prefix}drift_absolute_xyz_nm": channel.absolute_drift_nm,
        f"{prefix}valid_sampling_mask": channel.valid_mask,
        f"{prefix}out_of_bounds_count": np.array(channel.out_of_bounds_count, dtype=np.int64),
    }


def export_reference_surface_npz(
    surface, path: str | Path
) -> None:
    """Export the high-resolution ground-truth reference surface."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_payload = {
        "name": surface.name,
        "fov_width_nm": surface.fov_width_nm,
        "fov_height_nm": surface.fov_height_nm,
        "feature_catalog": list(surface.feature_catalog),
    }
    np.savez_compressed(
        path,
        x_nm=surface.x_nm,
        y_nm=surface.y_nm,
        height_nm=surface.height_nm,
        fov_width_nm=np.array(surface.fov_width_nm),
        fov_height_nm=np.array(surface.fov_height_nm),
        metadata_json=np.array(json.dumps(metadata_payload)),
    )


def export_protocol_run(
    run: ProtocolRun,
    output_dir: str | Path,
    *,
    config_snapshot: bool = True,
) -> dict[str, Path]:
    """Export all machine-readable products of one protocol run.

    Files written
    -------------
    trajectory.csv
        Required synchronized thermal/drift/sensor trajectory fields.
    sensor_measurements.csv
        Sensor readings and true holder temperatures at sensor sample times.
    drift_mode_contributions.csv
        Thermal feature vector and per-mode XYZ contributions.
    feature_localization.csv
        Per-feature localization results for combined and XY-only images.
    scan_data.npz
        Height maps, coordinates, timestamps, drift, masks, and scan metadata.
    thermal_diagnostics.json, drift_diagnostics.json, metrics.json
        Quantitative diagnostics and evaluation results.
    config_snapshot.yaml
        Exact protocol, instrument, coupling, sensor, surface, and scan config.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    trajectory_path = output_dir / "trajectory.csv"
    run.trajectory.to_csv(trajectory_path, index=False, float_format="%.10g")
    paths["trajectory"] = trajectory_path

    sensor_path = output_dir / "sensor_measurements.csv"
    run.sensors.as_dataframe().to_csv(sensor_path, index=False, float_format="%.10g")
    paths["sensor_measurements"] = sensor_path

    mode_path = output_dir / "drift_mode_contributions.csv"
    run.drift.as_dataframe().to_csv(mode_path, index=False, float_format="%.10g")
    paths["drift_mode_contributions"] = mode_path

    rows: list[dict[str, Any]] = []
    for key, summary in run.metrics.get("feature_localization", {}).items():
        for feature in summary.get("features", []):
            rows.append(dict(feature))
    feature_path = output_dir / "feature_localization.csv"
    pd.DataFrame(rows).to_csv(feature_path, index=False, float_format="%.10g")
    paths["feature_localization"] = feature_path

    npz_path = output_dir / "scan_data.npz"
    arrays = _channel_arrays(run.scan)
    arrays.update(
        {
            "scan_start_time_s": np.array(run.scan.scan_start_time_s),
            "scan_end_time_s": np.array(run.scan.scan_end_time_s),
            "scan_parameters_json": np.array(
                json.dumps(_jsonable(run.scan.config.to_dict()))
            ),
            "drift_reference_mode": np.array(run.scan.drift_reference_mode),
            "drift_reference_time_s": np.array(
                -1.0
                if run.scan.drift_reference_time_s is None
                else run.scan.drift_reference_time_s
            ),
            "data_origin": np.array("synthetic forward simulation (Phase 1)"),
        }
    )
    if run.scan.retrace is not None:
        arrays.update(_channel_arrays(run.scan.retrace, prefix="retrace_"))
    np.savez_compressed(npz_path, **arrays)
    paths["scan_data"] = npz_path

    thermal_diag_path = output_dir / "thermal_diagnostics.json"
    write_json(run.thermal_diagnostics, thermal_diag_path)
    paths["thermal_diagnostics"] = thermal_diag_path

    drift_diag_path = output_dir / "drift_diagnostics.json"
    write_json(run.drift_diagnostics, drift_diag_path)
    paths["drift_diagnostics"] = drift_diag_path

    metrics_path = output_dir / "metrics.json"
    write_json(run.metrics, metrics_path)
    paths["metrics"] = metrics_path

    if config_snapshot:
        snapshot_path = output_dir / "config_snapshot.yaml"
        write_config_snapshot(
            SimulationConfig(
                instrument=run.instrument,
                temperature_program=run.program,
                scan=run.scan_config,
            ),
            snapshot_path,
        )
        paths["config_snapshot"] = snapshot_path

    return paths


def run_metadata(run: ProtocolRun) -> dict[str, Any]:
    """Environment and reproducibility metadata for a run."""
    package_names = ["numpy", "scipy", "matplotlib", "pandas", "PyYAML", "scikit-image"]
    versions: dict[str, str | None] = {}
    for name in package_names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "data_origin": "synthetic forward simulation (Phase 1 digital-twin prototype)",
        "protocol_name": run.program.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": versions,
        "random_seed": run.instrument.sensors.random_seed,
        "sensor_sampling_rate_hz": run.instrument.sensors.sampling_rate_hz,
        "reference_surface_name": run.surface.name,
        "reference_surface_grid": list(run.surface.height_nm.shape),
        "reference_surface_domain_nm": list(run.surface.domain_extent_nm),
        "nominal_fov_nm": [run.surface.fov_width_nm, run.surface.fov_height_nm],
        "scan_start_s": run.scan.scan_start_time_s,
        "scan_end_s": run.scan.scan_end_time_s,
        "drift_reference_mode": run.scan.drift_reference_mode,
    }


def write_run_metadata(run: ProtocolRun, path: str | Path) -> None:
    write_json(run_metadata(run), path)
