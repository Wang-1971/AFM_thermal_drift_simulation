"""End-to-end forward-simulation pipeline for one thermal protocol.

The pipeline keeps the six modules and their data products separate:

    temperature program -> six-state thermal states -> virtual sensors
    -> XYZ drift -> reference surface/raster scan -> metrics

Only true thermal states are used for the forward physics.  Noisy virtual
sensor readings are produced for observation and future inverse modelling but
are never fed back into drift or raster sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .configuration import InstrumentConfigs
from .drift_model import (
    DriftTrajectory,
    compute_drift,
    drift_reversal_diagnostics,
    relative_drift,
)
from .evaluation import evaluate_protocol
from .raster_scan import (
    RasterScanResult,
    ScanConfig,
    simulate_raster_scan,
)
from .reference_surface import (
    ReferenceSurface,
    build_synthetic_reference_surface,
)
from .temperature_program import TemperatureProgramConfig
from .thermal_model import (
    ThermalResult,
    compute_thermal_diagnostics,
    simulate_thermal,
)
from .virtual_sensors import (
    SENSOR_NAMES,
    SensorConfig,
    SensorResult,
    measure_virtual_sensors,
    sensor_values_on_grid,
)


def run_protocol_comparison(
    fast_program: TemperatureProgramConfig,
    slow_program: TemperatureProgramConfig,
    instrument: InstrumentConfigs,
    scan_config: ScanConfig,
    *,
    reference_surface: ReferenceSurface | None = None,
) -> tuple[ProtocolRun, ProtocolRun]:
    """Run two protocols against one shared instrument and reference surface.

    The shared surface is built once and passed to both runs, guaranteeing that
    image differences are due to the thermal protocol and not a new random
    realization or resampling of the sample.
    """
    if reference_surface is None:
        reference_surface = build_synthetic_reference_surface(
            instrument.reference_surface
        )
    fast_run = run_protocol(
        fast_program,
        instrument,
        scan_config,
        reference_surface=reference_surface,
    )
    slow_run = run_protocol(
        slow_program,
        instrument,
        scan_config,
        reference_surface=reference_surface,
    )
    if fast_run.surface is not slow_run.surface:
        raise RuntimeError("Comparison protocols did not share the same reference surface")
    if fast_run.instrument is not instrument or slow_run.instrument is not instrument:
        raise RuntimeError("Comparison protocols did not share the same instrument")
    return fast_run, slow_run


@dataclass
class ProtocolRun:
    """All simulation products for one temperature protocol."""

    program: TemperatureProgramConfig
    instrument: InstrumentConfigs
    scan_config: ScanConfig
    surface: ReferenceSurface
    thermal_main: ThermalResult
    thermal_full: ThermalResult
    sensors: SensorResult
    drift: DriftTrajectory
    scan: RasterScanResult
    trajectory: pd.DataFrame
    sensor_on_main_grid: np.ndarray
    sensor_true_on_main_grid: np.ndarray
    thermal_diagnostics: dict[str, Any]
    drift_diagnostics: dict[str, Any]
    metrics: dict[str, Any]

    @property
    def name(self) -> str:
        return self.program.name


def _sensor_column_names() -> tuple[str, ...]:
    return tuple(f"{name}_C" for name in SENSOR_NAMES)


def build_trajectory_dataframe(
    *,
    program: TemperatureProgramConfig,
    thermal: ThermalResult,
    drift: DriftTrajectory,
    sensor_values: np.ndarray,
    scan_start_time_s: float,
) -> pd.DataFrame:
    """Build the required synchronized trajectory table.

    Sensor columns contain a reading only at times at which that sensor
    actually sampled.  With the default 1 Hz sensor and 1 s output interval all
    entries are populated; at other sampling rates unsampled entries are NaN
    rather than interpolated noise.  The separate synchronized sensor table
    exported by the pipeline contains the readings at their own timestamps.
    """
    frame = thermal.as_dataframe()
    if frame["time_s"].shape[0] != drift.time_s.size:
        raise ValueError("Thermal and drift trajectories must share the time grid")
    for idx, name in enumerate(_sensor_column_names()):
        frame[name] = sensor_values[:, idx]
    frame["drift_x_nm"] = drift.x_nm
    frame["drift_y_nm"] = drift.y_nm
    frame["drift_z_nm"] = drift.z_nm
    frame["velocity_x_nm_s"] = drift.velocity_nm_s[:, 0]
    frame["velocity_y_nm_s"] = drift.velocity_nm_s[:, 1]
    frame["velocity_z_nm_s"] = drift.velocity_nm_s[:, 2]
    frame["lateral_drift_magnitude_nm"] = drift.lateral_magnitude_nm
    frame["drift_speed_nm_s"] = drift.speed_nm_s
    relative = relative_drift(drift, scan_start_time_s)
    frame["relative_drift_x_nm"] = relative[:, 0]
    frame["relative_drift_y_nm"] = relative[:, 1]
    frame["relative_drift_z_nm"] = relative[:, 2]
    frame["relative_lateral_drift_magnitude_nm"] = np.hypot(relative[:, 0], relative[:, 1])
    hold_start = program.phase_start_time("holding")
    frame["time_since_hold_start_s"] = frame["time_s"] - hold_start
    frame["time_since_scan_start_s"] = frame["time_s"] - scan_start_time_s
    frame["is_holding"] = frame["phase"] == "holding"
    return frame


def run_protocol(
    program: TemperatureProgramConfig,
    instrument: InstrumentConfigs,
    scan_config: ScanConfig,
    *,
    reference_surface: ReferenceSurface | None = None,
) -> ProtocolRun:
    """Execute the complete forward simulation and evaluation for one protocol.

    Parameters
    ----------
    program:
        Temperature protocol.  Protocol files are independent of instrument
        files, so changing one does not alter the other.
    instrument:
        Typed instrument, coupling, sensor, and reference-surface settings.
    scan_config:
        Raster acquisition settings.  The default starts at the beginning of
        the isothermal holding phase.
    reference_surface:
        Optional pre-built surface.  Supplied by the comparison workflow so
        both protocols sample exactly the same ground truth.

    Returns
    -------
    ProtocolRun
        Full, in-memory forward results and metrics.  No files are written;
        the export layer is separate.
    """
    if reference_surface is None:
        reference_surface = build_synthetic_reference_surface(instrument.reference_surface)

    main_times = program.time_grid()
    sensor_cfg: SensorConfig = instrument.sensors
    sensor_times = sensor_cfg.sample_times(program.total_duration_s)
    # The solver receives the union of export, sensor, and stage-boundary
    # times.  This makes true sensor states exact at their own sampling times
    # rather than relying on interpolation of the 1 s export grid.
    solver_times = np.unique(
        np.concatenate(
            [
                main_times,
                sensor_times,
                program.stage_boundaries_s,
            ]
        )
    )
    thermal_full = simulate_thermal(
        program,
        instrument.thermal,
        output_times_s=solver_times,
        include_stage_boundaries=False,
    )
    thermal_main = thermal_full.subset(main_times)
    sensor_result = measure_virtual_sensors(
        thermal_full, sensor_cfg, times_s=sensor_times
    )
    sensor_values, sensor_true = sensor_values_on_grid(sensor_result, main_times)

    drift = compute_drift(thermal_main, instrument.thermo_mechanical)
    scan = simulate_raster_scan(drift, reference_surface, scan_config, program)

    trajectory = build_trajectory_dataframe(
        program=program,
        thermal=thermal_main,
        drift=drift,
        sensor_values=sensor_values,
        scan_start_time_s=scan.scan_start_time_s,
    )
    trajectory["is_scanning"] = (
        (trajectory["time_s"] >= scan.scan_start_time_s - 1.0e-9)
        & (trajectory["time_s"] <= scan.scan_end_time_s + 1.0e-9)
    )
    trajectory.attrs["protocol_name"] = program.name
    trajectory.attrs["random_seed"] = sensor_cfg.random_seed
    trajectory.attrs["sensor_sampling_rate_hz"] = sensor_cfg.sampling_rate_hz
    trajectory.attrs["scan_start_s"] = scan.scan_start_time_s
    trajectory.attrs["scan_end_s"] = scan.scan_end_time_s
    trajectory.attrs["drift_reference"] = scan_config.drift_reference

    thermal_diagnostics = compute_thermal_diagnostics(thermal_full)
    drift_diagnostics = drift_reversal_diagnostics(drift)
    metrics = evaluate_protocol(
        program=program,
        drift=drift,
        scan=scan,
        surface=reference_surface,
    )
    return ProtocolRun(
        program=program,
        instrument=instrument,
        scan_config=scan_config,
        surface=reference_surface,
        thermal_main=thermal_main,
        thermal_full=thermal_full,
        sensors=sensor_result,
        drift=drift,
        scan=scan,
        trajectory=trajectory,
        sensor_on_main_grid=sensor_values,
        sensor_true_on_main_grid=sensor_true,
        thermal_diagnostics=thermal_diagnostics,
        drift_diagnostics=drift_diagnostics,
        metrics=metrics,
    )
