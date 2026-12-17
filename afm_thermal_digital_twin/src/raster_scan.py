"""Time-resolved pixel-by-pixel AFM raster-scan simulation.

This module implements a physically meaningful raster acquisition rather than
applying a global image translation.  Each pixel is acquired at its own time,
so the XYZ drift is interpolated at that time:

    t_ij = t_start + i T_line + ((j + 0.5) / N_x) T_trace

where

    T_line  = T_frame / N_y,
    T_trace = f_trace T_line,
    T_retrace = f_retrace T_line.

The default acquisition is unidirectional: pixels are acquired during the
trace, while the retrace interval is nevertheless included in the line and
frame timing.  An optional dual-channel bidirectional mode also acquires a
retrace image; its timestamps are physically reversed within each line.

Observed height
---------------
With ideal, instantaneous height feedback, no feedback dynamics, and no
flattening or background subtraction::

    x_actual(i,j) = x_nominal(i,j) + delta_dx(t_ij)
    y_actual(i,j) = y_nominal(i,j) + delta_dy(t_ij)
    h_observed(i,j) = h_ref(x_actual, y_actual) + delta_dz(t_ij)

where ``delta_d(t) = d(t) - d(t_scan_start)`` by default.  The optional
``drift_reference="zero"`` mode uses absolute displacement ``d(t)``; this is
useful for a known static offset and for verification tests.  The Z convention
is that positive ``delta_dz`` is a positive apparent-height offset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import numpy as np

from .drift_model import DriftTrajectory, drift_at_times
from .reference_surface import ReferenceSurface, validate_reference_surface_for_scan
from .temperature_program import PHASE_NAMES, TemperatureProgramConfig


@dataclass(frozen=True)
class ScanConfig:
    """Raster acquisition configuration."""

    n_x: int = 192
    n_y: int = 192
    frame_time_s: float = 240.0
    trace_fraction: float = 0.8
    retrace_fraction: float = 0.2
    fast_axis: str = "x"
    slow_axis: str = "y"
    start_at: str = "holding_start"
    start_offset_s: float = 0.0
    drift_reference: str = "scan_start"
    bidirectional: bool = False

    def __post_init__(self) -> None:
        for key in ("n_x", "n_y"):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{key} must be an integer")
            if value < 2:
                raise ValueError(f"{key} must be at least 2")
            object.__setattr__(self, key, int(value))
        if not np.isfinite(self.frame_time_s) or self.frame_time_s <= 0.0:
            raise ValueError("frame_time_s must be finite and strictly positive")
        if not np.isfinite(self.trace_fraction) or not np.isfinite(self.retrace_fraction):
            raise ValueError("trace_fraction and retrace_fraction must be finite")
        if self.trace_fraction <= 0.0 or self.retrace_fraction < 0.0:
            raise ValueError("trace_fraction must be positive and retrace_fraction non-negative")
        if not np.isclose(
            self.trace_fraction + self.retrace_fraction, 1.0, rtol=0.0, atol=1.0e-9
        ):
            raise ValueError("trace_fraction + retrace_fraction must equal 1")
        if self.bidirectional and self.retrace_fraction <= 0.0:
            raise ValueError("Bidirectional mode requires a positive retrace fraction")
        if self.fast_axis != "x" or self.slow_axis != "y":
            raise ValueError(
                "Phase 1 raster timing is implemented for X-fast/Y-slow scanning; "
                f"got fast_axis={self.fast_axis!r}, slow_axis={self.slow_axis!r}"
            )
        if self.start_at not in {
            "absolute",
            "heating_start",
            "holding_start",
            "cooling_start",
            "recovery_start",
        }:
            raise ValueError(
                "start_at must be one of 'absolute', 'heating_start', "
                "'holding_start', 'cooling_start', 'recovery_start'"
            )
        if not np.isfinite(self.start_offset_s):
            raise ValueError("start_offset_s must be finite")
        if self.drift_reference not in {"scan_start", "zero"}:
            raise ValueError("drift_reference must be 'scan_start' or 'zero'")

    @property
    def line_time_s(self) -> float:
        return self.frame_time_s / self.n_y

    @property
    def trace_time_per_line_s(self) -> float:
        return self.trace_fraction * self.line_time_s

    @property
    def retrace_time_per_line_s(self) -> float:
        return self.retrace_fraction * self.line_time_s

    @property
    def pixel_dwell_time_s(self) -> float:
        return self.trace_time_per_line_s / self.n_x

    @property
    def scan_parameters(self) -> dict[str, float | int | str | bool]:
        return {
            "n_x": self.n_x,
            "n_y": self.n_y,
            "frame_time_s": self.frame_time_s,
            "trace_fraction": self.trace_fraction,
            "retrace_fraction": self.retrace_fraction,
            "line_time_s": self.line_time_s,
            "trace_time_per_line_s": self.trace_time_per_line_s,
            "retrace_time_per_line_s": self.retrace_time_per_line_s,
            "pixel_dwell_time_s": self.pixel_dwell_time_s,
            "fast_axis": self.fast_axis,
            "slow_axis": self.slow_axis,
            "start_at": self.start_at,
            "start_offset_s": self.start_offset_s,
            "drift_reference": self.drift_reference,
            "bidirectional": self.bidirectional,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(self.scan_parameters)
        return data

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ScanConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown scan-config keys: {sorted(unknown)}")
        return cls(**{key: values[key] for key in values if key in allowed})


@dataclass
class RasterScanResult:
    """One acquired raster channel (trace, or optionally retrace).

    All coordinate arrays have shape ``(n_y, n_x)``.  ``drift_nm[..., k]`` is
    the per-pixel XYZ displacement actually used for that channel, after the
    requested reference subtraction.  ``absolute_drift_nm[..., k]`` retains the
    absolute displacement for future inverse modelling.
    """

    scan_start_time_s: float
    scan_end_time_s: float
    acquisition_time_s: np.ndarray
    x_nominal_nm: np.ndarray
    y_nominal_nm: np.ndarray
    x_actual_nm: np.ndarray
    y_actual_nm: np.ndarray
    drift_nm: np.ndarray
    absolute_drift_nm: np.ndarray
    valid_mask: np.ndarray
    reference_height_nm: np.ndarray
    image_xy_nm: np.ndarray
    image_z_nm: np.ndarray
    image_xyz_nm: np.ndarray
    config: ScanConfig
    drift_reference_time_s: float | None
    drift_reference_mode: str
    channel: str = "trace"
    retrace: "RasterScanResult | None" = None

    def __post_init__(self) -> None:
        self.acquisition_time_s = np.asarray(self.acquisition_time_s, dtype=float)
        self.x_nominal_nm = np.asarray(self.x_nominal_nm, dtype=float)
        self.y_nominal_nm = np.asarray(self.y_nominal_nm, dtype=float)
        self.x_actual_nm = np.asarray(self.x_actual_nm, dtype=float)
        self.y_actual_nm = np.asarray(self.y_actual_nm, dtype=float)
        self.drift_nm = np.asarray(self.drift_nm, dtype=float)
        self.absolute_drift_nm = np.asarray(self.absolute_drift_nm, dtype=float)
        self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
        self.reference_height_nm = np.asarray(self.reference_height_nm, dtype=float)
        self.image_xy_nm = np.asarray(self.image_xy_nm, dtype=float)
        self.image_z_nm = np.asarray(self.image_z_nm, dtype=float)
        self.image_xyz_nm = np.asarray(self.image_xyz_nm, dtype=float)
        expected = (self.config.n_y, self.config.n_x)
        for name in (
            "acquisition_time_s",
            "x_nominal_nm",
            "y_nominal_nm",
            "x_actual_nm",
            "y_actual_nm",
            "valid_mask",
            "reference_height_nm",
            "image_xy_nm",
            "image_z_nm",
            "image_xyz_nm",
        ):
            if getattr(self, name).shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
        if self.drift_nm.shape != expected + (3,):
            raise ValueError(f"drift_nm must have shape {expected + (3,)}")
        if self.absolute_drift_nm.shape != expected + (3,):
            raise ValueError(f"absolute_drift_nm must have shape {expected + (3,)}")

    @property
    def out_of_bounds_count(self) -> int:
        return int(np.count_nonzero(~self.valid_mask))

    @property
    def out_of_bounds_indices(self) -> np.ndarray:
        """Return ``[row, column]`` pairs for invalid sampling coordinates."""
        return np.argwhere(~self.valid_mask)

    @property
    def images(self) -> dict[str, np.ndarray]:
        return {
            "xy_only": self.image_xy_nm,
            "z_only": self.image_z_nm,
            "combined_xyz": self.image_xyz_nm,
        }

    @property
    def drift_nm_x(self) -> np.ndarray:
        return self.drift_nm[..., 0]

    @property
    def drift_nm_y(self) -> np.ndarray:
        return self.drift_nm[..., 1]

    @property
    def drift_nm_z(self) -> np.ndarray:
        return self.drift_nm[..., 2]

    @property
    def absolute_drift_x_nm(self) -> np.ndarray:
        return self.absolute_drift_nm[..., 0]

    @property
    def absolute_drift_y_nm(self) -> np.ndarray:
        return self.absolute_drift_nm[..., 1]

    @property
    def absolute_drift_z_nm(self) -> np.ndarray:
        return self.absolute_drift_nm[..., 2]


def compute_scan_start_time(
    program: TemperatureProgramConfig, config: ScanConfig
) -> float:
    """Resolve the requested scan start to an absolute experimental time."""
    if config.start_at == "absolute":
        start = float(config.start_offset_s)
    else:
        phase = config.start_at.removesuffix("_start")
        if phase not in PHASE_NAMES:
            raise ValueError(f"Unknown scan start phase {config.start_at!r}")
        start = program.phase_start_time(phase) + config.start_offset_s
    if start < -1.0e-9 or start > program.total_duration_s + 1.0e-9:
        raise ValueError(
            f"Resolved scan start {start:.6g} s lies outside the temperature program"
        )
    start = max(0.0, start)
    end = start + config.frame_time_s
    if end > program.total_duration_s + 1.0e-9:
        raise ValueError(
            f"Scan window [{start:.6g}, {end:.6g}] s exceeds the simulated "
            f"temperature program ({program.total_duration_s:.6g} s)"
        )
    return start


def _nominal_coordinates(
    surface: ReferenceSurface, config: ScanConfig
) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(config.n_x, dtype=float) + 0.5) / config.n_x * surface.fov_width_nm
    y = (np.arange(config.n_y, dtype=float) + 0.5) / config.n_y * surface.fov_height_nm
    x_grid, y_grid = np.meshgrid(x, y)
    return x_grid, y_grid


def _channel_times(
    scan_start: float, config: ScanConfig, *, retrace: bool
) -> np.ndarray:
    line_starts = scan_start + np.arange(config.n_y, dtype=float) * config.line_time_s
    col_fraction = (np.arange(config.n_x, dtype=float) + 0.5) / config.n_x
    if retrace:
        # The retrace starts at the eastern end of the line; columns are
        # retained in display order, so timestamps decrease across a row.
        fraction = 1.0 - col_fraction
        return (
            line_starts[:, None]
            + config.trace_time_per_line_s
            + fraction[None, :] * config.retrace_time_per_line_s
        )
    return line_starts[:, None] + col_fraction[None, :] * config.trace_time_per_line_s


def _build_channel(
    *,
    drift: DriftTrajectory,
    surface: ReferenceSurface,
    config: ScanConfig,
    scan_start: float,
    reference_height_nm: np.ndarray,
    x_nominal_nm: np.ndarray,
    y_nominal_nm: np.ndarray,
    retrace: bool,
    channel_name: str,
) -> RasterScanResult:
    times = _channel_times(scan_start, config, retrace=retrace)
    absolute_drift = drift_at_times(drift, times.ravel()).reshape(times.shape + (3,))
    if config.drift_reference == "scan_start":
        reference_displacement = drift_at_times(
            drift, np.array([scan_start], dtype=float)
        )[0]
        relative_drift = absolute_drift - reference_displacement[None, None, :]
        reference_time = scan_start
        reference_mode = "scan_start"
    else:
        reference_displacement = np.zeros(3, dtype=float)
        relative_drift = absolute_drift
        reference_time = 0.0
        reference_mode = "zero"

    x_actual = x_nominal_nm + relative_drift[..., 0]
    y_actual = y_nominal_nm + relative_drift[..., 1]
    sampled = surface.height(x_actual, y_actual)
    in_bounds = surface.in_bounds(x_actual, y_actual)
    valid = in_bounds & np.isfinite(sampled)
    # The surface interpolator returns NaN outside the domain.  We never wrap
    # or clip; the out-of-bounds state is recorded in valid_mask.
    image_xy = sampled
    image_z = reference_height_nm + relative_drift[..., 2]
    image_xyz = image_xy + relative_drift[..., 2]

    return RasterScanResult(
        scan_start_time_s=float(scan_start),
        scan_end_time_s=float(scan_start + config.frame_time_s),
        acquisition_time_s=times,
        x_nominal_nm=x_nominal_nm,
        y_nominal_nm=y_nominal_nm,
        x_actual_nm=x_actual,
        y_actual_nm=y_actual,
        drift_nm=relative_drift,
        absolute_drift_nm=absolute_drift,
        valid_mask=valid,
        reference_height_nm=reference_height_nm,
        image_xy_nm=image_xy,
        image_z_nm=image_z,
        image_xyz_nm=image_xyz,
        config=config,
        drift_reference_time_s=reference_time,
        drift_reference_mode=reference_mode,
        channel=channel_name,
    )


def simulate_raster_scan(
    drift: DriftTrajectory,
    surface: ReferenceSurface,
    config: ScanConfig,
    program: TemperatureProgramConfig,
) -> RasterScanResult:
    """Simulate the time-resolved raster acquisition.

    Parameters
    ----------
    drift:
        Absolute XYZ drift trajectory.  A shape-preserving cubic interpolation
        is evaluated at each pixel's individual acquisition timestamp.
    surface:
        Ground-truth continuous reference surface.  Its domain must be larger
        than the nominal FOV and its grid finer than the scan grid.
    config:
        Raster and scan-start settings.
    program:
        Temperature program used to resolve the scan start and validate that
        the complete frame lies inside the simulated interval.
    """
    validate_reference_surface_for_scan(surface, config.n_x, config.n_y)
    scan_start = compute_scan_start_time(program, config)
    if scan_start + config.frame_time_s > drift.time_s[-1] + 1.0e-9:
        raise ValueError(
            "Raster acquisition extends beyond the available drift trajectory; "
            "refusing to extrapolate the drift model"
        )

    x_nominal, y_nominal = _nominal_coordinates(surface, config)
    reference_height = surface.height(x_nominal, y_nominal)

    trace = _build_channel(
        drift=drift,
        surface=surface,
        config=config,
        scan_start=scan_start,
        reference_height_nm=reference_height,
        x_nominal_nm=x_nominal,
        y_nominal_nm=y_nominal,
        retrace=False,
        channel_name="trace",
    )
    if config.bidirectional:
        retrace = _build_channel(
            drift=drift,
            surface=surface,
            config=config,
            scan_start=scan_start,
            reference_height_nm=reference_height,
            x_nominal_nm=x_nominal,
            y_nominal_nm=y_nominal,
            retrace=True,
            channel_name="retrace",
        )
        trace.retrace = retrace
    return trace


def with_drift_reference(config: ScanConfig, mode: str) -> ScanConfig:
    """Return a copy of the scan configuration with another drift reference."""
    return replace(config, drift_reference=mode)
