"""Ingestion and preprocessing interface for real HS-AFM thermal-drift data.

The recommended wide CSV/NPZ schema is::

    experiment_id
    time_s
    stage_temperature_C
    sensor_1_C ... sensor_4_C
    drift_x_nm, drift_y_nm, drift_z_nm

Optional fields include frame timing, frame rate, pixel size, scan direction,
per-channel uncertainties, ambient temperature, and a declared drift-reference
time.  No low-frequency component is removed automatically: detrending or
smoothing would remove the thermal signal that Phase 2 is intended to identify.

Three data-availability modes are kept separate:

* Mode A -- synthetic calibration with known ground truth.
* Mode B -- real synchronized temperature and HS-AFM drift measurements.
* Mode C -- drift-only experimental analysis.

Mode B and Mode C are implemented as interfaces.  They are not claimed to be
populated or validated here because no real experimental files were supplied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit

from .observation_model import (
    DriftObservation,
    ObservationDataset,
    SignConvention,
    TemperatureObservation,
    frame_average_timeseries,
)
from .state_space import AXIS_NAMES


class DataAvailabilityMode(str, Enum):
    SYNTHETIC_CALIBRATION = "A"
    EXPERIMENTAL_CALIBRATION = "B"
    DRIFT_ONLY = "C"


class DuplicateTimestampPolicy(str, Enum):
    ERROR = "error"
    KEEP_FIRST = "keep_first"
    KEEP_LAST = "keep_last"
    MEAN = "mean"


@dataclass(frozen=True)
class CoordinateTransformConfig:
    """Optional geometric transformation of input drift trajectories.

    The applied order is: rotation about Z, axis permutation, per-axis scale,
    then per-axis offset.  Rotation is in the sample-holder frame; a positive
    angle rotates +X toward +Y.
    """

    axis_permutation: tuple[int, int, int] = (0, 1, 2)
    axis_signs: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rotation_deg: float = 0.0
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    offset_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        order = tuple(int(i) for i in self.axis_permutation)
        signs = tuple(float(s) for s in self.axis_signs)
        scale = tuple(float(s) for s in self.scale)
        offset = tuple(float(o) for o in self.offset_nm)
        if len(order) != 3 or sorted(order) != [0, 1, 2]:
            raise ValueError("axis_permutation must be a permutation of (0, 1, 2)")
        if len(signs) != 3 or any(s not in (-1.0, 1.0) for s in signs):
            raise ValueError("axis_signs must be three values in {-1, +1}")
        if len(scale) != 3 or any(not np.isfinite(s) or s == 0.0 for s in scale):
            raise ValueError("scale must contain three finite non-zero values")
        if len(offset) != 3 or any(not np.isfinite(o) for o in offset):
            raise ValueError("offset_nm must contain three finite values")
        if not np.isfinite(self.rotation_deg):
            raise ValueError("rotation_deg must be finite")
        object.__setattr__(self, "axis_permutation", order)
        object.__setattr__(self, "axis_signs", signs)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "offset_nm", offset)


@dataclass(frozen=True)
class ExperimentalDataConfig:
    """Unit, sign, timestamp, and alignment settings for experimental data."""

    temperature_unit: str = "C"
    displacement_unit: str = "nm"
    time_unit: str = "s"
    sign_convention: SignConvention = field(default_factory=SignConvention)
    coordinate_transform: CoordinateTransformConfig = field(
        default_factory=CoordinateTransformConfig
    )
    duplicate_timestamp_policy: DuplicateTimestampPolicy = DuplicateTimestampPolicy.ERROR
    sort_timestamps: bool = False
    observation_mode: str = "instantaneous"
    drift_reference_time_s: float | None = None
    apply_reference_alignment: bool = False
    interpolation: str = "pchip"
    max_gap_s: float | None = None

    def __post_init__(self) -> None:
        if self.temperature_unit not in {"C", "K"}:
            raise ValueError("temperature_unit must be 'C' or 'K'")
        if self.displacement_unit not in {"nm", "um", "µm"}:
            raise ValueError("displacement_unit must be 'nm' or 'um'")
        if self.time_unit not in {"s", "ms"}:
            raise ValueError("time_unit must be 's' or 'ms'")
        if self.observation_mode not in {"instantaneous", "frame_averaged"}:
            raise ValueError("observation_mode must be 'instantaneous' or 'frame_averaged'")
        if self.interpolation not in {"pchip", "linear"}:
            raise ValueError("interpolation must be 'pchip' or 'linear'")
        if self.max_gap_s is not None and (
            not np.isfinite(self.max_gap_s) or self.max_gap_s <= 0.0
        ):
            raise ValueError("max_gap_s must be finite and positive when supplied")


def _metadata_from_path(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError("experimental metadata YAML root must be a mapping")
    return dict(data)


def _convert_temperature(values: np.ndarray, unit: str) -> np.ndarray:
    return values - 273.15 if unit == "K" else values


def _convert_displacement(values: np.ndarray, unit: str) -> np.ndarray:
    return values * 1000.0 if unit in {"um", "µm"} else values


def _convert_time(values: np.ndarray, unit: str) -> np.ndarray:
    return values / 1000.0 if unit == "ms" else values


def apply_drift_transform(
    drift_nm: np.ndarray, transform: CoordinateTransformConfig
) -> np.ndarray:
    """Apply the configured geometric transformation to physical sampling drift."""
    values = np.asarray(drift_nm, dtype=float)
    if values.shape[-1] != 3:
        raise ValueError("Drift arrays must end with three XYZ components")
    finite = np.isfinite(values)
    safe = np.where(finite, values, 0.0)
    theta = np.deg2rad(transform.rotation_deg)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    # Apply the row-vector convention explicitly to avoid ambiguity.  Missing
    # components must not silently become finite zeros; only outputs whose
    # source components are all available can be computed.
    out = safe @ rotation.T
    dependency = np.abs(rotation) > 1.0e-15
    missing = ~finite
    missing_after_rotation = (
        missing.astype(int) @ dependency.T.astype(int)
    ) > 0
    permutation = list(transform.axis_permutation)
    out = out[..., permutation]
    missing_after_rotation = missing_after_rotation[..., permutation]
    out = out * np.asarray(transform.scale, dtype=float)
    out = out + np.asarray(transform.offset_nm, dtype=float)
    out = out * np.asarray(transform.axis_signs, dtype=float)
    out = np.where(missing_after_rotation, np.nan, out)
    return out


@dataclass
class ExperimentalTrajectory:
    """One raw experimental run, preserving missingness and frame metadata."""

    experiment_id: str
    time_s: np.ndarray
    stage_temperature_C: np.ndarray
    sensor_temperatures_C: np.ndarray
    drift_nm: np.ndarray
    sensor_uncertainty_C: np.ndarray
    drift_uncertainty_nm: np.ndarray
    frame_index: np.ndarray | None
    frame_start_time_s: np.ndarray | None
    frame_end_time_s: np.ndarray | None
    frame_rate_Hz: float | None
    pixel_size_nm: float | None
    scan_direction: str | None
    ambient_temperature_C: float | None
    drift_reference_time_s: float | None
    reference_aligned: bool
    config: ExperimentalDataConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.stage_temperature_C = np.asarray(self.stage_temperature_C, dtype=float)
        self.sensor_temperatures_C = np.asarray(self.sensor_temperatures_C, dtype=float)
        self.drift_nm = np.asarray(self.drift_nm, dtype=float)
        self.sensor_uncertainty_C = np.asarray(self.sensor_uncertainty_C, dtype=float)
        self.drift_uncertainty_nm = np.asarray(self.drift_uncertainty_nm, dtype=float)
        n = self.time_s.size
        if self.stage_temperature_C.shape != (n,):
            raise ValueError("stage_temperature_C must have shape (n_times,)")
        if self.sensor_temperatures_C.shape != (n, 4):
            raise ValueError("sensor_temperatures_C must have shape (n_times, 4)")
        if self.drift_nm.shape != (n, 3):
            raise ValueError("drift_nm must have shape (n_times, 3)")
        if self.sensor_uncertainty_C.shape != (n, 4):
            raise ValueError("sensor_uncertainty_C must have shape (n_times, 4)")
        if self.drift_uncertainty_nm.shape != (n, 3):
            raise ValueError("drift_uncertainty_nm must have shape (n_times, 3)")
        if self.frame_index is not None and np.asarray(self.frame_index).shape != (n,):
            raise ValueError("frame_index must have shape (n_times,)")
        for name in ("frame_start_time_s", "frame_end_time_s"):
            value = getattr(self, name)
            if value is not None and np.asarray(value).shape != (n,):
                raise ValueError(f"{name} must have shape (n_times,)")

    @property
    def sensor_available(self) -> tuple[bool, bool, bool, bool]:
        return tuple(bool(np.any(np.isfinite(self.sensor_temperatures_C[:, i]))) for i in range(4))

    @property
    def drift_available(self) -> tuple[bool, bool, bool]:
        return tuple(bool(np.any(np.isfinite(self.drift_nm[:, i]))) for i in range(3))

    @property
    def has_temperature(self) -> bool:
        return bool(np.any(np.isfinite(self.stage_temperature_C)) and any(self.sensor_available))

    @property
    def has_drift(self) -> bool:
        return any(self.drift_available)

    def with_drift_reference(
        self, reference_time_s: float, *, apply: bool = True
    ) -> "ExperimentalTrajectory":
        """Return a copy with an explicit reference subtraction.

        The raw input is never overwritten.  If ``apply`` is False the returned
        copy simply records the declared reference time without subtracting it.
        """
        if not self.has_drift:
            raise ValueError("No drift channel is available for reference alignment")
        if not np.isfinite(reference_time_s):
            raise ValueError("reference_time_s must be finite")
        if reference_time_s < self.time_s[0] or reference_time_s > self.time_s[-1]:
            raise ValueError("reference_time_s lies outside the trajectory")
        reference = np.empty(3, dtype=float)
        for axis in range(3):
            finite = np.isfinite(self.drift_nm[:, axis])
            if np.count_nonzero(finite) == 0:
                reference[axis] = np.nan
            elif np.count_nonzero(finite) == 1:
                reference[axis] = self.drift_nm[finite, axis][0]
            else:
                reference[axis] = PchipInterpolator(
                    self.time_s[finite], self.drift_nm[finite, axis]
                )(reference_time_s)
        drift = self.drift_nm - reference if apply else self.drift_nm.copy()
        return replace(
            self,
            drift_nm=drift,
            drift_reference_time_s=float(reference_time_s),
            reference_aligned=bool(apply or self.reference_aligned),
        )

    def cumulative_displacement_nm(
        self, reference_time_s: float | None = None
    ) -> np.ndarray:
        """Cumulative sampling-coordinate displacement.

        Without a reference time this returns the stored cumulative drift as
        supplied (after unit and sign conversion).  With a reference time it
        returns ``d(t) - d(t_ref)``.  No automatic detrending is performed.
        """
        if reference_time_s is None:
            return self.drift_nm.copy()
        return self.with_drift_reference(reference_time_s, apply=True).drift_nm

    def incremental_displacement_nm(self) -> dict[str, np.ndarray]:
        """Frame-to-frame (timestamp-to-timestamp) displacement increments."""
        finite = np.all(np.isfinite(self.drift_nm), axis=1)
        if np.count_nonzero(finite) < 2:
            return {
                "time_mid_s": np.array([], dtype=float),
                "duration_s": np.array([], dtype=float),
                "increment_nm": np.empty((0, 3), dtype=float),
            }
        times = self.time_s[finite]
        drift = self.drift_nm[finite]
        duration = np.diff(times)
        increments = np.diff(drift, axis=0)
        return {
            "time_mid_s": 0.5 * (times[:-1] + times[1:]),
            "duration_s": duration,
            "increment_nm": increments,
        }

    def drift_velocity_nm_s(self, times_s: Sequence[float] | None = None) -> dict[str, np.ndarray]:
        """Instantaneous drift velocity, calculated per axis by PCHIP derivative."""
        if times_s is None:
            times = self.time_s.copy()
        else:
            times = np.asarray(times_s, dtype=float)
        velocities = np.full((times.size, 3), np.nan, dtype=float)
        for axis in range(3):
            finite = np.isfinite(self.drift_nm[:, axis])
            if np.count_nonzero(finite) > 1:
                interpolator = PchipInterpolator(
                    self.time_s[finite], self.drift_nm[finite, axis]
                )
                inside = (times >= self.time_s[finite][0]) & (
                    times <= self.time_s[finite][-1]
                )
                velocities[inside, axis] = interpolator.derivative()(times[inside])
        return {"time_s": times, "velocity_nm_s": velocities}

    def apparent_image_displacement_nm(self) -> np.ndarray:
        """Convert physical sampling drift to apparent image-feature displacement."""
        # The stored drift is always in the physical sampling coordinate after
        # ingestion, independent of whether the original file was declared as
        # image-registration data.  The same sign vector is its own inverse.
        return self.drift_nm * np.asarray(
            self.config.sign_convention.sampling_to_registration_signs,
            dtype=float,
        )


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"CSV file contains no data rows: {path}")
    return frame


def _read_npz(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        data: dict[str, Any] = {}
        for key in archive.files:
            value = archive[key]
            if isinstance(value, np.ndarray) and value.ndim == 0:
                value = value.item()
            if isinstance(value, np.ndarray) and value.dtype.kind in {"U", "S"} and value.ndim == 0:
                value = str(value)
            data[key] = value
    metadata: dict[str, Any] = {}
    if "metadata_json" in data:
        import json

        raw = data.pop("metadata_json")
        meta = json.loads(str(raw))
        if isinstance(meta, Mapping):
            metadata = dict(meta)
    # 2D sensor and drift arrays are accepted as a convenience.
    if "sensor_temperatures_C" in data and all(f"sensor_{i}_C" not in data for i in range(1, 5)):
        sensors = np.asarray(data.pop("sensor_temperatures_C"), dtype=float)
        if sensors.ndim != 2 or sensors.shape[1] != 4:
            raise ValueError("sensor_temperatures_C NPZ array must have shape (n, 4)")
        for i in range(4):
            data[f"sensor_{i + 1}_C"] = sensors[:, i]
    if "drift_nm" in data and all(f"drift_{axis}_nm" not in data for axis in AXIS_NAMES):
        drift = np.asarray(data.pop("drift_nm"), dtype=float)
        if drift.ndim != 2 or drift.shape[1] != 3:
            raise ValueError("drift_nm NPZ array must have shape (n, 3)")
        for i, axis in enumerate(AXIS_NAMES):
            data[f"drift_{axis}_nm"] = drift[:, i]
    return pd.DataFrame(data), metadata


def _as_series(frame: pd.DataFrame, key: str, default: float = np.nan) -> np.ndarray:
    if key in frame.columns:
        return pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return np.full(len(frame), default, dtype=float)


def _optional_scalar(
    frame_or_meta: Mapping[str, Any] | pd.DataFrame, key: str
) -> Any:
    if isinstance(frame_or_meta, pd.DataFrame):
        if key not in frame_or_meta.columns:
            return None
        values = pd.to_numeric(frame_or_meta[key], errors="coerce").dropna()
        return float(values.iloc[0]) if len(values) else None
    value = frame_or_meta.get(key)
    return value


def _deduplicate(
    frame: pd.DataFrame, policy: DuplicateTimestampPolicy
) -> pd.DataFrame:
    if not frame["time_s"].duplicated().any():
        return frame
    if policy is DuplicateTimestampPolicy.ERROR:
        duplicated = frame.loc[frame["time_s"].duplicated(), "time_s"].unique()
        raise ValueError(
            "Duplicate timestamps detected (first few): "
            + ", ".join(f"{value:.12g}" for value in duplicated[:5])
        )
    if policy is DuplicateTimestampPolicy.KEEP_FIRST:
        return frame.drop_duplicates(subset="time_s", keep="first")
    if policy is DuplicateTimestampPolicy.KEEP_LAST:
        return frame.drop_duplicates(subset="time_s", keep="last")
    if policy is DuplicateTimestampPolicy.MEAN:
        numeric = frame.select_dtypes(include=[np.number]).columns
        other = [c for c in frame.columns if c not in numeric]
        grouped = frame.groupby("time_s", as_index=False)[list(numeric)].mean()
        if other:
            # Keep the last non-numeric metadata row for each timestamp.
            meta = frame.groupby("time_s", as_index=False)[other].last()
            grouped = grouped.merge(meta, on="time_s", how="left")
        return grouped
    raise ValueError(f"Unsupported duplicate policy: {policy}")


def load_experimental_trajectory(
    path: str | Path,
    *,
    config: ExperimentalDataConfig | None = None,
    metadata_path: str | Path | None = None,
) -> ExperimentalTrajectory:
    """Load a CSV or NPZ experimental trajectory.

    Missing sensor columns/values and missing drift axes are preserved as NaNs;
    no missing channel is imputed at load time.  The returned object can be
    explicitly aligned to a common grid with
    :func:`align_experimental_trajectory`.
    """
    path = Path(path)
    cfg = config or ExperimentalDataConfig()
    if path.suffix.lower() == ".csv":
        frame = _read_csv(path)
        metadata = _metadata_from_path(metadata_path)
    elif path.suffix.lower() == ".npz":
        frame, embedded_metadata = _read_npz(path)
        metadata = dict(embedded_metadata)
        if metadata_path is not None:
            metadata.update(_metadata_from_path(metadata_path))
    else:
        raise ValueError("Experimental trajectory must be a .csv or .npz file")
    if "time_s" not in frame.columns:
        raise ValueError("Required column 'time_s' is missing")
    if "stage_temperature_C" not in frame.columns:
        raise ValueError("Required column 'stage_temperature_C' is missing")
    frame = frame.copy()
    frame["time_s"] = _convert_time(
        pd.to_numeric(frame["time_s"], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
        cfg.time_unit,
    )
    if np.any(~np.isfinite(frame["time_s"].to_numpy(dtype=float))):
        raise ValueError("All timestamps must be finite")
    frame = _deduplicate(frame, cfg.duplicate_timestamp_policy)
    if cfg.sort_timestamps:
        frame = frame.sort_values("time_s", kind="stable").reset_index(drop=True)
    times = frame["time_s"].to_numpy(dtype=float)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Timestamps must be strictly increasing (or enable sort_timestamps)")
    if not cfg.sort_timestamps and np.any(np.diff(times) < 0.0):
        raise ValueError("Timestamps are not sorted; set sort_timestamps=True to sort")

    stage = _convert_temperature(
        _as_series(frame, "stage_temperature_C"), cfg.temperature_unit
    )
    sensors = np.column_stack(
        [
            _convert_temperature(_as_series(frame, f"sensor_{i}_C"), cfg.temperature_unit)
            for i in range(1, 5)
        ]
    )
    drift = np.column_stack(
        [
            _convert_displacement(_as_series(frame, f"drift_{axis}_nm"), cfg.displacement_unit)
            for axis in AXIS_NAMES
        ]
    )
    drift = cfg.sign_convention.to_sampling(drift)
    drift = apply_drift_transform(drift, cfg.coordinate_transform)

    # Uncertainties are converted with the same units; missing columns stay NaN.
    sensor_unc = np.column_stack(
        [
            _as_series(frame, "temperature_uncertainty_C")
            for _ in range(4)
        ]
    )
    drift_unc = np.column_stack(
        [
            _convert_displacement(
                _as_series(frame, f"drift_uncertainty_{axis}_nm"), cfg.displacement_unit
            )
            for axis in AXIS_NAMES
        ]
    )

    def optional_column(name: str) -> np.ndarray | None:
        if name not in frame.columns:
            return None
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    frame_index = optional_column("frame_index")
    if frame_index is not None and np.all(~np.isfinite(frame_index)):
        frame_index = None
    frame_start = optional_column("frame_start_time_s")
    frame_end = optional_column("frame_end_time_s")
    if frame_start is not None and metadata.get("time_unit", cfg.time_unit) == "ms":
        frame_start = frame_start / 1000.0
        frame_end = frame_end / 1000.0 if frame_end is not None else None
    ambient_meta = metadata.get("ambient_temperature_C")
    ambient = (
        float(ambient_meta) - (273.15 if cfg.temperature_unit == "K" else 0.0)
        if ambient_meta is not None
        else None
    )
    reference_meta = metadata.get("drift_reference_time_s", cfg.drift_reference_time_s)
    reference = float(reference_meta) if reference_meta is not None else None
    if reference is not None and metadata.get("time_unit", cfg.time_unit) == "ms":
        reference /= 1000.0

    experiment_id = str(metadata.get("experiment_id", frame["experiment_id"].iloc[0] if "experiment_id" in frame.columns else path.stem))
    if "experiment_id" in frame.columns:
        ids = frame["experiment_id"].dropna().astype(str).unique()
        if len(ids) > 1:
            raise ValueError(
                "One file contains multiple experiment_id values; split the file first"
            )
        if len(ids) == 1:
            experiment_id = ids[0]

    trajectory = ExperimentalTrajectory(
        experiment_id=experiment_id,
        time_s=times,
        stage_temperature_C=stage,
        sensor_temperatures_C=sensors,
        drift_nm=drift,
        sensor_uncertainty_C=sensor_unc,
        drift_uncertainty_nm=drift_unc,
        frame_index=frame_index,
        frame_start_time_s=frame_start,
        frame_end_time_s=frame_end,
        frame_rate_Hz=None
        if metadata.get("frame_rate_Hz") is None
        else float(metadata["frame_rate_Hz"]),
        pixel_size_nm=None
        if metadata.get("pixel_size_nm") is None
        else float(metadata["pixel_size_nm"]),
        scan_direction=None
        if metadata.get("scan_direction") is None
        else str(metadata["scan_direction"]),
        ambient_temperature_C=ambient,
        drift_reference_time_s=reference,
        reference_aligned=False,
        config=cfg,
        metadata=metadata,
    )
    if cfg.apply_reference_alignment and reference is not None and trajectory.has_drift:
        trajectory = trajectory.with_drift_reference(reference, apply=True)
    return trajectory


def _resample_channel(
    times: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    *,
    interpolation: str,
    max_gap_s: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    if np.count_nonzero(finite) == 0:
        return np.full(grid.size, np.nan), np.zeros(grid.size, dtype=bool)
    source_times = times[finite]
    source_values = values[finite]
    if source_times.size == 1:
        result = np.full(grid.size, np.nan)
        mask = np.isclose(grid, source_times[0], rtol=0.0, atol=1.0e-9)
        result[mask] = source_values[0]
        return result, mask
    if interpolation == "pchip":
        interpolator = PchipInterpolator(source_times, source_values, extrapolate=False)
    else:
        interpolator = lambda x: np.interp(x, source_times, source_values, left=np.nan, right=np.nan)
    result = interpolator(grid)
    inside = (grid >= source_times[0] - 1.0e-9) & (grid <= source_times[-1] + 1.0e-9)
    mask = inside & np.isfinite(result)
    if max_gap_s is not None:
        intervals = np.searchsorted(source_times, grid, side="right") - 1
        valid_interval = (intervals >= 0) & (intervals < source_times.size - 1)
        gaps = np.full(grid.size, np.inf)
        if np.any(valid_interval):
            left = source_times[intervals[valid_interval]]
            right = source_times[intervals[valid_interval] + 1]
            gaps[valid_interval] = right - left
        # Exact observed points remain valid even if the adjacent gap is large;
        # interpolated points are valid only inside a sufficiently short gap.
        exact = np.array(
            [
                bool(np.any(np.isclose(source_times, point, rtol=0.0, atol=1.0e-9)))
                for point in grid
            ],
            dtype=bool,
        )
        mask &= exact | (valid_interval & (gaps <= max_gap_s))
    return result, mask


@dataclass
class AlignedExperimentalData:
    """Channels resampled to a common grid with explicit validity masks."""

    time_s: np.ndarray
    stage_temperature_C: np.ndarray
    sensor_temperatures_C: np.ndarray
    drift_nm: np.ndarray
    sensor_mask: np.ndarray
    drift_mask: np.ndarray
    stage_mask: np.ndarray
    sensor_uncertainty_C: np.ndarray
    drift_uncertainty_nm: np.ndarray


def align_experimental_trajectory(
    trajectory: ExperimentalTrajectory,
    grid_times_s: Sequence[float],
    *,
    interpolation: str | None = None,
    max_gap_s: float | None = None,
) -> AlignedExperimentalData:
    """Resample channels onto a common time grid without inventing samples.

    Interpolation is used only inside the observed support.  Gaps longer than
    ``max_gap_s`` and extrapolated points are masked.  ``interpolation`` defaults
    to the trajectory configuration; supported values are PCHIP and linear.
    """
    grid = np.asarray(grid_times_s, dtype=float)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("grid_times_s must be a non-empty 1D array")
    if np.any(~np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
        raise ValueError("grid_times_s must be finite and strictly increasing")
    cfg = trajectory.config
    mode = interpolation or cfg.interpolation
    gap = cfg.max_gap_s if max_gap_s is None else max_gap_s
    stage, stage_mask = _resample_channel(
        trajectory.time_s, trajectory.stage_temperature_C, grid,
        interpolation=mode, max_gap_s=gap,
    )
    sensors = np.empty((grid.size, 4), dtype=float)
    sensor_mask = np.empty((grid.size, 4), dtype=bool)
    for i in range(4):
        sensors[:, i], sensor_mask[:, i] = _resample_channel(
            trajectory.time_s, trajectory.sensor_temperatures_C[:, i], grid,
            interpolation=mode, max_gap_s=gap,
        )
    drift = np.empty((grid.size, 3), dtype=float)
    drift_mask = np.empty((grid.size, 3), dtype=bool)
    for i in range(3):
        drift[:, i], drift_mask[:, i] = _resample_channel(
            trajectory.time_s, trajectory.drift_nm[:, i], grid,
            interpolation=mode, max_gap_s=gap,
        )
    sensor_unc = np.empty((grid.size, 4), dtype=float)
    drift_unc = np.empty((grid.size, 3), dtype=float)
    for i in range(4):
        source = np.isfinite(trajectory.sensor_uncertainty_C[:, i])
        if np.any(source):
            sensor_unc[:, i] = np.interp(
                grid,
                trajectory.time_s[source],
                trajectory.sensor_uncertainty_C[source, i],
                left=np.nan,
                right=np.nan,
            )
        else:
            sensor_unc[:, i] = np.nan
    for i in range(3):
        source = np.isfinite(trajectory.drift_uncertainty_nm[:, i])
        if np.any(source):
            drift_unc[:, i] = np.interp(
                grid,
                trajectory.time_s[source],
                trajectory.drift_uncertainty_nm[source, i],
                left=np.nan,
                right=np.nan,
            )
        else:
            drift_unc[:, i] = np.nan
    return AlignedExperimentalData(
        time_s=grid,
        stage_temperature_C=stage,
        sensor_temperatures_C=sensors,
        drift_nm=drift,
        sensor_mask=sensor_mask,
        drift_mask=drift_mask,
        stage_mask=stage_mask,
        sensor_uncertainty_C=sensor_unc,
        drift_uncertainty_nm=drift_unc,
    )


def as_observations(
    trajectory: ExperimentalTrajectory,
    *,
    aligned: AlignedExperimentalData | None = None,
    run_id: str | None = None,
) -> ObservationDataset:
    """Build the observation container used by the calibration modules.

    Either use the native timestamps or an explicitly aligned grid.  Drift is
    represented in the physical sampling coordinate; any image-registration
    sign conversion has already been applied at ingestion.  The declared
    reference time (if any) is passed through but is not silently subtracted.
    """
    if aligned is None:
        times = trajectory.time_s
        stage = trajectory.stage_temperature_C
        sensors = trajectory.sensor_temperatures_C
        drift = trajectory.drift_nm
        sensor_mask = np.isfinite(sensors)
        drift_mask = np.isfinite(drift)
        sensor_unc = trajectory.sensor_uncertainty_C
        drift_unc = trajectory.drift_uncertainty_nm
    else:
        times = aligned.time_s
        stage = aligned.stage_temperature_C
        sensors = aligned.sensor_temperatures_C
        drift = aligned.drift_nm
        sensor_mask = aligned.sensor_mask
        drift_mask = aligned.drift_mask
        sensor_unc = aligned.sensor_uncertainty_C
        drift_unc = aligned.drift_uncertainty_nm
    sensor_indices = tuple(i for i in range(4) if np.any(sensor_mask[:, i]))
    temp_observation = None
    if sensor_indices:
        temp_values = sensors[:, sensor_indices]
        temp_mask = sensor_mask[:, sensor_indices]
        sigma = sensor_unc[:, sensor_indices].copy()
        fallback = np.nanmedian(sigma)
        if not np.isfinite(fallback):
            fallback = 0.05
        sigma = np.where(np.isfinite(sigma), sigma, fallback)
        temp_observation = TemperatureObservation(
            time_s=times,
            sensor_indices=sensor_indices,
            values_C=temp_values,
            sigma_C=sigma,
            mask=temp_mask,
            bias_C=np.zeros(len(sensor_indices)),
        )
    available_axes = tuple(i for i in range(3) if np.any(drift_mask[:, i]))
    drift_observation = None
    if available_axes:
        axes = tuple(AXIS_NAMES[i] for i in available_axes)
        values = drift[:, available_axes]
        mask = drift_mask[:, available_axes]
        sigma = drift_unc[:, available_axes].copy()
        fallback = np.nanmedian(sigma)
        if not np.isfinite(fallback):
            fallback = 0.5
        sigma = np.where(np.isfinite(sigma), sigma, fallback)
        mode = trajectory.config.observation_mode
        drift_observation = DriftObservation(
            time_s=times,
            axes=axes,
            values_nm=values,
            sigma_nm=sigma,
            mask=mask,
            bias_nm=np.zeros(len(axes)),
            reference_time_s=trajectory.drift_reference_time_s,
            mode=mode,
            frame_start_time_s=trajectory.frame_start_time_s if mode == "frame_averaged" else None,
            frame_end_time_s=trajectory.frame_end_time_s if mode == "frame_averaged" else None,
            sign_convention=trajectory.config.sign_convention,
        )
    return ObservationDataset(
        run_id=run_id or trajectory.experiment_id,
        protocol_name=str(trajectory.metadata.get("protocol_name", "experimental")),
        temperature=temp_observation,
        drift=drift_observation,
        metadata={
            "data_availability_mode": (
                DataAvailabilityMode.EXPERIMENTAL_CALIBRATION.value
                if temp_observation is not None and drift_observation is not None
                else DataAvailabilityMode.DRIFT_ONLY.value
                if drift_observation is not None
                else "temperature_only"
            ),
            "ambient_temperature_C": trajectory.ambient_temperature_C,
        },
    )


# ---------------------------------------------------------------------------
# Drift-only (Mode C) descriptive analysis
# ---------------------------------------------------------------------------
def _autocorrelation_e_fold_time(values: np.ndarray, times_s: np.ndarray) -> float | None:
    finite = np.isfinite(values)
    times = times_s[finite]
    series = values[finite]
    if series.size < 4 or times.size < 4:
        return None
    centered = series - np.mean(series)
    variance = float(np.dot(centered, centered))
    if variance <= 1.0e-24:
        return None
    n = centered.size
    acf = np.correlate(centered, centered, mode="full")[n - 1 :] / variance
    if np.any(~np.isfinite(acf)):
        return None
    below = np.flatnonzero(acf <= np.exp(-1.0))
    if below.size == 0:
        return None
    lag = int(below[0])
    if lag == 0 or lag >= times.size:
        return None
    return float(times[lag] - times[0])


def _direction_change_count(times: np.ndarray, values: np.ndarray, min_speed: float = 1.0e-9) -> int:
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 4:
        return 0
    t = times[finite]
    v = values[finite]
    velocity = np.gradient(v, t)
    signs = np.sign(velocity[np.abs(velocity) > min_speed])
    if signs.size < 2:
        return 0
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def _tail_relaxation_time(times_s: np.ndarray, values: np.ndarray) -> float | None:
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 6:
        return None
    t = times_s[finite]
    v = values[finite]
    peak = int(np.argmax(np.abs(v)))
    if peak >= v.size - 4:
        return None
    x = t[peak:] - t[peak]
    y = v[peak:]

    def model(time: np.ndarray, asymptote: float, amplitude: float, tau: float) -> np.ndarray:
        return asymptote + amplitude * np.exp(-time / tau)

    try:
        params, _ = curve_fit(
            model,
            x,
            y,
            p0=(float(y[-1]), float(y[0] - y[-1]), max((x[-1] - x[0]) / 3.0, 1.0)),
            bounds=([-np.inf, -np.inf, 1.0e-6], [np.inf, np.inf, np.inf]),
            maxfev=5000,
        )
    except (RuntimeError, ValueError):
        return None
    tau = float(params[2])
    return tau if np.isfinite(tau) else None


def drift_only_statistics(trajectory: ExperimentalTrajectory) -> dict[str, Any]:
    """Descriptive drift-only statistics.  No thermal parameter is identified.

    Timescales are empirical correlation/relaxation descriptors, not calibrated
    thermal time constants.  Drift-only data cannot separate thermal time
    constants from coupling coefficients.
    """
    if not trajectory.has_drift:
        raise ValueError("Mode C analysis requires at least one drift channel")
    times = trajectory.time_s
    drift = trajectory.drift_nm
    lateral = np.hypot(drift[:, 0], drift[:, 1])
    velocity = trajectory.drift_velocity_nm_s()["velocity_nm_s"]
    speed = np.linalg.norm(velocity, axis=1)
    direction_angles = np.degrees(np.arctan2(drift[:, 1], drift[:, 0]))
    magnitude = np.linalg.norm(drift, axis=1)
    results: dict[str, Any] = {
        "mode": DataAvailabilityMode.DRIFT_ONLY.value,
        "identifiability_claim": "none; drift-only analysis cannot uniquely identify thermal parameters",
        "n_samples": int(times.size),
        "duration_s": float(times[-1] - times[0]),
        "sampling_interval_median_s": float(np.median(np.diff(times))) if times.size > 1 else None,
        "drift_available_axes": [
            AXIS_NAMES[i] for i, available in enumerate(trajectory.drift_available) if available
        ],
        "max_lateral_displacement_nm": float(np.nanmax(lateral)) if np.any(np.isfinite(lateral)) else None,
        "max_xyz_magnitude_nm": float(np.nanmax(magnitude)) if np.any(np.isfinite(magnitude)) else None,
        "max_speed_nm_s": float(np.nanmax(speed)) if np.any(np.isfinite(speed)) else None,
        "mean_speed_nm_s": float(np.nanmean(speed)) if np.any(np.isfinite(speed)) else None,
        "direction_change_count": {
            axis: _direction_change_count(times, drift[:, i])
            for i, axis in enumerate(AXIS_NAMES)
        },
        "autocorrelation_e_fold_time_s": {
            axis: _autocorrelation_e_fold_time(drift[:, i], times)
            for i, axis in enumerate(AXIS_NAMES)
        },
        "tail_relaxation_time_s": {
            axis: _tail_relaxation_time(times, drift[:, i])
            for i, axis in enumerate(AXIS_NAMES)
        },
        "mean_direction_deg": float(np.nanmedian(direction_angles)) if np.any(np.isfinite(direction_angles)) else None,
        "drift_x_range_nm": [float(np.nanmin(drift[:, 0])), float(np.nanmax(drift[:, 0]))]
        if np.any(np.isfinite(drift[:, 0]))
        else None,
        "drift_y_range_nm": [float(np.nanmin(drift[:, 1])), float(np.nanmax(drift[:, 1]))]
        if np.any(np.isfinite(drift[:, 1]))
        else None,
        "drift_z_range_nm": [float(np.nanmin(drift[:, 2])), float(np.nanmax(drift[:, 2]))]
        if np.any(np.isfinite(drift[:, 2]))
        else None,
    }
    return results


def compare_drift_only_to_simulation(
    experimental_statistics: Mapping[str, Any],
    simulated_statistics: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare descriptive drift statistics with a simulated trajectory.

    These comparisons are qualitative consistency checks only.  They do not
    calibrate parameters and must not be reported as validation of a unique
    thermal model.
    """
    scalar_keys = (
        "max_lateral_displacement_nm",
        "max_speed_nm_s",
        "mean_speed_nm_s",
    )
    ratios: dict[str, Any] = {}
    for key in scalar_keys:
        exp_value = experimental_statistics.get(key)
        sim_value = simulated_statistics.get(key)
        ratios[key] = {
            "experimental": exp_value,
            "simulated": sim_value,
            "ratio_experimental_over_simulated": (
                float(exp_value / sim_value)
                if exp_value not in (None, 0) and sim_value not in (None, 0)
                else None
            ),
        }
    return {
        "mode": DataAvailabilityMode.DRIFT_ONLY.value,
        "comparison_type": "descriptive, not parameter identification",
        "ratios": ratios,
        "experimental_autocorrelation_time_s": experimental_statistics.get(
            "autocorrelation_e_fold_time_s"
        ),
        "simulated_autocorrelation_time_s": simulated_statistics.get(
            "autocorrelation_e_fold_time_s"
        ),
    }


def simulated_statistics_from_arrays(
    times_s: np.ndarray, drift_nm: np.ndarray, *, sampling_interval_s: float | None = None
) -> dict[str, Any]:
    """Compute the same descriptive drift statistics for simulated arrays."""
    times = np.asarray(times_s, dtype=float)
    drift = np.asarray(drift_nm, dtype=float)
    if drift.shape != (times.size, 3):
        raise ValueError("drift_nm must have shape (n_times, 3)")
    # Use a lightweight synthetic trajectory object with no temperature data.
    dummy = ExperimentalTrajectory(
        experiment_id="simulation",
        time_s=times,
        stage_temperature_C=np.full(times.size, np.nan),
        sensor_temperatures_C=np.full((times.size, 4), np.nan),
        drift_nm=drift,
        sensor_uncertainty_C=np.full((times.size, 4), np.nan),
        drift_uncertainty_nm=np.full((times.size, 3), np.nan),
        frame_index=None,
        frame_start_time_s=None,
        frame_end_time_s=None,
        frame_rate_Hz=None,
        pixel_size_nm=None,
        scan_direction=None,
        ambient_temperature_C=None,
        drift_reference_time_s=None,
        reference_aligned=False,
        config=ExperimentalDataConfig(),
    )
    stats = drift_only_statistics(dummy)
    if sampling_interval_s is not None:
        stats["sampling_interval_median_s"] = float(sampling_interval_s)
    return stats


def data_mode_capabilities() -> dict[str, Any]:
    """Report which data-availability modes are implemented/populated."""
    return {
        "A_synthetic_calibration": {
            "implemented": True,
            "populated": True,
            "description": "Synthetic six-state model with known ground truth.",
        },
        "B_experimental_calibration": {
            "implemented": True,
            "populated": False,
            "description": (
                "CSV/NPZ interface, alignment, sign and unit handling, and observation "
                "operators are implemented. No real synchronized data file was supplied, "
                "so parameter calibration from real measurements remains pending."
            ),
        },
        "C_drift_only_experimental_analysis": {
            "implemented": True,
            "populated": False,
            "description": (
                "Descriptive trajectory statistics and simulated-consistency comparison "
                "are implemented. No real drift-only trajectory was supplied."
            ),
        },
    }


def write_trajectory_template(path: str | Path) -> None:
    """Write the recommended empty CSV header for real HS-AFM trajectories."""
    columns = [
        "experiment_id",
        "time_s",
        "stage_temperature_C",
        "sensor_1_C",
        "sensor_2_C",
        "sensor_3_C",
        "sensor_4_C",
        "drift_x_nm",
        "drift_y_nm",
        "drift_z_nm",
        "frame_index",
        "frame_start_time_s",
        "frame_end_time_s",
        "frame_rate_Hz",
        "pixel_size_nm",
        "scan_direction",
        "drift_uncertainty_x_nm",
        "drift_uncertainty_y_nm",
        "drift_uncertainty_z_nm",
        "temperature_uncertainty_C",
        "ambient_temperature_C",
        "drift_reference_time_s",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=columns).to_csv(path, index=False)
