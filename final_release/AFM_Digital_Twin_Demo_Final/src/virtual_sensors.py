"""Virtual temperature sensors at the four sample-holder corners.

Measurement model
-----------------
For sensor i = 1..4::

    y_i(t) = T_i(t) + b_i + epsilon_i(t)

where ``T_i(t)`` is the true local holder thermal state from the forward
thermal model, ``b_i`` a configurable bias, and ``epsilon_i(t)`` independent
Gaussian measurement noise with standard deviation ``noise_std_C``.

Crucially, the forward *physics* uses the true six thermal states.  The noisy
sensor readings are stored separately so that they can be used later for
inverse modelling and machine learning; they do not feed back into the
temperature, drift, or raster calculations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from .thermal_model import ThermalResult


SENSOR_NAMES: tuple[str, ...] = ("sensor_1", "sensor_2", "sensor_3", "sensor_4")
SENSOR_LABELS: tuple[str, ...] = (
    "Sensor 1 (NW)",
    "Sensor 2 (NE)",
    "Sensor 3 (SW)",
    "Sensor 4 (SE)",
)
THERMAL_STATE_LABELS: tuple[str, ...] = (
    "T1 NW holder",
    "T2 NE holder",
    "T3 SW holder",
    "T4 SE holder",
)
# Conceptual positions on the sample holder, in normalized holder coordinates.
# Origin is the south-west corner; x increases east and y increases north.
SENSOR_POSITIONS_NORMALIZED: dict[str, tuple[float, float]] = {
    "sensor_1": (0.0, 1.0),
    "sensor_2": (1.0, 1.0),
    "sensor_3": (0.0, 0.0),
    "sensor_4": (1.0, 0.0),
}


@dataclass(frozen=True)
class SensorConfig:
    """Configuration of the four virtual holder temperature sensors."""

    enabled: tuple[bool, bool, bool, bool] = (True, True, True, True)
    bias_C: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    noise_std_C: float = 0.035
    sampling_rate_hz: float = 1.0
    random_seed: int = 2025

    def __post_init__(self) -> None:
        enabled = tuple(bool(v) for v in self.enabled)
        bias = tuple(float(v) for v in self.bias_C)
        if len(enabled) != 4:
            raise ValueError("enabled must contain exactly four booleans")
        if len(bias) != 4:
            raise ValueError("bias_C must contain exactly four biases")
        if any(not np.isfinite(v) for v in bias):
            raise ValueError("bias_C must contain only finite values")
        if not np.isfinite(self.noise_std_C) or self.noise_std_C < 0.0:
            raise ValueError("noise_std_C must be finite and non-negative")
        if not np.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0.0:
            raise ValueError("sampling_rate_hz must be finite and strictly positive")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, (int, np.integer)):
            raise ValueError("random_seed must be an integer")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "bias_C", bias)
        object.__setattr__(self, "random_seed", int(self.random_seed))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["enabled"] = list(self.enabled)
        data["bias_C"] = list(self.bias_C)
        return data

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "SensorConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown sensor-config keys: {sorted(unknown)}")
        data = {key: values[key] for key in values if key in allowed}
        if "enabled" in data:
            data["enabled"] = tuple(bool(v) for v in data["enabled"])
        if "bias_C" in data:
            data["bias_C"] = tuple(float(v) for v in data["bias_C"])
        return cls(**data)

    @property
    def sample_interval_s(self) -> float:
        return 1.0 / self.sampling_rate_hz

    def sample_times(self, duration_s: float) -> np.ndarray:
        """Return sensor sampling times on ``[0, duration_s]``.

        The first sample is at t=0.  The final sample is included when it lies
        exactly on the sampling grid (within floating-point tolerance).
        """
        if not np.isfinite(duration_s) or duration_s < 0.0:
            raise ValueError("duration_s must be finite and non-negative")
        dt = self.sample_interval_s
        n = int(np.floor(duration_s / dt + 1.0e-12))
        times = np.arange(n + 1, dtype=float) * dt
        tolerance = 1.0e-9 * max(1.0, duration_s)
        times = times[times <= duration_s + tolerance]
        if times.size and abs(times[-1] - duration_s) <= tolerance:
            times[-1] = duration_s
        return times


@dataclass
class SensorResult:
    """Noisy sensor measurements and their true local holder temperatures."""

    times_s: np.ndarray
    true_temperatures_C: np.ndarray
    measurements_C: np.ndarray
    enabled: tuple[bool, bool, bool, bool]
    config: SensorConfig

    def __post_init__(self) -> None:
        self.times_s = np.asarray(self.times_s, dtype=float)
        self.true_temperatures_C = np.asarray(self.true_temperatures_C, dtype=float)
        self.measurements_C = np.asarray(self.measurements_C, dtype=float)
        if self.true_temperatures_C.shape != (self.times_s.size, 4):
            raise ValueError("true_temperatures_C must have shape (n_samples, 4)")
        if self.measurements_C.shape != self.true_temperatures_C.shape:
            raise ValueError("measurements_C must match the true-temperature shape")

    @property
    def residuals_C(self) -> np.ndarray:
        """Residual ``y - T``; NaN for disabled sensors."""
        return self.measurements_C - self.true_temperatures_C

    def as_dataframe(self):
        """Return a synchronized wide-format sensor table."""
        import pandas as pd

        data: dict[str, np.ndarray] = {"time_s": self.times_s}
        for idx, name in enumerate(SENSOR_NAMES):
            data[f"{name}_true_C"] = self.true_temperatures_C[:, idx]
        for idx, name in enumerate(SENSOR_NAMES):
            data[f"{name}_C"] = self.measurements_C[:, idx]
        frame = pd.DataFrame(data)
        frame.attrs["random_seed"] = self.config.random_seed
        frame.attrs["sampling_rate_hz"] = self.config.sampling_rate_hz
        frame.attrs["noise_std_C"] = self.config.noise_std_C
        return frame


def _states_at_times(thermal_result: ThermalResult, times_s: np.ndarray) -> np.ndarray:
    """True holder states at requested times.

    Exact trajectory samples are used when available (the standard pipeline
    includes sensor times in the solver output).  Otherwise the true,
    noise-free holder trajectories are interpolated with a shape-preserving
    cubic interpolant.
    """
    requested = np.asarray(times_s, dtype=float)
    if np.any(~np.isfinite(requested)):
        raise ValueError("Sensor times must be finite")
    tolerance = 1.0e-9 * max(1.0, float(thermal_result.time_s[-1]))
    if requested[0] < -tolerance or requested[-1] > thermal_result.time_s[-1] + tolerance:
        raise ValueError("Sensor times lie outside the thermal trajectory")
    requested = np.clip(requested, 0.0, thermal_result.time_s[-1])
    idx = np.searchsorted(thermal_result.time_s, requested)
    exact = (idx < thermal_result.time_s.size) & (
        np.abs(thermal_result.time_s[np.minimum(idx, thermal_result.time_s.size - 1)] - requested)
        <= tolerance
    )
    if np.all(exact):
        return thermal_result.temperatures_C[idx, :4].copy()
    states = np.empty((requested.size, 4), dtype=float)
    for axis in range(4):
        interpolator = PchipInterpolator(
            thermal_result.time_s, thermal_result.temperatures_C[:, axis]
        )
        states[:, axis] = interpolator(requested)
    return states


def _measurement_noise(config: SensorConfig, n_samples: int) -> np.ndarray:
    """Draw independent reproducible Gaussian noise for the four sensors.

    A separate child stream is derived for each sensor so that disabling one
    sensor or changing another sensor's settings does not shift the noise
    realization of the remaining sensors.
    """
    if config.noise_std_C == 0.0:
        return np.zeros((n_samples, 4), dtype=float)
    root = np.random.SeedSequence(config.random_seed)
    children = root.spawn(4)
    noise = np.empty((n_samples, 4), dtype=float)
    for idx, child in enumerate(children):
        rng = np.random.default_rng(child)
        noise[:, idx] = rng.normal(0.0, config.noise_std_C, size=n_samples)
    return noise


def measure_virtual_sensors(
    thermal_result: ThermalResult,
    config: SensorConfig,
    times_s: Sequence[float] | None = None,
) -> SensorResult:
    """Simulate four virtual temperature sensors.

    Parameters
    ----------
    thermal_result:
        True six-state thermal trajectory.  Only the four holder states are
        observed by the sensors; frame and scanner remain hidden.
    config:
        Sensor biases, noise, enabled flags, sampling rate, and random seed.
    times_s:
        Sensor sampling times.  Defaults to ``config.sample_times(...)``.
    """
    if times_s is None:
        sample_times = config.sample_times(float(thermal_result.time_s[-1]))
    else:
        sample_times = np.asarray(times_s, dtype=float)
        if sample_times.ndim != 1 or sample_times.size == 0:
            raise ValueError("times_s must be a non-empty one-dimensional array")
        if np.any(np.diff(sample_times) <= 0.0):
            raise ValueError("times_s must be strictly increasing")

    true_holder = _states_at_times(thermal_result, sample_times)
    noise = _measurement_noise(config, sample_times.size)
    measurements = np.empty_like(true_holder)
    enabled = tuple(bool(v) for v in config.enabled)
    for idx in range(4):
        if enabled[idx]:
            measurements[:, idx] = (
                true_holder[:, idx] + config.bias_C[idx] + noise[:, idx]
            )
        else:
            measurements[:, idx] = np.nan
    return SensorResult(
        times_s=sample_times,
        true_temperatures_C=true_holder,
        measurements_C=measurements,
        enabled=enabled,
        config=config,
    )


def sensor_values_on_grid(
    result: SensorResult, grid_times_s: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Align sensor measurements and true holder states to an export time grid.

    Reading values are returned only at times at which that sensor actually
    sampled; other entries are NaN.  This avoids interpolating noise or
    pretending that a low-rate sensor was sampled more often than configured.

    Returns
    -------
    measurements_C, true_temperatures_C
        Arrays of shape ``(n_grid, 4)``.
    """
    grid = np.asarray(grid_times_s, dtype=float)
    measurements = np.full((grid.size, 4), np.nan, dtype=float)
    true_values = np.full((grid.size, 4), np.nan, dtype=float)
    index = np.searchsorted(result.times_s, grid)
    tolerance = 1.0e-9 * max(1.0, float(result.times_s[-1]))
    valid = (index < result.times_s.size)
    valid_idx = np.flatnonzero(valid)
    for row in valid_idx:
        source = index[row]
        if abs(result.times_s[source] - grid[row]) <= tolerance:
            measurements[row] = result.measurements_C[source]
            true_values[row] = result.true_temperatures_C[source]
    return measurements, true_values
