"""Observation operators for temperature and displacement measurements.

The forward physical model produces thermal states and XYZ displacement.  A
measurement is not the state itself: it may be sampled at a different rate,
contain a bias and noise, observe only selected axes, be referenced to a
particular time, or be a frame-averaged image-registration estimate.  This
module makes those choices explicit and keeps them separate from the physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from .drift_model import DriftTrajectory, drift_at_times
from .state_space import (
    AXIS_NAMES,
    drift_observation_matrix,
    temperature_observation_matrix,
)
from .thermal_model import ThermalResult


# ---------------------------------------------------------------------------
# Sign and coordinate conventions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SignConvention:
    """Relation between a reported image-registration displacement and sampling drift.

    ``sampling_coordinate`` means the values already equal the physical
    sampling-coordinate displacement ``d = [dx, dy, dz]`` used by the forward
    model.  ``image_registration`` means the values are apparent feature
    displacements inferred from images.  A positive lateral feature shift is
    opposite to the sampling-coordinate shift, so ``sampling = sign * image``
    with default signs ``(-1, -1, +1)`` for (X, Y, Z).  The Z convention is the
    apparent-height channel used by the Phase 1 raster model.
    """

    source: str = "sampling_coordinate"
    registration_to_sampling_signs: tuple[float, float, float] = (-1.0, -1.0, 1.0)

    def __post_init__(self) -> None:
        if self.source not in {"sampling_coordinate", "image_registration"}:
            raise ValueError(
                "source must be 'sampling_coordinate' or 'image_registration'"
            )
        signs = tuple(float(s) for s in self.registration_to_sampling_signs)
        if len(signs) != 3 or any(s not in (-1.0, 1.0) for s in signs):
            raise ValueError("registration_to_sampling_signs must be three values in {-1, +1}")
        object.__setattr__(self, "registration_to_sampling_signs", signs)

    @property
    def sampling_to_registration_signs(self) -> tuple[float, float, float]:
        # The signs are their own inverses.
        return self.registration_to_sampling_signs

    def to_sampling(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.shape[-1] != 3:
            raise ValueError("Drift arrays must end with three XYZ components")
        if self.source == "sampling_coordinate":
            return array.copy()
        return array * np.asarray(self.registration_to_sampling_signs, dtype=float)

    def to_image_registration(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.shape[-1] != 3:
            raise ValueError("Drift arrays must end with three XYZ components")
        if self.source == "sampling_coordinate":
            return array * np.asarray(self.registration_to_sampling_signs, dtype=float)
        return array.copy()


# ---------------------------------------------------------------------------
# Observation data containers
# ---------------------------------------------------------------------------
@dataclass
class TemperatureObservation:
    """Temperature measurements on their own timestamps."""

    time_s: np.ndarray
    sensor_indices: tuple[int, ...]
    values_C: np.ndarray
    sigma_C: np.ndarray
    mask: np.ndarray
    bias_C: np.ndarray

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.values_C = np.asarray(self.values_C, dtype=float)
        self.sigma_C = np.asarray(self.sigma_C, dtype=float)
        self.mask = np.asarray(self.mask, dtype=bool)
        self.bias_C = np.asarray(self.bias_C, dtype=float)
        n, m = self.time_s.size, len(self.sensor_indices)
        if self.values_C.shape != (n, m) or self.sigma_C.shape != (n, m):
            raise ValueError("values_C and sigma_C must have shape (n_times, n_sensors)")
        if self.mask.shape != (n, m) or self.bias_C.shape != (m,):
            raise ValueError("mask and bias_C have inconsistent shapes")

    @property
    def valid(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass
class DriftObservation:
    """Displacement observations on their own timestamps."""

    time_s: np.ndarray
    axes: tuple[str, ...]
    values_nm: np.ndarray
    sigma_nm: np.ndarray
    mask: np.ndarray
    bias_nm: np.ndarray
    reference_time_s: float | None = None
    mode: str = "instantaneous"
    frame_start_time_s: np.ndarray | None = None
    frame_end_time_s: np.ndarray | None = None
    sign_convention: SignConvention = field(default_factory=SignConvention)

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.values_nm = np.asarray(self.values_nm, dtype=float)
        self.sigma_nm = np.asarray(self.sigma_nm, dtype=float)
        self.mask = np.asarray(self.mask, dtype=bool)
        self.bias_nm = np.asarray(self.bias_nm, dtype=float)
        n, m = self.time_s.size, len(self.axes)
        if self.values_nm.shape != (n, m) or self.sigma_nm.shape != (n, m):
            raise ValueError("values_nm and sigma_nm must have shape (n_times, n_axes)")
        if self.mask.shape != (n, m) or self.bias_nm.shape != (m,):
            raise ValueError("mask and bias_nm have inconsistent shapes")
        if self.mode not in {"instantaneous", "frame_averaged"}:
            raise ValueError("mode must be 'instantaneous' or 'frame_averaged'")
        if self.mode == "frame_averaged":
            if self.frame_start_time_s is None or self.frame_end_time_s is None:
                raise ValueError("frame-averaged observations require frame start/end times")
            self.frame_start_time_s = np.asarray(self.frame_start_time_s, dtype=float)
            self.frame_end_time_s = np.asarray(self.frame_end_time_s, dtype=float)
            if self.frame_start_time_s.shape != self.time_s.shape or self.frame_end_time_s.shape != self.time_s.shape:
                raise ValueError("frame start/end arrays must match observation times")
            if np.any(self.frame_end_time_s <= self.frame_start_time_s):
                raise ValueError("frame end times must be strictly greater than start times")
        else:
            self.frame_start_time_s = None
            self.frame_end_time_s = None

    @property
    def valid(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass
class ObservationDataset:
    """A paired set of temperature and/or drift observations for one run."""

    run_id: str
    protocol_name: str
    temperature: TemperatureObservation | None
    drift: DriftObservation | None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Model-to-observation operators
# ---------------------------------------------------------------------------
def temperature_prediction(
    thermal: ThermalResult,
    times_s: Sequence[float],
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    biases_C: Sequence[float] | None = None,
) -> np.ndarray:
    """Evaluate measured temperature predictions at requested times."""
    times = np.asarray(times_s, dtype=float)
    states = states_at_times(thermal, times)
    # The Phase 1 sensors measure absolute temperatures.  With the formal
    # state x = delta_T, the measurement model is
    # y_T = T_ambient + C_T x + b_T + eps_T.  The ambient offset is kept
    # explicit here rather than absorbed silently into the bias.
    prediction = states[:, list(sensor_indices)]
    if biases_C is not None:
        prediction = prediction + np.asarray(biases_C, dtype=float)
    return prediction


def drift_prediction(
    trajectory: DriftTrajectory,
    times_s: Sequence[float],
    axes: Sequence[str] = AXIS_NAMES,
    biases_nm: Sequence[float] | None = None,
    reference_time_s: float | None = None,
) -> np.ndarray:
    """Evaluate displacement predictions at requested times.

    If ``reference_time_s`` is supplied, the prediction is made relative to
    that time, matching a reference-aligned observation.  This subtraction is
    explicit and never silently applied by the fitter.
    """
    absolute = drift_at_times(trajectory, np.asarray(times_s, dtype=float))
    axis_indices = [AXIS_NAMES.index(a) for a in axes]
    result = absolute[:, axis_indices]
    if reference_time_s is not None:
        reference = drift_at_times(
            trajectory, np.asarray([float(reference_time_s)], dtype=float)
        )[0, axis_indices]
        result = result - reference
    if biases_nm is not None:
        result = result + np.asarray(biases_nm, dtype=float)
    return result


def states_at_times(thermal: ThermalResult, times_s: Sequence[float]) -> np.ndarray:
    """True six-state temperatures at requested times.

    Exact trajectory samples are used where available; otherwise the
    noise-free trajectory is interpolated with a shape-preserving cubic.  This
    function is only for generating or evaluating observations from a known
    model simulation.  It is not a state observer.
    """
    requested = np.asarray(times_s, dtype=float)
    if requested.ndim != 1 or requested.size == 0:
        raise ValueError("times_s must be a non-empty 1D array")
    if np.any(~np.isfinite(requested)):
        raise ValueError("times_s must be finite")
    tolerance = 1.0e-9 * max(1.0, float(thermal.time_s[-1]))
    if requested[0] < -tolerance or requested[-1] > thermal.time_s[-1] + tolerance:
        raise ValueError("times_s lies outside the thermal trajectory")
    requested = np.clip(requested, 0.0, thermal.time_s[-1])
    out = np.empty((requested.size, 6), dtype=float)
    for axis in range(6):
        out[:, axis] = PchipInterpolator(
            thermal.time_s, thermal.temperatures_C[:, axis]
        )(requested)
    return out


def frame_average_timeseries(
    time_s: Sequence[float],
    values: np.ndarray,
    frame_start_time_s: Sequence[float],
    frame_end_time_s: Sequence[float],
) -> np.ndarray:
    """Average a time series over each frame interval.

    Trapezoidal integration is used on the union of the original samples and
    each frame's endpoints.  This represents a frame-level, time-averaged
    observation rather than an instantaneous displacement.  It does not detrend
    or smooth across frames.
    """
    times = np.asarray(time_s, dtype=float)
    data = np.asarray(values, dtype=float)
    if data.shape[0] != times.size:
        raise ValueError("values must have one row per time sample")
    starts = np.asarray(frame_start_time_s, dtype=float)
    ends = np.asarray(frame_end_time_s, dtype=float)
    if starts.shape != ends.shape or starts.ndim != 1:
        raise ValueError("frame start/end arrays must have matching 1D shapes")
    if np.any(ends <= starts):
        raise ValueError("frame end times must be greater than start times")
    if starts[0] < times[0] - 1.0e-9 or ends[-1] > times[-1] + 1.0e-9:
        raise ValueError("frame intervals must lie inside the time series")
    result = np.empty((starts.size, data.shape[1]), dtype=float)
    for idx, (start, end) in enumerate(zip(starts, ends)):
        inside = times[(times >= start) & (times <= end)]
        window = np.unique(np.concatenate([[start, end], inside]))
        for column in range(data.shape[1]):
            interpolator = PchipInterpolator(times, data[:, column])
            samples = interpolator(window)
            result[idx, column] = np.trapezoid(samples, window) / (end - start)
    return result


def frame_averaged_operator(
    times_s: Sequence[float],
    frame_start_time_s: Sequence[float],
    frame_end_time_s: Sequence[float],
) -> np.ndarray:
    """Return the linear matrix mapping samples to frame averages.

    The returned matrix ``F`` has shape ``(n_frames, n_samples)`` and satisfies
    ``F @ values = frame_average_timeseries(...)``.  Having it explicit is
    useful for uncertainty propagation and for checking that a frame-averaged
    observation is a linear operator, not an instantaneous sample.
    """
    times = np.asarray(times_s, dtype=float)
    starts = np.asarray(frame_start_time_s, dtype=float)
    ends = np.asarray(frame_end_time_s, dtype=float)
    if starts.shape != ends.shape or starts.ndim != 1:
        raise ValueError("frame start/end arrays must have matching 1D shapes")
    operator = np.zeros((starts.size, times.size), dtype=float)
    for row, (start, end) in enumerate(zip(starts, ends)):
        inside = times[(times >= start) & (times <= end)]
        window = np.unique(np.concatenate([[start, end], inside]))
        for left, right in zip(window[:-1], window[1:]):
            if right <= left:
                continue
            # Exact linear interpolation weights at the two interval ends.
            for point in (left, right):
                position = np.searchsorted(times, point)
                if position < times.size and abs(times[position] - point) <= 1.0e-9:
                    weight = 0.5 * (right - left)
                    operator[row, position] += weight
                else:
                    left_idx = max(0, position - 1)
                    right_idx = min(times.size - 1, position)
                    if left_idx == right_idx:
                        operator[row, left_idx] += right - left
                    else:
                        fraction = (point - times[left_idx]) / (
                            times[right_idx] - times[left_idx]
                        )
                        operator[row, left_idx] += (right - left) * (1.0 - fraction)
                        operator[row, right_idx] += (right - left) * fraction
        operator[row] /= end - start
    return operator


# ---------------------------------------------------------------------------
# Synthetic observation generation
# ---------------------------------------------------------------------------
def generate_temperature_observation(
    thermal: ThermalResult,
    *,
    times_s: Sequence[float],
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    noise_std_C: float = 0.035,
    biases_C: Sequence[float] | None = None,
    random_seed: int = 0,
    missing_rate: float = 0.0,
) -> TemperatureObservation:
    """Generate reproducible noisy temperature observations."""
    times = np.asarray(times_s, dtype=float)
    indices = tuple(int(i) for i in sensor_indices)
    biases = np.zeros(len(indices)) if biases_C is None else np.asarray(biases_C, dtype=float)
    if biases.shape != (len(indices),):
        raise ValueError("biases_C must have one entry per selected sensor")
    true = temperature_prediction(thermal, times, indices, biases)
    if noise_std_C < 0.0:
        raise ValueError("noise_std_C must be non-negative")
    rng = np.random.default_rng(np.random.SeedSequence(random_seed))
    values = true + rng.normal(0.0, noise_std_C, size=true.shape)
    mask = np.ones_like(values, dtype=bool)
    if missing_rate > 0.0:
        if missing_rate >= 1.0:
            raise ValueError("missing_rate must lie in [0, 1)")
        mask = rng.random(values.shape) >= missing_rate
    values = np.where(mask, values, np.nan)
    return TemperatureObservation(
        time_s=times,
        sensor_indices=indices,
        values_C=values,
        sigma_C=np.full_like(values, noise_std_C),
        mask=mask,
        bias_C=biases,
    )


def generate_drift_observation(
    trajectory: DriftTrajectory,
    *,
    times_s: Sequence[float],
    axes: Sequence[str] = AXIS_NAMES,
    noise_std_nm: Sequence[float] = (0.75, 0.75, 0.20),
    biases_nm: Sequence[float] | None = None,
    random_seed: int = 0,
    reference_time_s: float | None = None,
    mode: str = "instantaneous",
    frame_start_time_s: Sequence[float] | None = None,
    frame_end_time_s: Sequence[float] | None = None,
    sign_convention: SignConvention | None = None,
    missing_rate: float = 0.0,
) -> DriftObservation:
    """Generate reproducible noisy displacement observations.

    The generated values are in the forward sampling-coordinate convention.
    Use :class:`SignConvention` only at the interface to experimental image
    registration; this generator keeps the physical sign explicit.
    """
    times = np.asarray(times_s, dtype=float)
    axis_tuple = tuple(str(a).lower() for a in axes)
    axis_indices = [AXIS_NAMES.index(a) for a in axis_tuple]
    if mode == "frame_averaged":
        if frame_start_time_s is None or frame_end_time_s is None:
            raise ValueError("frame-averaged observations require frame interval metadata")
        starts = np.asarray(frame_start_time_s, dtype=float)
        ends = np.asarray(frame_end_time_s, dtype=float)
        # Frame-average the continuous trajectory stencil including endpoints.
        dense = np.unique(
            np.concatenate(
                [
                    trajectory.time_s,
                    starts,
                    ends,
                    (starts + ends) / 2.0,
                ]
            )
        )
        dense = dense[(dense >= starts[0]) & (dense <= ends[-1])]
        dense_values = drift_at_times(trajectory, dense)
        true = frame_average_timeseries(dense, dense_values, starts, ends)[:, axis_indices]
        observation_times = 0.5 * (starts + ends)
    elif mode == "instantaneous":
        true = drift_at_times(trajectory, times)[:, axis_indices]
        observation_times = times
    else:
        raise ValueError("mode must be 'instantaneous' or 'frame_averaged'")
    if reference_time_s is not None:
        reference = drift_at_times(
            trajectory, np.asarray([float(reference_time_s)], dtype=float)
        )[0, axis_indices]
        true = true - reference
    if biases_nm is not None:
        true = true + np.asarray(biases_nm, dtype=float)

    sigma = np.asarray(noise_std_nm, dtype=float)
    if sigma.ndim == 0:
        sigma_all = np.full(3, float(sigma))
        sigma_matrix = np.tile(sigma_all[axis_indices], (true.shape[0], 1))
    elif sigma.ndim == 1:
        if sigma.size == 3:
            sigma_all = sigma
        elif sigma.size == len(axis_tuple):
            sigma_all = np.empty(3, dtype=float)
            for value, axis in zip(sigma, axis_tuple):
                sigma_all[AXIS_NAMES.index(axis)] = value
        else:
            raise ValueError(
                "1D noise_std_nm must contain either three XYZ values or one value per selected axis"
            )
        sigma_matrix = np.tile(sigma_all[axis_indices], (true.shape[0], 1))
    else:
        sigma_matrix = sigma
        if sigma_matrix.shape not in {
            (true.shape[0], len(axis_tuple)),
            (true.shape[0], 3),
        }:
            raise ValueError(
                "2D noise_std_nm must have shape (n_observations, n_selected_axes) "
                "or (n_observations, 3)"
            )
        if sigma_matrix.shape[1] == 3:
            sigma_matrix = sigma_matrix[:, axis_indices]
    rng = np.random.default_rng(np.random.SeedSequence(random_seed))
    values = true + rng.standard_normal(true.shape) * sigma_matrix
    mask = np.ones_like(values, dtype=bool)
    if missing_rate > 0.0:
        if missing_rate >= 1.0:
            raise ValueError("missing_rate must lie in [0, 1)")
        mask = rng.random(values.shape) >= missing_rate
    values = np.where(mask, values, np.nan)
    return DriftObservation(
        time_s=observation_times,
        axes=axis_tuple,
        values_nm=values,
        sigma_nm=sigma_matrix,
        mask=mask,
        bias_nm=np.zeros(len(axis_tuple))
        if biases_nm is None
        else np.asarray(biases_nm, dtype=float),
        reference_time_s=reference_time_s,
        mode=mode,
        frame_start_time_s=frame_start_time_s,
        frame_end_time_s=frame_end_time_s,
        sign_convention=sign_convention or SignConvention(),
    )


__all__ = [
    "SignConvention",
    "TemperatureObservation",
    "DriftObservation",
    "ObservationDataset",
    "temperature_prediction",
    "drift_prediction",
    "states_at_times",
    "frame_average_timeseries",
    "frame_averaged_operator",
    "generate_temperature_observation",
    "generate_drift_observation",
]
