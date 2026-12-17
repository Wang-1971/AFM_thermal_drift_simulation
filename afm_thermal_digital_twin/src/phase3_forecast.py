"""Causal physical, state-estimation, and baseline forecasts for Phase 3A.

The forecast target is the within-scan increment

    target(s) = d_true(t0 + s) - d_true(t0),   0 <= s <= 240 s.

Only data released by ``t0`` and the declared setpoint schedule are used.
Hidden ground truth is accepted nowhere in this module.  The only information
about the instrument is the declared offline calibration artifact (frozen
Phase 2 parameters or Phase 3 calibration observations).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from .observation_model import frame_average_timeseries
from .state_space import (
    simulate_thermal_state_space,
    thermal_features_from_states,
)
from .temperature_program import TemperatureProgramConfig
from .thermal_model import ThermalConfig, ThermalResult
from .phase3_simulation import (
    AXIS_XY,
    TemperatureHistory,
    XYHistory,
    filter_temperature_history,
)


@dataclass(frozen=True)
class PhysicalModel:
    """A physical drift model and its observable output axes."""

    name: str
    thermal_config: ThermalConfig
    base_coupling: np.ndarray
    interaction_coupling: np.ndarray | None = None
    axes: tuple[str, ...] = ("x", "y", "z")
    z_defined: bool = True
    source: str = ""
    fit_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_coupling", np.asarray(self.base_coupling, dtype=float))
        if self.interaction_coupling is not None:
            object.__setattr__(
                self, "interaction_coupling", np.asarray(self.interaction_coupling, dtype=float)
            )
        n_axes = len(self.axes)
        if self.base_coupling.shape != (n_axes, 5):
            raise ValueError("base_coupling must have shape (n_axes, 5)")
        if self.interaction_coupling is not None and self.interaction_coupling.shape != (
            n_axes,
            5,
        ):
            raise ValueError("interaction_coupling must have shape (n_axes, 5)")
        if self.axes[:2] != ("x", "y"):
            raise ValueError("Phase 3 physical models must order X and Y first")
        if self.axes not in (("x", "y"), ("x", "y", "z")):
            raise ValueError("Unsupported Phase 3 output axes")

    @property
    def uses_interaction(self) -> bool:
        return self.interaction_coupling is not None

    def full_coupling(self) -> np.ndarray:
        if self.interaction_coupling is None:
            return self.base_coupling
        return np.concatenate([self.base_coupling, self.interaction_coupling], axis=1)


# ---------------------------------------------------------------------------
# Frozen and analytical models
# ---------------------------------------------------------------------------
def load_phase2_frozen_models(project_root: str | Path) -> dict[str, PhysicalModel]:
    """Load the frozen Phase 2 M2 and M3 fits without refitting them."""

    root = Path(project_root).resolve()
    from .configuration import load_instrument_configs

    nominal = load_instrument_configs(root / "configs" / "instrument.yaml")
    cal = root / "results" / "phase2" / "calibration"
    with (cal / "thermal_identification.json").open("r", encoding="utf-8") as handle:
        thermal_fit = json.load(handle)
    with (cal / "coupling_identification.json").open("r", encoding="utf-8") as handle:
        coupling_fit = json.load(handle)
    with (cal / "joint_varpro.json").open("r", encoding="utf-8") as handle:
        joint = json.load(handle)

    thermal_m2 = replace(
        nominal.thermal,
        tau_holder_s=tuple(float(v) for v in thermal_fit["tau_hat_s"]),
    )
    thermal_m3 = replace(
        nominal.thermal,
        tau_holder_s=tuple(float(v) for v in joint["tau_hat_s"]),
        tau_frame_s=float(joint["tau_frame_hat_s"]),
        tau_scanner_s=float(joint["tau_scanner_hat_s"]),
    )
    m2 = PhysicalModel(
        name="M2",
        thermal_config=thermal_m2,
        base_coupling=np.asarray(coupling_fit["coupling_nm_per_K"], dtype=float),
        axes=("x", "y", "z"),
        z_defined=True,
        source="frozen Phase 2 M2 (thermal + coupling fits)",
        fit_metadata={
            "thermal_identification": "results/phase2/calibration/thermal_identification.json",
            "coupling_identification": "results/phase2/calibration/coupling_identification.json",
        },
    )
    m3 = PhysicalModel(
        name="M3",
        thermal_config=thermal_m3,
        base_coupling=np.asarray(joint["coupling_nm_per_K"], dtype=float),
        axes=("x", "y", "z"),
        z_defined=True,
        source="frozen Phase 2 M3 (joint variable-projection fit)",
        fit_metadata={
            "joint_varpro": "results/phase2/calibration/joint_varpro.json",
        },
    )
    return {"M2": m2, "M3": m3}


def nominal_physical_model(nominal: Any) -> PhysicalModel:
    """Explicit analytical control using nominal Phase 1 parameters."""

    return PhysicalModel(
        name="nominal_control",
        thermal_config=nominal.thermal,
        base_coupling=np.asarray(nominal.thermo_mechanical.matrix, dtype=float),
        axes=("x", "y", "z"),
        z_defined=True,
        source="nominal Phase 1 analytical control (explicitly declared)",
    )


def model_for_i0(
    phase2_primary: Any,
    *,
    name: str = "I0_truth_control",
) -> PhysicalModel:
    """Explicit analytical control for the Phase 2 primary synthetic instrument."""

    return PhysicalModel(
        name=name,
        thermal_config=phase2_primary.thermal,
        base_coupling=np.asarray(phase2_primary.coupling_matrix_nm_per_K, dtype=float),
        axes=("x", "y", "z"),
        z_defined=True,
        source="Phase 2 primary-instrument analytical control",
    )


# ---------------------------------------------------------------------------
# Thermal feature helpers
# ---------------------------------------------------------------------------
def theta_from_holder_hidden(
    holder_excursion_C: np.ndarray,
    hidden_excursion_C: np.ndarray,
) -> np.ndarray:
    """Map four holder and two hidden excursions to the five thermal features."""

    holder = np.asarray(holder_excursion_C, dtype=float)
    hidden = np.asarray(hidden_excursion_C, dtype=float)
    if holder.shape[-1] != 4 or hidden.shape[-1] != 2:
        raise ValueError("holder must end in 4 and hidden in 2")
    mean = holder[..., :4].mean(axis=-1)
    ew = (holder[..., 1] + holder[..., 3] - holder[..., 0] - holder[..., 2]) / 2.0
    ns = (holder[..., 0] + holder[..., 1] - holder[..., 2] - holder[..., 3]) / 2.0
    return np.stack([mean, ew, ns, hidden[..., 0], hidden[..., 1]], axis=-1)


def simulate_thermal_grid(
    program: Any,
    thermal_config: ThermalConfig,
    *,
    end_time_s: float | None = None,
) -> ThermalResult:
    """Exact six-state thermal trajectory on the program's 1 s grid."""

    times = np.asarray(program.time_grid(), dtype=float)
    if end_time_s is not None:
        times = times[times <= float(end_time_s) + 1.0e-9]
        if times.size == 0 or times[-1] < float(end_time_s) - 1.0e-9:
            times = np.append(times, float(end_time_s))
    return simulate_thermal_state_space(program, thermal_config, output_times_s=times)


def theta_base(result: ThermalResult) -> np.ndarray:
    """Five thermal features on the result grid (uses the preserved helper)."""

    ambient = result.config.ambient_temperature_C
    return thermal_features_from_states(result.temperatures_C - ambient)


@dataclass
class HolderFilterResult:
    """Causal holder-temperature state estimate from a scalar Kalman filter."""

    time_s: np.ndarray
    holder_excursion_C: np.ndarray
    n_observations_used: int
    n_observation_rows: int
    fallback: bool
    fallback_reason: str
    prior_std_C: float
    process_noise_std_C: float
    sensor_indices: tuple[int, ...]
    final_variance_C2: np.ndarray
    bias_C: tuple[float, ...]


def _observation_lookup(
    observation: Any,
    base_times: np.ndarray,
) -> tuple[dict[int, dict[int, tuple[float, float]]], int]:
    """Map released observations onto the base-grid indices.

    Returns a nested mapping ``(grid_index -> {sensor_index: (value, sigma)})``.
    Multiple observations at the same sensor/time are combined by inverse
    variance.  This is a measurement-combination step, not a smoothing or
    forward-looking interpolation.
    """

    lookup: dict[int, dict[int, list[tuple[float, float]]]] = {}
    n_rows = 0
    sensor_indices = [int(v) for v in observation.sensor_indices]
    bias = np.asarray(observation.bias_C, dtype=float)
    for row, t in enumerate(np.asarray(observation.time_s, dtype=float)):
        idx = int(np.searchsorted(base_times, t))
        if idx >= base_times.size or abs(base_times[idx] - t) > 1.0e-8:
            idx = int(np.argmin(np.abs(base_times - t)))
            if abs(base_times[idx] - t) > 1.0e-8:
                raise ValueError("Temperature observations must lie on the thermal grid")
        for col, sensor in enumerate(sensor_indices):
            if not bool(observation.mask[row, col]):
                continue
            sigma = float(observation.sigma_C[row, col])
            if not np.isfinite(sigma) or sigma <= 0.0:
                continue
            # The KF works with excursions above ambient; the declared sensor
            # bias is subtracted because it is known offline.
            y = float(observation.values_C[row, col] - bias[col])
            lookup.setdefault(idx, {}).setdefault(sensor, []).append((y, sigma))
            n_rows += 1
    combined: dict[int, dict[int, tuple[float, float]]] = {}
    for idx, sensors in lookup.items():
        combined[idx] = {}
        for sensor, pairs in sensors.items():
            weights = np.asarray([1.0 / (s * s) for _, s in pairs], dtype=float)
            values = np.asarray([v for v, _ in pairs], dtype=float)
            mean = float(np.sum(weights * values) / np.sum(weights))
            sigma = float(1.0 / np.sqrt(np.sum(weights)))
            combined[idx][sensor] = (mean, sigma)
    return combined, n_rows


def condition_holders_with_kalman_filter(
    base_result: ThermalResult,
    *,
    temperature_history: TemperatureHistory | None,
    decision_time_s: float,
    prior_std_C: float,
    process_noise_std_C: float,
    temperature_latency_s: float = 0.0,
    ambient_temperature_C: float | None = None,
) -> HolderFilterResult:
    """Condition the four holder states on past holder temperatures.

    The holder dynamics are independent first-order states.  The filter is a
    causal scalar Kalman filter (recursive weighted least squares) with a
    declared initial-state prior.  Frame and scanner states are not updated,
    because holder sensors are structurally blind to them in the preserved
    one-way topology.
    """

    times = np.asarray(base_result.time_s, dtype=float)
    upto = times <= float(decision_time_s) + 1.0e-9
    grid = times[upto]
    n_grid = grid.size
    if n_grid == 0 or abs(grid[-1] - float(decision_time_s)) > 1.0e-8:
        raise ValueError("base_result must contain the decision time")
    ambient = (
        float(base_result.config.ambient_temperature_C)
        if ambient_temperature_C is None
        else float(ambient_temperature_C)
    )
    base_holder = np.asarray(base_result.temperatures_C[:n_grid, :4] - ambient, dtype=float)
    holder_hat = base_holder.copy()
    final_var = np.full(4, float(prior_std_C) ** 2, dtype=float)
    if temperature_history is None:
        return HolderFilterResult(
            time_s=grid.copy(),
            holder_excursion_C=holder_hat,
            n_observations_used=0,
            n_observation_rows=0,
            fallback=True,
            fallback_reason="no holder temperature history",
            prior_std_C=float(prior_std_C),
            process_noise_std_C=float(process_noise_std_C),
            sensor_indices=(0, 1, 2, 3),
            final_variance_C2=final_var,
            bias_C=(0.0, 0.0, 0.0, 0.0),
        )
    observation = filter_temperature_history(
        temperature_history.observation,
        decision_time_s=decision_time_s,
        latency_s=temperature_latency_s,
    )
    if observation.values_C.size == 0:
        return HolderFilterResult(
            time_s=grid.copy(),
            holder_excursion_C=holder_hat,
            n_observations_used=0,
            n_observation_rows=0,
            fallback=True,
            fallback_reason="temperature history is empty after release filtering",
            prior_std_C=float(prior_std_C),
            process_noise_std_C=float(process_noise_std_C),
            sensor_indices=(0, 1, 2, 3),
            final_variance_C2=final_var,
            bias_C=tuple(float(v) for v in observation.bias_C),
        )
    lookup, n_rows = _observation_lookup(observation, grid)
    if n_rows == 0:
        return HolderFilterResult(
            time_s=grid.copy(),
            holder_excursion_C=holder_hat,
            n_observations_used=0,
            n_observation_rows=0,
            fallback=True,
            fallback_reason="no valid holder-temperature observations",
            prior_std_C=float(prior_std_C),
            process_noise_std_C=float(process_noise_std_C),
            sensor_indices=tuple(int(v) for v in observation.sensor_indices),
            final_variance_C2=final_var,
            bias_C=tuple(float(v) for v in observation.bias_C),
        )

    taus = np.asarray(base_result.config.tau_holder_s, dtype=float)
    sensor_to_column = {
        int(sensor): col for col, sensor in enumerate(observation.sensor_indices)
    }
    n_used = 0
    for sensor in range(4):
        col = sensor_to_column.get(sensor)
        mu = 0.0
        variance = float(prior_std_C) ** 2
        if col is None:
            # Unobserved holder: use the declared prior and schedule-driven
            # state.  With no observations this reduces exactly to base_holder.
            holder_hat[:, sensor] = base_holder[:, sensor]
            final_var[sensor] = variance
            continue
        for idx in range(n_grid):
            if idx > 0:
                dt = float(grid[idx] - grid[idx - 1])
                phi = float(np.exp(-dt / taus[sensor]))
                mu_pred = phi * mu + (
                    base_holder[idx, sensor] - phi * base_holder[idx - 1, sensor]
                )
                variance = phi * phi * variance + (float(process_noise_std_C) ** 2) * dt
                mu = mu_pred
            if idx in lookup and sensor in lookup[idx]:
                y_abs, sigma = lookup[idx][sensor]
                y_excursion = y_abs - ambient
                R = float(sigma) ** 2
                gain = variance / (variance + R)
                mu = mu + gain * (y_excursion - mu)
                variance = (1.0 - gain) * variance
                n_used += 1
            holder_hat[idx, sensor] = mu
        final_var[sensor] = variance
    return HolderFilterResult(
        time_s=grid.copy(),
        holder_excursion_C=holder_hat,
        n_observations_used=n_used,
        n_observation_rows=n_rows,
        fallback=bool(n_used == 0),
        fallback_reason="" if n_used else "no holder-temperature observations used",
        prior_std_C=float(prior_std_C),
        process_noise_std_C=float(process_noise_std_C),
        sensor_indices=tuple(int(v) for v in observation.sensor_indices),
        final_variance_C2=final_var,
        bias_C=tuple(float(v) for v in observation.bias_C),
    )


def theta_with_conditioned_holders(
    base_result: ThermalResult,
    filter_result: HolderFilterResult,
    *,
    decision_time_s: float,
) -> np.ndarray:
    """Thermal features with causal holder conditioning and future propagation."""

    times = np.asarray(base_result.time_s, dtype=float)
    ambient = float(base_result.config.ambient_temperature_C)
    base_holder = np.asarray(base_result.temperatures_C[:, :4] - ambient, dtype=float)
    hidden = np.asarray(base_result.temperatures_C[:, 4:] - ambient, dtype=float)
    holder = base_holder.copy()
    if not filter_result.fallback:
        base_grid = np.asarray(filter_result.time_s, dtype=float)
        n0 = base_grid.size
        if times.size < n0:
            raise ValueError("Base thermal grid is shorter than the filter grid")
        holder[:n0] = filter_result.holder_excursion_C
        delta0 = filter_result.holder_excursion_C[-1] - base_holder[n0 - 1]
        future_mask = times > float(decision_time_s) + 1.0e-9
        if np.any(future_mask):
            taus = np.asarray(base_result.config.tau_holder_s, dtype=float)
            decay = np.exp(-(times[future_mask] - float(decision_time_s))[:, None] / taus[None, :])
            holder[future_mask] = base_holder[future_mask] + decay * delta0[None, :]
    return theta_from_holder_hidden(holder, hidden)


# ---------------------------------------------------------------------------
# Physical displacement and observer operators
# ---------------------------------------------------------------------------
def _extended_features(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    if theta.shape[-1] != 5:
        raise ValueError("theta must end in five features")
    mean = theta[..., 0:1]
    return np.concatenate([theta, mean * theta], axis=-1)


def physical_absolute(model: PhysicalModel, theta: np.ndarray) -> np.ndarray:
    """Absolute model displacement (nm) for a thermal-feature trajectory."""

    theta = np.asarray(theta, dtype=float)
    features = _extended_features(theta) if model.uses_interaction else theta
    return features @ model.full_coupling().T


def physical_increment(
    model: PhysicalModel,
    theta_t0: np.ndarray,
    theta_future: np.ndarray,
) -> np.ndarray:
    """Increment from t0, exactly zero at zero separation."""

    return physical_absolute(model, theta_future) - physical_absolute(model, theta_t0)


def interpolate_theta(
    theta_grid: np.ndarray,
    time_grid: np.ndarray,
    query_times_s: np.ndarray,
) -> np.ndarray:
    """Shape-preserving interpolation of the five thermal features."""

    theta_grid = np.asarray(theta_grid, dtype=float)
    time_grid = np.asarray(time_grid, dtype=float)
    query = np.asarray(query_times_s, dtype=float)
    if query.ndim != 1:
        raise ValueError("query_times_s must be one-dimensional")
    out = np.empty((query.size, theta_grid.shape[1]), dtype=float)
    for col in range(theta_grid.shape[1]):
        out[:, col] = PchipInterpolator(time_grid, theta_grid[:, col])(query)
    return out


def hidden_mode_basis(
    model: PhysicalModel,
    theta_mean: np.ndarray,
    times_s: np.ndarray,
    *,
    decision_time_s: float,
    window_start_s: float | None = None,
) -> np.ndarray:
    """Absolute displacement basis per unit hidden-mode amplitude at t0.

    Returns shape ``(n_times, n_axes, 2)`` for the frame and scanner modes.
    A unit coefficient is a 1 K hidden-state excursion at ``t0``.  For the
    interaction model the basis includes the interaction column multiplying the
    holder mean, so the basis remains consistent with the full-model forecast.
    If ``window_start_s`` is supplied, the mode is defined to be zero before
    that local observation window; this is the declared local-observer
    convention used for causal history and avoids pretending that a
    window-local perturbation existed at the start of the whole run.
    """

    theta_mean = np.asarray(theta_mean, dtype=float)
    times = np.asarray(times_s, dtype=float)
    taus = (
        float(model.thermal_config.tau_frame_s),
        float(model.thermal_config.tau_scanner_s),
    )
    out = np.empty((times.size, len(model.axes), 2), dtype=float)
    for m, (col, tau) in enumerate(zip((3, 4), taus)):
        phi = np.exp(-(times - float(decision_time_s)) / tau)
        if window_start_s is not None:
            phi = np.where(times >= float(window_start_s) - 1.0e-12, phi, 0.0)
        coeff = np.tile(model.base_coupling[:, col], (times.size, 1))
        if model.uses_interaction:
            coeff = coeff + theta_mean[:, None] * model.interaction_coupling[:, col][None, :]
        out[:, :, m] = coeff * phi[:, None]
    return out


def apply_history_operator(
    absolute_series_nm: np.ndarray,
    series_time_s: np.ndarray,
    history: XYHistory,
) -> np.ndarray:
    """Apply the declared reference/frame operator to a series.

    ``absolute_series_nm`` has shape ``(n_times, n_channels)``.  The result has
    shape ``(n_observations, n_channels)``.  For instantaneous measurements the
    operator is ``x(t_obs) - x(t_ref)``.  For frame-level measurements it is
    ``mean_frame(current) - mean_frame(reference)``.  The same operator is
    applied to the data, the physical model, and any hidden-mode basis.
    """

    series = np.asarray(absolute_series_nm, dtype=float)
    grid = np.asarray(series_time_s, dtype=float)
    if series.shape[0] != grid.size:
        raise ValueError("absolute series and time grid lengths differ")
    n_obs = history.values_nm.shape[0]
    if n_obs == 0:
        return np.zeros((0, series.shape[1]), dtype=float)
    if history.mode == "instantaneous_relative":
        obs_idx = np.searchsorted(grid, history.time_s)
        ref_idx = int(np.searchsorted(grid, float(history.reference_time_s)))
        on_grid = (
            np.all(obs_idx < grid.size)
            and ref_idx < grid.size
            and np.all(np.abs(grid[obs_idx] - history.time_s) <= 1.0e-9)
            and abs(grid[ref_idx] - float(history.reference_time_s)) <= 1.0e-9
        )
        if on_grid:
            return series[obs_idx] - series[ref_idx][None, :]
        current = np.empty((n_obs, series.shape[1]), dtype=float)
        reference = np.empty((series.shape[1],), dtype=float)
        for axis in range(series.shape[1]):
            interpolator = PchipInterpolator(grid, series[:, axis])
            current[:, axis] = interpolator(history.time_s)
            reference[axis] = float(
                interpolator(np.asarray([history.reference_time_s], dtype=float))[0]
            )
        return current - reference[None, :]
    if history.mode == "frame_relative":
        if (
            history.frame_start_s is None
            or history.frame_end_s is None
            or history.reference_frame_start_s is None
            or history.reference_frame_end_s is None
        ):
            raise ValueError("Frame history is missing frame bounds")
        current = frame_average_timeseries(
            grid,
            series,
            history.frame_start_s,
            history.frame_end_s,
        )
        reference = frame_average_timeseries(
            grid,
            series,
            np.asarray([history.reference_frame_start_s], dtype=float),
            np.asarray([history.reference_frame_end_s], dtype=float),
        )[0]
        return current - reference[None, :]
    raise ValueError(f"Unsupported history mode {history.mode!r}")


@dataclass
class ObserverFit:
    """Regularized two-mode hidden-state fit on past XY residual increments."""

    delta_K: np.ndarray
    fallback: bool
    fallback_reason: str
    n_observation_units: int
    n_scalar_rows: int
    prior_std_K: float
    singular_values: np.ndarray
    condition_number: float | None
    window_s: float
    history_cadence: str
    metadata: dict[str, Any] = field(default_factory=dict)


def fit_hidden_mode_observer(
    model: PhysicalModel,
    *,
    theta_past: np.ndarray,
    past_time_s: np.ndarray,
    history: XYHistory,
    decision_time_s: float,
    prior_std_K: float,
    window_s: float | None = None,
    max_abs_prior_sd: float = 6.0,
) -> ObserverFit:
    """Fit frame/scanner amplitudes from causal residual XY measurements.

    The design matrix applies the same reference/frame-average operator to the
    two hidden-mode bases.  The residual is observed XY minus the
    temperature-conditioned physical forecast.  The estimate is regularized by
    a declared Gaussian prior on the thermal amplitudes.  Insufficient history
    returns ``fallback=True``; the caller must then use the physical forecast.

    The observer is local to the declared causal window.  Its unstable hidden
    modes are defined to be zero before that window and to have the amplitude
    of interest at ``decision_time_s``; this avoids assuming that a recent
    disturbance existed at the start of the entire run.
    """

    window = float(window_s) if window_s is not None else 0.0
    window_start = float(decision_time_s) - window if window > 0.0 else None
    n_units = int(
        np.count_nonzero(
            np.any(history.mask & (history.sigma_nm > 0.0), axis=1)
        )
    )
    if n_units < 2:
        return ObserverFit(
            delta_K=np.zeros(2, dtype=float),
            fallback=True,
            fallback_reason="fewer than two released XY observations in the causal window",
            n_observation_units=n_units,
            n_scalar_rows=0,
            prior_std_K=float(prior_std_K),
            singular_values=np.zeros(0, dtype=float),
            condition_number=None,
            window_s=window,
            history_cadence=history.cadence,
            metadata={"window_policy": "recent causal window"},
        )
    base_abs = physical_absolute(model, theta_past)[:, :2]
    base_increment = apply_history_operator(base_abs, past_time_s, history)
    residual = history.values_nm - base_increment
    basis_abs = hidden_mode_basis(
        model,
        theta_past[:, 0],
        past_time_s,
        decision_time_s=decision_time_s,
        window_start_s=window_start,
    )[:, :2, :]
    basis_increment = np.stack(
        [
            apply_history_operator(basis_abs[:, :, mode], past_time_s, history)
            for mode in range(2)
        ],
        axis=2,
    )

    rows_a: list[list[float]] = []
    rows_r: list[float] = []
    rows_sigma: list[float] = []
    valid_units = 0
    for i in range(history.values_nm.shape[0]):
        unit_valid = False
        for axis in range(2):
            if not bool(history.mask[i, axis]):
                continue
            sigma = float(history.sigma_nm[i, axis])
            if not np.isfinite(sigma) or sigma <= 0.0:
                continue
            rows_a.append([float(basis_increment[i, axis, 0]), float(basis_increment[i, axis, 1])])
            rows_r.append(float(residual[i, axis]))
            rows_sigma.append(sigma)
            unit_valid = True
        if unit_valid:
            valid_units += 1
    if valid_units < 2 or len(rows_r) < 2:
        return ObserverFit(
            delta_K=np.zeros(2, dtype=float),
            fallback=True,
            fallback_reason="fewer than two valid residual observations",
            n_observation_units=valid_units,
            n_scalar_rows=len(rows_r),
            prior_std_K=float(prior_std_K),
            singular_values=np.zeros(0, dtype=float),
            condition_number=None,
            window_s=window,
            history_cadence=history.cadence,
            metadata={"window_policy": "recent causal window"},
        )
    A = np.asarray(rows_a, dtype=float)
    r = np.asarray(rows_r, dtype=float)
    sigma = np.asarray(rows_sigma, dtype=float)
    Aw = A / sigma[:, None]
    rw = r / sigma
    singular = np.linalg.svd(Aw, compute_uv=False)
    penalty = 1.0 / (float(prior_std_K) ** 2)
    normal = Aw.T @ Aw + penalty * np.eye(2)
    rhs = Aw.T @ rw
    try:
        delta = np.linalg.solve(normal, rhs)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - defensive fallback
        return ObserverFit(
            delta_K=np.zeros(2, dtype=float),
            fallback=True,
            fallback_reason=f"linear solve failed: {exc}",
            n_observation_units=valid_units,
            n_scalar_rows=len(rows_r),
            prior_std_K=float(prior_std_K),
            singular_values=singular,
            condition_number=(
                float(singular[0] / singular[-1]) if singular[-1] > 0.0 else None
            ),
            window_s=window,
            history_cadence=history.cadence,
            metadata={"window_policy": "recent causal window"},
        )
    if float(np.max(np.abs(delta))) > float(max_abs_prior_sd) * float(prior_std_K):
        return ObserverFit(
            delta_K=np.zeros(2, dtype=float),
            fallback=True,
            fallback_reason=(
                "estimated hidden-mode amplitude exceeds the pre-specified "
                "prior trust region; physical forecast retained"
            ),
            n_observation_units=valid_units,
            n_scalar_rows=len(rows_r),
            prior_std_K=float(prior_std_K),
            singular_values=singular,
            condition_number=(
                float(singular[0] / singular[-1]) if singular[-1] > 0.0 else None
            ),
            window_s=window,
            history_cadence=history.cadence,
            metadata={
                "window_policy": "recent causal window",
                "rejected_delta_K": delta.tolist(),
                "trust_region_sd": float(max_abs_prior_sd),
            },
        )
    return ObserverFit(
        delta_K=delta,
        fallback=False,
        fallback_reason="",
        n_observation_units=valid_units,
        n_scalar_rows=len(rows_r),
        prior_std_K=float(prior_std_K),
        singular_values=singular,
        condition_number=float(singular[0] / singular[-1]) if singular[-1] > 0.0 else None,
        window_s=window,
        history_cadence=history.cadence,
        metadata={
            "window_policy": "recent causal window",
            "rows": len(rows_r),
            "observation_units": valid_units,
        },
    )


def observer_future_correction(
    model: PhysicalModel,
    *,
    theta_future: np.ndarray,
    theta_t0: np.ndarray,
    query_times_s: np.ndarray,
    decision_time_s: float,
    delta_K: np.ndarray,
) -> np.ndarray:
    """Propagate fitted hidden-mode amplitudes to future increments."""

    theta_future = np.asarray(theta_future, dtype=float)
    times = np.asarray(query_times_s, dtype=float)
    delta = np.asarray(delta_K, dtype=float)
    if delta.shape != (2,):
        raise ValueError("delta_K must have two entries")
    corr = np.zeros((times.size, len(model.axes)), dtype=float)
    taus = (
        float(model.thermal_config.tau_frame_s),
        float(model.thermal_config.tau_scanner_s),
    )
    for m, (col, tau) in enumerate(zip((3, 4), taus)):
        phi = np.exp(-(times - float(decision_time_s)) / tau)
        coeff_future = np.tile(model.base_coupling[:, col], (times.size, 1))
        coeff_t0 = np.tile(model.base_coupling[:, col], (1, 1))
        if model.uses_interaction:
            coeff_future = (
                coeff_future
                + theta_future[:, 0:1] * model.interaction_coupling[:, col][None, :]
            )
            coeff_t0 = (
                coeff_t0
                + theta_t0[0] * model.interaction_coupling[:, col][None, :]
            )
        corr += (coeff_future * phi[:, None] - coeff_t0) * delta[m]
    # Enforce the exact origin condition.
    corr[np.abs(times - float(decision_time_s)) <= 1.0e-12] = 0.0
    return corr


# ---------------------------------------------------------------------------
# Fitting the parsimonious temperature-interaction extension
# ---------------------------------------------------------------------------
@dataclass
class RidgeFitResult:
    coefficients: np.ndarray
    alpha: float
    scales: np.ndarray
    cv_rmse_nm: float
    cv_by_alpha: dict[str, float]
    singular_values: np.ndarray
    condition_number: float | None
    n_observations: int


def _weighted_ridge_cv_axis(
    X: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    run_ids: np.ndarray,
    alphas: Sequence[float],
) -> RidgeFitResult:
    """Standardized ridge with leave-one-run-out CV on calibration runs only."""

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or sigma.shape != y.shape:
        raise ValueError("Design, target, and sigma shapes are inconsistent")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)) or np.any(sigma <= 0):
        raise ValueError("Non-finite calibration values or non-positive sigma")
    weights = 1.0 / sigma
    Xw = X * weights[:, None]
    yw = y * weights
    scales = np.sqrt(np.mean(Xw * Xw, axis=0))
    scales = np.where(scales > 0.0, scales, 1.0)
    Xs = Xw / scales
    unique_runs = list(dict.fromkeys(str(v) for v in run_ids))
    cv_by_alpha: dict[str, float] = {}
    best_alpha = float(alphas[0])
    best_rmse = math.inf
    for alpha in alphas:
        validation: list[float] = []
        for held in unique_runs:
            train = np.asarray([str(v) != held for v in run_ids], dtype=bool)
            test = ~train
            if not np.any(train) or not np.any(test):
                continue
            gram = Xs[train].T @ Xs[train] + float(alpha) * np.eye(X.shape[1])
            coef = np.linalg.solve(gram, Xs[train].T @ yw[train])
            pred_weighted = Xs[test] @ coef
            pred_original = pred_weighted / weights[test]
            rmse = float(np.sqrt(np.mean((y[test] - pred_original) ** 2)))
            validation.append(rmse)
        if not validation:
            continue
        mean_rmse = float(np.mean(validation))
        cv_by_alpha[f"{float(alpha):.12g}"] = mean_rmse
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_alpha = float(alpha)
    gram = Xs.T @ Xs + best_alpha * np.eye(X.shape[1])
    coef_standardized = np.linalg.solve(gram, Xs.T @ yw)
    singular = np.linalg.svd(Xs, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0.0 else None
    return RidgeFitResult(
        coefficients=coef_standardized / scales,
        alpha=best_alpha,
        scales=scales,
        cv_rmse_nm=best_rmse if np.isfinite(best_rmse) else float("nan"),
        cv_by_alpha=cv_by_alpha,
        singular_values=singular,
        condition_number=condition,
        n_observations=int(y.size),
    )


def fit_temperature_coupling_model(
    *,
    calibration_histories: Mapping[str, list[XYHistory]],
    protocols: Mapping[str, Any],
    thermal_config: ThermalConfig,
    name: str = "temp_coupling",
    alphas: Sequence[float] = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0),
) -> PhysicalModel:
    """Fit ``d = B0 theta + B1 theta_mean theta`` using calibration runs only.

    Inputs are relative-XY measurement histories, protocol definitions, and a
    frozen thermal model.  Ground-truth drift/feature arrays are deliberately
    not accepted.  The feature and response values are aligned at the
    observation timestamps and the declared reference time.  Standardized ridge
    regularization is selected by leave-one-calibration-run-out
    cross-validation.
    """

    if not calibration_histories:
        raise ValueError("No calibration histories were supplied")
    design_parts: list[np.ndarray] = []
    response_parts: list[np.ndarray] = []
    sigma_parts: list[np.ndarray] = []
    run_id_parts: list[np.ndarray] = []
    feature_names = [
        "holder_mean",
        "east_west_difference",
        "north_south_difference",
        "frame",
        "scanner",
        "holder_mean_x_holder_mean",
        "holder_mean_x_east_west_difference",
        "holder_mean_x_north_south_difference",
        "holder_mean_x_frame",
        "holder_mean_x_scanner",
    ]
    for protocol_name, histories in calibration_histories.items():
        if protocol_name not in protocols:
            raise ValueError(f"Calibration protocol {protocol_name!r} is not defined")
        program = protocols[protocol_name]
        result = simulate_thermal_grid(program, thermal_config)
        time_grid = np.asarray(result.time_s, dtype=float)
        theta = theta_base(result)
        theta_mean = theta[:, 0]
        features = np.concatenate(
            [theta, theta_mean[:, None] * theta], axis=1
        )
        for history in histories:
            if history.mode != "instantaneous_relative":
                raise ValueError(
                    "Temperature-interaction calibration requires instantaneous "
                    "relative-XY histories"
                )
            n = history.values_nm.shape[0]
            if n == 0:
                continue
            # Match observation timestamps and the declared reference to the
            # exact thermal grid.  The synthetic calibration cadence is 1 s.
            obs_idx = np.searchsorted(time_grid, history.time_s)
            ref_idx = int(np.searchsorted(time_grid, float(history.reference_time_s)))
            if (
                ref_idx >= time_grid.size
                or np.any(obs_idx >= time_grid.size)
                or abs(time_grid[ref_idx] - float(history.reference_time_s)) > 1e-8
                or np.any(np.abs(time_grid[obs_idx] - history.time_s) > 1e-8)
            ):
                raise ValueError("Calibration observation times do not align with the thermal grid")
            X = features[obs_idx] - features[ref_idx][None, :]
            valid = np.all(history.mask, axis=1)
            if not np.any(valid):
                continue
            design_parts.append(X[valid])
            response_parts.append(history.values_nm[valid])
            sigma_parts.append(history.sigma_nm[valid])
            run_id_parts.append(np.full(int(np.count_nonzero(valid)), f"{protocol_name}|{history.metadata.get('random_seed', 0)}"))
    if not design_parts:
        raise ValueError("No valid calibration observations")
    X_all = np.vstack(design_parts)
    Y_all = np.vstack(response_parts)
    sigma_all = np.vstack(sigma_parts)
    run_ids = np.concatenate(run_id_parts)
    fits: list[RidgeFitResult] = []
    for axis in range(2):
        fits.append(
            _weighted_ridge_cv_axis(
                X_all,
                Y_all[:, axis],
                sigma_all[:, axis],
                run_ids,
                alphas,
            )
        )
    base_coupling = np.vstack([fits[0].coefficients[:5], fits[1].coefficients[:5]])
    interaction = np.vstack([fits[0].coefficients[5:], fits[1].coefficients[5:]])
    metadata = {
        "model": name,
        "axis_fits": {
            "x": {
                "alpha": fits[0].alpha,
                "cv_rmse_nm": fits[0].cv_rmse_nm,
                "cv_by_alpha": fits[0].cv_by_alpha,
                "singular_values": fits[0].singular_values.tolist(),
                "condition_number": fits[0].condition_number,
                "n_observations": fits[0].n_observations,
            },
            "y": {
                "alpha": fits[1].alpha,
                "cv_rmse_nm": fits[1].cv_rmse_nm,
                "cv_by_alpha": fits[1].cv_by_alpha,
                "singular_values": fits[1].singular_values.tolist(),
                "condition_number": fits[1].condition_number,
                "n_observations": fits[1].n_observations,
            },
        },
        "feature_names": feature_names,
        "n_observation_rows": int(X_all.shape[0]),
        "n_calibration_histories": int(sum(len(v) for v in calibration_histories.values())),
        "reference_temperature_C": float(thermal_config.ambient_temperature_C),
        "functional_form": (
            "d = B0 theta + B1 (T_holder_mean - T_ambient) theta; the Phase 2 "
            "temperature-dependent generator has the same form with B1 = f B0 "
            "when the features are exact. The competitor uses estimated features "
            "and free coefficients, so it is correctly specified but not a "
            "literal copy of generator coefficients."
        ),
    }
    return PhysicalModel(
        name=name,
        thermal_config=thermal_config,
        base_coupling=base_coupling,
        interaction_coupling=interaction,
        axes=AXIS_XY,
        z_defined=False,
        source="Phase 3A calibration runs only",
        fit_metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Simple trajectory baselines
# ---------------------------------------------------------------------------
def constant_velocity_increment(
    history: XYHistory,
    *,
    query_times_s: np.ndarray,
    decision_time_s: float,
) -> np.ndarray:
    """Causal constant-velocity fit to relative-XY history.

    The history values are displacements relative to a declared reference, so
    the model is ``y = v * (t - t_ref)`` through the reference origin.  The
    velocity is precision-weighted.  Forecast increments are ``v * (t - t0)``
    with exactly zero at the decision time.
    """

    times = np.asarray(query_times_s, dtype=float)
    out = np.zeros((times.size, 2), dtype=float)
    if history.values_nm.shape[0] == 0:
        return out
    valid = np.all(history.mask, axis=1)
    if not np.any(valid):
        return out
    dt = history.time_s[valid] - float(history.reference_time_s)
    y = history.values_nm[valid]
    sigma = history.sigma_nm[valid]
    weights = 1.0 / (sigma * sigma)
    numerator = np.sum(weights * y * dt[:, None], axis=0)
    denominator = np.sum(weights * dt[:, None] ** 2, axis=0)
    velocity = numerator / denominator
    out = velocity[None, :] * (times - float(decision_time_s))[:, None]
    out[np.abs(times - float(decision_time_s)) <= 1.0e-12] = 0.0
    return out


def observer_prior_sensitivity(
    model: PhysicalModel,
    *,
    theta_past: np.ndarray,
    past_time_s: np.ndarray,
    history: XYHistory,
    decision_time_s: float,
    prior_stds: Sequence[float],
    window_s: float | None = None,
) -> dict[str, Any]:
    """Fit the observer under several priors and report amplitude sensitivity."""

    estimates: dict[str, Any] = {}
    for prior in prior_stds:
        fit = fit_hidden_mode_observer(
            model,
            theta_past=theta_past,
            past_time_s=past_time_s,
            history=history,
            decision_time_s=decision_time_s,
            prior_std_K=float(prior),
            window_s=window_s,
            max_abs_prior_sd=6.0,
        )
        estimates[f"{float(prior):.12g}"] = {
            "delta_K": fit.delta_K.tolist(),
            "fallback": fit.fallback,
            "fallback_reason": fit.fallback_reason,
            "n_observation_units": fit.n_observation_units,
            "condition_number": fit.condition_number,
        }
    return estimates
