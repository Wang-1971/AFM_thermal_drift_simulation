"""Joint thermal and thermo-mechanical calibration.

The joint objective is

    L(p, B) = L_temperature
              + lambda_d L_drift
              + lambda_r L_regularization.

Temperature and drift residuals are normalized by their measurement
uncertainties.  Frame/scanner thermal gains are fixed at the documented nominal
values because a gain and its corresponding coupling coefficient are not
separately identifiable from drift alone.  Hidden time constants are also held
fixed in the primary identifiable parameterization; the identifiability
analysis explains why and a nuisance-instrument benchmark demonstrates the
consequence.

Three estimators are supported:

* ``sequential`` -- thermal fit followed by conditional coupling fit;
* ``varpro`` -- variable projection, with linear coupling coefficients solved
  conditionally for each nonlinear thermal-parameter candidate;
* ``joint`` -- explicit nonlinear least squares over thermal and coupling
  parameters simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .coupling_identification import (
    FEATURE_NAMES,
    CouplingEstimate,
    CouplingIdentificationConfig,
    FeatureTrajectory,
    _assemble_design_and_response,
    estimate_coupling,
    feature_trajectory_from_thermal,
)
from .observation_model import ObservationDataset
from .state_space import simulate_thermal_state_space
from .thermal_identification import (
    ThermalIdentificationConfig,
    identify_holder_time_constants,
    residual_diagnostics,
)
from .thermal_model import ThermalConfig


@dataclass(frozen=True)
class JointCalibrationConfig:
    """Weights, regularization, starts, and numerical settings for joint fits."""

    lambda_d: float = 1.0
    lambda_r: float = 1.0e-6
    regularization_scale_nm_per_K: float = 1.0
    estimate_hidden_time_constants: bool = True
    start_factors: tuple[float, ...] = (0.8, 1.0, 1.2)
    tau_bounds_factor: tuple[float, float] = (0.1, 10.0)
    b_parameter_scale_nm_per_K: float = 10.0
    b_bounds_nm_per_K: tuple[float, float] = (-100.0, 100.0)
    max_nfev_varpro: int = 100
    max_nfev_joint: int = 100
    ftol: float = 1.0e-9
    xtol: float = 1.0e-9
    gtol: float = 1.0e-9
    noise_floor_C: float = 1.0e-6
    noise_floor_nm: float = 1.0e-6
    raise_on_all_failures: bool = False

    def __post_init__(self) -> None:
        if self.lambda_d < 0.0 or self.lambda_r < 0.0:
            raise ValueError("lambda_d and lambda_r must be non-negative")
        if len(self.start_factors) == 0 or any(f <= 0.0 for f in self.start_factors):
            raise ValueError("start_factors must be non-empty and positive")
        low, high = self.tau_bounds_factor
        if low <= 0.0 or high <= low:
            raise ValueError("tau_bounds_factor must satisfy 0 < low < high")
        if self.regularization_scale_nm_per_K <= 0.0:
            raise ValueError("regularization_scale_nm_per_K must be positive")
        if self.b_parameter_scale_nm_per_K <= 0.0:
            raise ValueError("b_parameter_scale_nm_per_K must be positive")
        if self.b_bounds_nm_per_K[0] >= self.b_bounds_nm_per_K[1]:
            raise ValueError("b_bounds_nm_per_K must satisfy low < high")
        if self.noise_floor_C <= 0.0 or self.noise_floor_nm <= 0.0:
            raise ValueError("noise floors must be positive")


@dataclass
class JointCalibrationResult:
    """Calibrated parameters, optimizer records, and residual summaries."""

    method: str
    tau_hat_s: np.ndarray
    tau_frame_hat_s: float
    tau_scanner_hat_s: float
    coupling_nm_per_K: np.ndarray
    coupling_std_nm_per_K: np.ndarray | None
    active_sensor_indices: tuple[int, ...]
    active_tau_indices: tuple[int, ...]
    estimated_axes: tuple[str, ...]
    convergence: dict[str, Any]
    per_start: list[dict[str, Any]]
    temperature_residuals_C: np.ndarray
    drift_residuals_nm: dict[str, np.ndarray]
    temperature_residual_statistics: dict[str, Any]
    drift_residual_statistics: dict[str, Any]
    runtime_s: float
    success: bool
    regularization: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fitted_thermal_config(self) -> ThermalConfig:
        base = self.metadata.get("nominal_thermal_config")
        if base is None:
            raise RuntimeError("Result does not retain the nominal thermal configuration")
        return replace(
            base,
            tau_holder_s=tuple(float(v) for v in self.tau_hat_s),
            tau_frame_s=float(self.tau_frame_hat_s),
            tau_scanner_s=float(self.tau_scanner_hat_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "tau_hat_s": self.tau_hat_s.tolist(),
            "tau_frame_hat_s": float(self.tau_frame_hat_s),
            "tau_scanner_hat_s": float(self.tau_scanner_hat_s),
            "coupling_nm_per_K": self.coupling_nm_per_K.tolist(),
            "coupling_std_nm_per_K": None
            if self.coupling_std_nm_per_K is None
            else self.coupling_std_nm_per_K.tolist(),
            "active_sensor_indices": list(self.active_sensor_indices),
            "active_tau_indices": list(self.active_tau_indices),
            "estimated_axes": list(self.estimated_axes),
            "convergence": self.convergence,
            "per_start": self.per_start,
            "temperature_residual_statistics": self.temperature_residual_statistics,
            "drift_residual_statistics": self.drift_residual_statistics,
            "runtime_s": self.runtime_s,
            "success": self.success,
            "regularization": self.regularization,
            "metadata": {
                key: value
                for key, value in self.metadata.items()
                if key != "nominal_thermal_config"
            },
        }


def _active_thermal_entries(
    active_holder_indices: Sequence[int], estimate_hidden: bool
) -> tuple[tuple[str, int | None], ...]:
    entries: list[tuple[str, int | None]] = [
        ("holder", int(i)) for i in active_holder_indices
    ]
    if estimate_hidden:
        entries.extend([("frame", None), ("scanner", None)])
    return tuple(entries)


def _thermal_log_vector(
    nominal_thermal: ThermalConfig,
    entries: Sequence[tuple[str, int | None]],
    *,
    multiplier: float = 1.0,
) -> np.ndarray:
    values: list[float] = []
    for kind, target in entries:
        if kind == "holder":
            tau = float(nominal_thermal.tau_holder_s[int(target)])
        elif kind == "frame":
            tau = float(nominal_thermal.tau_frame_s)
        elif kind == "scanner":
            tau = float(nominal_thermal.tau_scanner_s)
        else:
            raise ValueError(f"Unknown thermal entry kind: {kind}")
        values.append(float(np.log(tau * float(multiplier))))
    return np.asarray(values, dtype=float)


def _thermal_bounds(
    nominal_thermal: ThermalConfig,
    entries: Sequence[tuple[str, int | None]],
    bounds_factor: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    low_factor, high_factor = bounds_factor
    lower: list[float] = []
    upper: list[float] = []
    for kind, target in entries:
        if kind == "holder":
            tau = float(nominal_thermal.tau_holder_s[int(target)])
        elif kind == "frame":
            tau = float(nominal_thermal.tau_frame_s)
        elif kind == "scanner":
            tau = float(nominal_thermal.tau_scanner_s)
        else:
            raise ValueError(f"Unknown thermal entry kind: {kind}")
        lower.append(float(np.log(tau * low_factor)))
        upper.append(float(np.log(tau * high_factor)))
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def _thermal_from_log_vector(
    nominal_thermal: ThermalConfig,
    entries: Sequence[tuple[str, int | None]],
    log_parameters: np.ndarray,
) -> ThermalConfig:
    taus = np.asarray(nominal_thermal.tau_holder_s, dtype=float).copy()
    tau_frame = float(nominal_thermal.tau_frame_s)
    tau_scanner = float(nominal_thermal.tau_scanner_s)
    for (kind, target), value in zip(entries, log_parameters):
        tau = float(np.exp(value))
        if kind == "holder":
            taus[int(target)] = tau
        elif kind == "frame":
            tau_frame = tau
        elif kind == "scanner":
            tau_scanner = tau
        else:
            raise ValueError(f"Unknown thermal entry kind: {kind}")
    return replace(
        nominal_thermal,
        tau_holder_s=tuple(float(v) for v in taus),
        tau_frame_s=tau_frame,
        tau_scanner_s=tau_scanner,
    )


def _prepare_temperature_residuals(
    observations: Sequence[ObservationDataset],
    programs: Mapping[str, Any],
    protocol_names: Sequence[str],
    thermal_config: ThermalConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw (C) and weighted temperature residuals for a thermal candidate."""
    raw: list[np.ndarray] = []
    weighted: list[np.ndarray] = []
    for protocol_name, observation in zip(protocol_names, observations):
        if observation.temperature is None:
            continue
        temp_obs = observation.temperature
        sim_times = np.unique(
            np.concatenate(
                [
                    np.asarray(programs[protocol_name].time_grid(), dtype=float),
                    np.asarray(temp_obs.time_s, dtype=float),
                ]
            )
        )
        sim = simulate_thermal_state_space(
            programs[protocol_name], thermal_config, output_times_s=sim_times
        )
        # Since sim_times includes every observation time, use exact indices.
        idx = np.searchsorted(sim.time_s, temp_obs.time_s)
        if np.any(idx >= sim.time_s.size) or np.any(
            ~np.isclose(sim.time_s[idx], temp_obs.time_s, rtol=0.0, atol=1.0e-9)
        ):
            raise RuntimeError("Temperature observation time was not retained in simulation")
        prediction = (
            sim.temperatures_C[idx][:, list(temp_obs.sensor_indices)]
            + temp_obs.bias_C[None, :]
        )
        residual = temp_obs.values_C - prediction
        raw.append(residual[temp_obs.mask])
        sigma = np.maximum(temp_obs.sigma_C, 1.0e-9)
        weighted.append((residual / sigma)[temp_obs.mask])
    if not raw:
        return np.array([], dtype=float), np.array([], dtype=float)
    return (
        np.concatenate([value.reshape(-1) for value in raw]),
        np.concatenate([value.reshape(-1) for value in weighted]),
    )


def _build_feature_trajectories(
    observations: Sequence[ObservationDataset],
    programs: Mapping[str, Any],
    protocol_names: Sequence[str],
    thermal_config: ThermalConfig,
) -> dict[str, FeatureTrajectory]:
    features: dict[str, FeatureTrajectory] = {}
    for protocol_name, observation in zip(protocol_names, observations):
        times_list = [np.asarray(programs[protocol_name].time_grid(), dtype=float)]
        if observation.temperature is not None:
            times_list.append(np.asarray(observation.temperature.time_s, dtype=float))
        if observation.drift is not None:
            times_list.append(np.asarray(observation.drift.time_s, dtype=float))
        times = np.unique(np.concatenate(times_list))
        sim = simulate_thermal_state_space(
            programs[protocol_name], thermal_config, output_times_s=times
        )
        features[protocol_name] = feature_trajectory_from_thermal(sim)
    return features


def _conditional_coupling(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    feature_trajectories: Mapping[str, FeatureTrajectory],
    *,
    active_axes: Sequence[str],
    b_prior: np.ndarray,
    lambda_d: float,
    lambda_r: float,
    regularization_scale: float,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Solve B conditionally by weighted linear least squares.

    Returns ``(B, drift_residual_vector, raw_residuals_by_axis)``.  The drift
    residual vector is normalized by measurement uncertainty and includes the
    regularization rows; it is the residual vector used by variable projection.
    """
    drift_observations = [
        observation.drift
        for observation in observations
        if observation.drift is not None
    ]
    drift_names = [
        protocol_name
        for protocol_name, observation in zip(protocol_names, observations)
        if observation.drift is not None
    ]
    assembled = _assemble_design_and_response(
        drift_observations,
        drift_names,
        feature_trajectories,
        config=CouplingIdentificationConfig(method="wls"),
    )
    b_hat = np.full((3, 5), np.nan, dtype=float)
    residual_pieces: list[np.ndarray] = []
    raw_by_axis: list[np.ndarray] = []
    sqrt_lambda_d = np.sqrt(max(lambda_d, 0.0))
    sqrt_lambda_r = np.sqrt(max(lambda_r, 0.0))
    for axis in active_axes:
        axis_index = ("x", "y", "z").index(axis)
        design_parts = assembled["design_rows"][axis]
        response_parts = assembled["response_rows"][axis]
        weight_parts = assembled["weight_rows"][axis]
        if not design_parts:
            continue
        design = np.vstack(design_parts)
        response = np.concatenate(response_parts)
        weights = np.concatenate(weight_parts)
        weighted_design = design * (sqrt_lambda_d * weights[:, None])
        weighted_response = response * (sqrt_lambda_d * weights)
        prior = np.asarray(b_prior[axis_index, :], dtype=float)
        if sqrt_lambda_r > 0.0:
            ridge = sqrt_lambda_r / regularization_scale
            augmented_design = np.vstack(
                [weighted_design, ridge * np.eye(5, dtype=float)]
            )
            augmented_response = np.concatenate(
                [weighted_response, ridge * prior]
            )
            solution = np.linalg.lstsq(augmented_design, augmented_response, rcond=None)[0]
        else:
            solution = np.linalg.lstsq(weighted_design, weighted_response, rcond=None)[0]
        b_hat[axis_index, :] = solution
        raw = response - design @ solution
        raw_by_axis.append(raw)
        residual_pieces.append((sqrt_lambda_d * weights) * raw)
        if sqrt_lambda_r > 0.0:
            residual_pieces.append(
                (sqrt_lambda_r / regularization_scale) * (solution - prior)
            )
    if not residual_pieces:
        return b_hat, np.array([], dtype=float), raw_by_axis
    return b_hat, np.concatenate([piece.reshape(-1) for piece in residual_pieces]), raw_by_axis


def _joint_residual_vector(
    parameter_vector: np.ndarray,
    *,
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    nominal_thermal: ThermalConfig,
    thermal_entries: Sequence[tuple[str, int | None]],
    active_axes: Sequence[str],
    coupling_prior: np.ndarray,
    config: JointCalibrationConfig,
    b_prior: np.ndarray,
    explicit_b: bool,
) -> np.ndarray:
    """Residual vector for either variable projection or explicit joint least squares."""
    n_tau = len(thermal_entries)
    thermal_config = _thermal_from_log_vector(
        nominal_thermal, thermal_entries, parameter_vector[:n_tau]
    )
    _, temp_weighted = _prepare_temperature_residuals(
        observations, programs, protocol_names, thermal_config
    )
    features = _build_feature_trajectories(
        observations, programs, protocol_names, thermal_config
    )
    pieces: list[np.ndarray] = [temp_weighted]
    if explicit_b:
        b_hat = np.full((3, 5), np.nan, dtype=float)
        for local, axis in enumerate(active_axes):
            axis_index = ("x", "y", "z").index(axis)
            start = n_tau + local * 5
            b_hat[axis_index, :] = (
                parameter_vector[start : start + 5] * config.b_parameter_scale_nm_per_K
            )
        drift_obs = [
            observation.drift
            for observation in observations
            if observation.drift is not None
        ]
        drift_names = [
            protocol_name
            for protocol_name, observation in zip(protocol_names, observations)
            if observation.drift is not None
        ]
        assembled = _assemble_design_and_response(
            drift_obs,
            drift_names,
            features,
            config=CouplingIdentificationConfig(method="wls"),
        )
        sqrt_lambda_d = np.sqrt(config.lambda_d)
        sqrt_lambda_r = np.sqrt(config.lambda_r)
        for axis in active_axes:
            axis_index = ("x", "y", "z").index(axis)
            if not assembled["design_rows"][axis]:
                continue
            design = np.vstack(assembled["design_rows"][axis])
            response = np.concatenate(assembled["response_rows"][axis])
            weights = np.concatenate(assembled["weight_rows"][axis])
            solution = b_hat[axis_index, :]
            pieces.append((sqrt_lambda_d * weights) * (response - design @ solution))
            if sqrt_lambda_r > 0.0:
                pieces.append(
                    (sqrt_lambda_r / config.regularization_scale_nm_per_K)
                    * (solution - b_prior[axis_index, :])
                )
    else:
        _, drift_residual, _ = _conditional_coupling(
            observations,
            protocol_names,
            features,
            active_axes=active_axes,
            b_prior=b_prior,
            lambda_d=config.lambda_d,
            lambda_r=config.lambda_r,
            regularization_scale=config.regularization_scale_nm_per_K,
        )
        pieces.append(drift_residual)
    finite_pieces = [
        np.asarray(piece, dtype=float).reshape(-1)
        for piece in pieces
        if np.asarray(piece).size > 0
    ]
    if not finite_pieces:
        return np.array([], dtype=float)
    return np.concatenate(finite_pieces)


def _active_from_observations(
    observations: Sequence[ObservationDataset],
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    sensors: set[int] = set()
    axes: set[str] = set()
    for observation in observations:
        if observation.temperature is not None:
            sensors.update(int(i) for i in observation.temperature.sensor_indices)
        if observation.drift is not None:
            axes.update(str(axis).lower() for axis in observation.drift.axes)
    if not sensors or not axes:
        raise ValueError(
            "Joint calibration requires both temperature and drift observations"
        )
    return tuple(sorted(sensors)), tuple(a for a in ("x", "y", "z") if a in axes)


def calibrate_jointly(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    nominal_thermal: ThermalConfig,
    b_prior: np.ndarray,
    *,
    method: str = "varpro",
    config: JointCalibrationConfig | None = None,
) -> JointCalibrationResult:
    """Calibrate holder thermal and coupling parameters with a chosen estimator."""
    cfg = config or JointCalibrationConfig()
    observations = list(observations)
    protocol_names = list(protocol_names)
    if len(observations) == 0:
        raise ValueError("At least one observation dataset is required")
    if len(observations) != len(protocol_names):
        raise ValueError("observations and protocol_names must have equal length")
    if method not in {"sequential", "varpro", "joint"}:
        raise ValueError("method must be 'sequential', 'varpro', or 'joint'")
    active_sensors, active_axes = _active_from_observations(observations)
    active_taus = active_sensors
    nominal_taus = np.asarray(nominal_thermal.tau_holder_s, dtype=float)
    low_factor, high_factor = cfg.tau_bounds_factor
    thermal_entries = _active_thermal_entries(
        active_taus, cfg.estimate_hidden_time_constants
    )
    lower_log, upper_log = _thermal_bounds(
        nominal_thermal, thermal_entries, cfg.tau_bounds_factor
    )
    thermal_log_nominal = _thermal_log_vector(
        nominal_thermal, thermal_entries, multiplier=1.0
    )
    b_prior = np.asarray(b_prior, dtype=float)
    if b_prior.shape != (3, 5):
        raise ValueError("b_prior must have shape (3, 5)")
    import time

    wall_start = time.perf_counter()
    per_start: list[dict[str, Any]] = []
    best: Any = None
    best_meta: dict[str, Any] | None = None

    if method == "sequential":
        thermal_obs = [
            observation.temperature
            for observation in observations
            if observation.temperature is not None
        ]
        thermal_names = [
            protocol_name
            for protocol_name, observation in zip(protocol_names, observations)
            if observation.temperature is not None
        ]
        thermal_cfg = ThermalIdentificationConfig(
            start_factors=cfg.start_factors,
            tau_bounds_factor=cfg.tau_bounds_factor,
            max_nfev=cfg.max_nfev_varpro,
            ftol=cfg.ftol,
            xtol=cfg.xtol,
            gtol=cfg.gtol,
            noise_floor_C=cfg.noise_floor_C,
        )
        thermal_result = identify_holder_time_constants(
            thermal_obs,
            thermal_names,
            programs,
            nominal_thermal,
            config=thermal_cfg,
        )
        thermal_config = thermal_result.fitted_thermal_config
        features = _build_feature_trajectories(
            observations, programs, protocol_names, thermal_config
        )
        drift_obs = [
            observation.drift
            for observation in observations
            if observation.drift is not None
        ]
        drift_names = [
            protocol_name
            for protocol_name, observation in zip(protocol_names, observations)
            if observation.drift is not None
        ]
        coupling_result = estimate_coupling(
            drift_obs,
            drift_names,
            features,
            config=CouplingIdentificationConfig(method="wls"),
        )
        raw_temp, weighted_temp = _prepare_temperature_residuals(
            observations, programs, protocol_names, thermal_config
        )
        drift_residuals = _drift_residuals_at(
            observations,
            protocol_names,
            features,
            coupling_result.coupling_nm_per_K,
            active_axes,
        )
        best = {
            "tau": thermal_result.tau_hat_s,
            "tau_frame": nominal_thermal.tau_frame_s,
            "tau_scanner": nominal_thermal.tau_scanner_s,
            "coupling": coupling_result.coupling_nm_per_K,
            "coupling_std": coupling_result.coupling_std_nm_per_K,
            "thermal_result": thermal_result,
            "coupling_result": coupling_result,
            "temperature_residuals_C": raw_temp,
            "drift_residuals": drift_residuals,
            "success": bool(thermal_result.success and coupling_result.success),
            "convergence": {
                "thermal": thermal_result.convergence,
                "coupling_success": coupling_result.success,
                "coupling_warnings": coupling_result.warnings,
            },
        }
        per_start = [
            {
                "start_index": idx,
                "success": bool(record.get("success", False)),
                "estimated_s": None,
                "cost": record.get("cost"),
                "runtime_s": record.get("runtime_s"),
                "message": record.get("message", ""),
            }
            for idx, record in enumerate(thermal_result.per_start)
        ]
        best_meta = {
            "thermal_identification": thermal_result,
            "coupling_identification": coupling_result,
        }
    else:
        for start_index, factor in enumerate(cfg.start_factors):
            trial_start = time.perf_counter()
            initial_vector = np.clip(
                thermal_log_nominal + np.log(float(factor)),
                lower_log + 1.0e-9,
                upper_log - 1.0e-9,
            )
            # Recover a full four-holder configuration for bookkeeping while the
            # optimization vector contains only the active thermal parameters.
            if method == "varpro":
                bounds = (lower_log, upper_log)
                try:
                    result = least_squares(
                        lambda vector: _joint_residual_vector(
                            vector,
                            observations=observations,
                            protocol_names=protocol_names,
                            programs=programs,
                            nominal_thermal=nominal_thermal,
                            thermal_entries=thermal_entries,
                            active_axes=active_axes,
                            coupling_prior=b_prior,
                            config=cfg,
                            b_prior=b_prior,
                            explicit_b=False,
                        ),
                        initial_vector,
                        bounds=bounds,
                        method="trf",
                        max_nfev=cfg.max_nfev_varpro,
                        ftol=cfg.ftol,
                        xtol=cfg.xtol,
                        gtol=cfg.gtol,
                    )
                    thermal_config = _thermal_from_log_vector(
                        nominal_thermal, thermal_entries, result.x[: len(thermal_entries)]
                    )
                    tau_hat = np.asarray(thermal_config.tau_holder_s, dtype=float).copy()
                    tau_hat_full = tau_hat
                    features = _build_feature_trajectories(
                        observations, programs, protocol_names, thermal_config
                    )
                    coupling_hat, _, _ = _conditional_coupling(
                        observations,
                        protocol_names,
                        features,
                        active_axes=active_axes,
                        b_prior=b_prior,
                        lambda_d=cfg.lambda_d,
                        lambda_r=cfg.lambda_r,
                        regularization_scale=cfg.regularization_scale_nm_per_K,
                    )
                    raw_temp, _ = _prepare_temperature_residuals(
                        observations, programs, protocol_names, thermal_config
                    )
                    drift_residuals = _drift_residuals_at(
                        observations,
                        protocol_names,
                        features,
                        coupling_hat,
                        active_axes,
                    )
                    record = {
                        "start_index": start_index,
                        "success": bool(result.success),
                        "status": int(result.status),
                        "message": str(result.message),
                        "cost": float(result.cost),
                        "nfev": int(result.nfev),
                        "initial_guess_s": np.exp(initial_vector).tolist(),
                        "estimated_s": tau_hat.tolist(),
                        "tau_frame_s": float(thermal_config.tau_frame_s),
                        "tau_scanner_s": float(thermal_config.tau_scanner_s),
                        "runtime_s": float(time.perf_counter() - trial_start),
                        "error": None,
                    }
                    candidate = {
                        "tau": tau_hat,
                        "tau_frame": thermal_config.tau_frame_s,
                        "tau_scanner": thermal_config.tau_scanner_s,
                        "coupling": coupling_hat,
                        "coupling_std": None,
                        "temperature_residuals_C": raw_temp,
                        "drift_residuals": drift_residuals,
                        "success": bool(result.success),
                        "convergence": {
                            "success": bool(result.success),
                            "status": int(result.status),
                            "message": str(result.message),
                            "cost": float(result.cost),
                            "nfev": int(result.nfev),
                            "optimality": float(result.optimality),
                        },
                    }
                    per_start.append(record)
                    if result.success and (best is None or result.cost < best["convergence"]["cost"]):
                        best = candidate
                        best_meta = {"optimizer": result}
                except Exception as exc:  # noqa: BLE001
                    per_start.append(
                        {
                            "start_index": start_index,
                            "success": False,
                            "status": -1,
                            "message": "Optimizer raised an exception",
                            "cost": np.inf,
                            "nfev": 0,
                            "initial_guess_s": np.exp(initial_vector).tolist(),
                            "estimated_s": None,
                            "runtime_s": float(time.perf_counter() - trial_start),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
            else:
                # Explicit joint least squares: B is parameterized in scaled
                # units to keep the trust-region problem well conditioned.
                thermal_config_start = _thermal_from_log_vector(
                    nominal_thermal, thermal_entries, initial_vector[: len(thermal_entries)]
                )
                features_start = _build_feature_trajectories(
                    observations, programs, protocol_names, thermal_config_start
                )
                b_start, _, _ = _conditional_coupling(
                    observations,
                    protocol_names,
                    features_start,
                    active_axes=active_axes,
                    b_prior=b_prior,
                    lambda_d=cfg.lambda_d,
                    lambda_r=cfg.lambda_r,
                    regularization_scale=cfg.regularization_scale_nm_per_K,
                )
                b_vector_parts = []
                for axis in active_axes:
                    axis_index = ("x", "y", "z").index(axis)
                    b_vector_parts.append(
                        b_start[axis_index, :] / cfg.b_parameter_scale_nm_per_K
                    )
                initial_vector = np.concatenate(
                    [initial_vector[: len(thermal_entries)], *b_vector_parts]
                )
                b_low, b_high = cfg.b_bounds_nm_per_K
                bounds = (
                    np.concatenate(
                        [lower_log, np.full(5 * len(active_axes), b_low / cfg.b_parameter_scale_nm_per_K)]
                    ),
                    np.concatenate(
                        [upper_log, np.full(5 * len(active_axes), b_high / cfg.b_parameter_scale_nm_per_K)]
                    ),
                )
                try:
                    result = least_squares(
                        lambda vector: _joint_residual_vector(
                            vector,
                            observations=observations,
                            protocol_names=protocol_names,
                            programs=programs,
                            nominal_thermal=nominal_thermal,
                            thermal_entries=thermal_entries,
                            active_axes=active_axes,
                            coupling_prior=b_prior,
                            config=cfg,
                            b_prior=b_prior,
                            explicit_b=True,
                        ),
                        initial_vector,
                        bounds=bounds,
                        method="trf",
                        max_nfev=cfg.max_nfev_joint,
                        ftol=cfg.ftol,
                        xtol=cfg.xtol,
                        gtol=cfg.gtol,
                    )
                    thermal_config = _thermal_from_log_vector(
                        nominal_thermal, thermal_entries, result.x[: len(thermal_entries)]
                    )
                    tau_hat = np.asarray(thermal_config.tau_holder_s, dtype=float).copy()
                    b_hat = np.full((3, 5), np.nan, dtype=float)
                    for local, axis in enumerate(active_axes):
                        axis_index = ("x", "y", "z").index(axis)
                        b_offset = len(thermal_entries) + local * 5
                        b_hat[axis_index, :] = (
                            result.x[b_offset : b_offset + 5] * cfg.b_parameter_scale_nm_per_K
                        )
                    features = _build_feature_trajectories(
                        observations, programs, protocol_names, thermal_config
                    )
                    raw_temp, _ = _prepare_temperature_residuals(
                        observations, programs, protocol_names, thermal_config
                    )
                    drift_residuals = _drift_residuals_at(
                        observations, protocol_names, features, b_hat, active_axes
                    )
                    record = {
                        "start_index": start_index,
                        "success": bool(result.success),
                        "status": int(result.status),
                        "message": str(result.message),
                        "cost": float(result.cost),
                        "nfev": int(result.nfev),
                        "initial_guess_s": np.exp(initial_vector[: len(thermal_entries)]).tolist(),
                        "estimated_s": tau_hat.tolist(),
                        "tau_frame_s": float(thermal_config.tau_frame_s),
                        "tau_scanner_s": float(thermal_config.tau_scanner_s),
                        "runtime_s": float(time.perf_counter() - trial_start),
                        "error": None,
                    }
                    candidate = {
                        "tau": tau_hat,
                        "tau_frame": thermal_config.tau_frame_s,
                        "tau_scanner": thermal_config.tau_scanner_s,
                        "coupling": b_hat,
                        "coupling_std": None,
                        "temperature_residuals_C": raw_temp,
                        "drift_residuals": drift_residuals,
                        "success": bool(result.success),
                        "convergence": {
                            "success": bool(result.success),
                            "status": int(result.status),
                            "message": str(result.message),
                            "cost": float(result.cost),
                            "nfev": int(result.nfev),
                            "optimality": float(result.optimality),
                        },
                    }
                    per_start.append(record)
                    if result.success and (best is None or result.cost < best["convergence"]["cost"]):
                        best = candidate
                        best_meta = {"optimizer": result}
                except Exception as exc:  # noqa: BLE001
                    per_start.append(
                        {
                            "start_index": start_index,
                            "success": False,
                            "status": -1,
                            "message": "Optimizer raised an exception",
                            "cost": np.inf,
                            "nfev": 0,
                            "initial_guess_s": np.exp(initial_vector[: len(thermal_entries)]).tolist(),
                            "estimated_s": None,
                            "runtime_s": float(time.perf_counter() - trial_start),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue

    runtime = time.perf_counter() - wall_start
    if best is None:
        if cfg.raise_on_all_failures:
            raise RuntimeError("All joint calibration starts failed")
        # Return a marked failure, never a silently accepted nominal estimate.
        return JointCalibrationResult(
            method=method,
            tau_hat_s=nominal_taus.copy(),
            tau_frame_hat_s=float(nominal_thermal.tau_frame_s),
            tau_scanner_hat_s=float(nominal_thermal.tau_scanner_s),
            coupling_nm_per_K=np.full((3, 5), np.nan),
            coupling_std_nm_per_K=None,
            active_sensor_indices=active_sensors,
            active_tau_indices=active_taus,
            estimated_axes=active_axes,
            convergence={"success": False, "message": "All calibration starts failed."},
            per_start=per_start,
            temperature_residuals_C=np.array([], dtype=float),
            drift_residuals_nm={axis: np.array([], dtype=float) for axis in active_axes},
            temperature_residual_statistics={"n": 0, "reason": "calibration failed"},
            drift_residual_statistics={},
            runtime_s=runtime,
            success=False,
            regularization={
                "lambda_d": cfg.lambda_d,
                "lambda_r": cfg.lambda_r,
                "scale_nm_per_K": cfg.regularization_scale_nm_per_K,
            },
            metadata={
                "method": method,
                "failure": True,
                "nominal_thermal_config": nominal_thermal,
                "note": "No optimized parameters are reported in this failure state.",
            },
        )
    if method == "sequential":
        coupling_std_best = best.get("coupling_std")
    else:
        coupling_std_best = best.get("coupling_std")
    drift_stats = {
        axis: residual_diagnostics(values) for axis, values in best["drift_residuals"].items()
    }
    # Normalize the drifting-residual summary naming to be explicit that the
    # values are in nanometres rather than a generic unit.
    return JointCalibrationResult(
        method=method,
        tau_hat_s=np.asarray(best["tau"], dtype=float),
        tau_frame_hat_s=float(best["tau_frame"]),
        tau_scanner_hat_s=float(best["tau_scanner"]),
        coupling_nm_per_K=np.asarray(best["coupling"], dtype=float),
        coupling_std_nm_per_K=None
        if coupling_std_best is None
        else np.asarray(coupling_std_best, dtype=float),
        active_sensor_indices=active_sensors,
        active_tau_indices=active_taus,
        estimated_axes=active_axes,
        convergence=best["convergence"],
        per_start=per_start,
        temperature_residuals_C=np.asarray(best["temperature_residuals_C"], dtype=float),
        drift_residuals_nm={axis: np.asarray(v, dtype=float) for axis, v in best["drift_residuals"].items()},
        temperature_residual_statistics=residual_diagnostics(
            np.asarray(best["temperature_residuals_C"], dtype=float)
        ),
        drift_residual_statistics=drift_stats,
        runtime_s=runtime,
        success=bool(best["success"]),
        regularization={
            "lambda_d": cfg.lambda_d,
            "lambda_r": cfg.lambda_r,
            "scale_nm_per_K": cfg.regularization_scale_nm_per_K,
        },
        metadata={
            "method": method,
            "active_sensor_indices": list(active_sensors),
            "active_tau_indices": list(active_taus),
            "estimated_axes": list(active_axes),
            "parameterization": {
                "thermal": (
                    "four holder time constants plus frame and scanner time constants"
                    if (method != "sequential" and cfg.estimate_hidden_time_constants)
                    else "four holder time constants; hidden time constants fixed at nominal"
                ),
                "hidden_tau_frame_s": float(best.get("tau_frame", nominal_thermal.tau_frame_s))
                if method != "sequential"
                else float(nominal_thermal.tau_frame_s),
                "hidden_tau_scanner_s": float(best.get("tau_scanner", nominal_thermal.tau_scanner_s))
                if method != "sequential"
                else float(nominal_thermal.tau_scanner_s),
                "hidden_gains": {
                    "frame": nominal_thermal.frame_gain,
                    "scanner": nominal_thermal.scanner_gain,
                },
                "coupling": "rows for observed drift axes only; unobserved rows are NaN",
            },
            "identifiability_decision": (
                "Hidden gains are fixed to nominal to remove the gain-coupling scaling "
                "degeneracy. Hidden time constants are estimated jointly when drift "
                "observations are available and the local FIM supports them. This is a "
                "chosen identifiable parameterization, not a claim that hidden parameters "
                "are known for a real instrument."
            ),
            "regularization_note": (
                "Weak Gaussian prior on coupling coefficients toward the nominal B. "
                "The regularization residual is included in the variable-projection objective."
            ),
            "nominal_thermal_config": nominal_thermal,
            "b_prior": b_prior.tolist(),
        },
    )


def _drift_residuals_at(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    feature_trajectories: Mapping[str, FeatureTrajectory],
    coupling: np.ndarray,
    active_axes: Sequence[str],
) -> dict[str, np.ndarray]:
    drift_obs = [
        observation.drift for observation in observations if observation.drift is not None
    ]
    drift_names = [
        protocol_name
        for protocol_name, observation in zip(protocol_names, observations)
        if observation.drift is not None
    ]
    assembled = _assemble_design_and_response(
        drift_obs,
        drift_names,
        feature_trajectories,
        config=CouplingIdentificationConfig(method="wls"),
    )
    residuals: dict[str, np.ndarray] = {}
    for axis in active_axes:
        axis_index = ("x", "y", "z").index(axis)
        if not assembled["design_rows"][axis]:
            residuals[axis] = np.array([], dtype=float)
            continue
        design = np.vstack(assembled["design_rows"][axis])
        response = np.concatenate(assembled["response_rows"][axis])
        residuals[axis] = response - design @ coupling[axis_index, :5]
    return residuals


__all__ = [
    "JointCalibrationConfig",
    "JointCalibrationResult",
    "calibrate_jointly",
]
