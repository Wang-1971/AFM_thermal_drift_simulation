"""Thermal parameter identification from holder temperature measurements.

Only the four sample-holder time constants are estimated from holder sensor
data.  In the Phase 1 topology the frame and scanner states do not feed back
into the holder dynamics, so their time constants and thermal gains cannot be
identified from holder temperature measurements alone.  The estimator here is
therefore deliberately restricted to the identifiable holder subset; hidden
parameters are fixed at documented nominal values and their limitation is
reported explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .observation_model import TemperatureObservation
from .state_space import simulate_holder_state_space
from .thermal_model import ThermalConfig


@dataclass(frozen=True)
class ThermalIdentificationConfig:
    """Bounds, initial guesses, and optimizer settings for holder-tau fitting."""

    start_factors: tuple[float, ...] = (0.7, 1.0, 1.4)
    tau_bounds_factor: tuple[float, float] = (0.1, 10.0)
    max_nfev: int = 200
    ftol: float = 1.0e-10
    xtol: float = 1.0e-10
    gtol: float = 1.0e-10
    estimate_sensor_biases: bool = False
    bias_bounds_C: tuple[float, float] = (-5.0, 5.0)
    noise_floor_C: float = 1.0e-6
    raise_on_all_failures: bool = False

    def __post_init__(self) -> None:
        if len(self.start_factors) == 0:
            raise ValueError("start_factors must be non-empty")
        if any(not np.isfinite(v) or v <= 0.0 for v in self.start_factors):
            raise ValueError("start_factors must be finite and positive")
        low, high = self.tau_bounds_factor
        if low <= 0.0 or high <= low:
            raise ValueError("tau_bounds_factor must satisfy 0 < low < high")
        if self.max_nfev < 1:
            raise ValueError("max_nfev must be >= 1")
        if self.noise_floor_C <= 0.0:
            raise ValueError("noise_floor_C must be positive")
        for name in ("ftol", "xtol", "gtol"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass
class ThermalIdentificationResult:
    """Estimated thermal parameters and optimizer diagnostics."""

    tau_hat_s: np.ndarray
    tau_initial_s: np.ndarray
    tau_bounds_s: tuple[np.ndarray, np.ndarray]
    active_sensor_indices: tuple[int, ...]
    active_tau_indices: tuple[int, ...]
    estimate_sensor_biases: bool
    bias_hat_C: np.ndarray
    initial_guesses_s: list[list[float]]
    convergence: dict[str, Any]
    per_start: list[dict[str, Any]]
    residuals_C: np.ndarray
    residual_statistics: dict[str, Any]
    covariance_log_tau: np.ndarray | None
    parameter_standard_errors_log: np.ndarray | None
    confidence_interval_95_s: list[list[float] | None]
    runtime_s: float
    nominal_thermal_config: ThermalConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.convergence.get("success", False))

    @property
    def fitted_thermal_config(self) -> ThermalConfig:
        return replace(
            self.nominal_thermal_config,
            tau_holder_s=tuple(float(v) for v in self.tau_hat_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_hat_s": self.tau_hat_s.tolist(),
            "tau_initial_s": self.tau_initial_s.tolist(),
            "tau_lower_bounds_s": self.tau_bounds_s[0].tolist(),
            "tau_upper_bounds_s": self.tau_bounds_s[1].tolist(),
            "active_sensor_indices": list(self.active_sensor_indices),
            "active_tau_indices": list(self.active_tau_indices),
            "estimate_sensor_biases": self.estimate_sensor_biases,
            "bias_hat_C": self.bias_hat_C.tolist(),
            "initial_guesses_s": self.initial_guesses_s,
            "convergence": self.convergence,
            "per_start": self.per_start,
            "residual_statistics": self.residual_statistics,
            "covariance_log_tau": None
            if self.covariance_log_tau is None
            else self.covariance_log_tau.tolist(),
            "parameter_standard_errors_log": None
            if self.parameter_standard_errors_log is None
            else self.parameter_standard_errors_log.tolist(),
            "confidence_interval_95_s": self.confidence_interval_95_s,
            "runtime_s": self.runtime_s,
            "nominal_hidden_tau_and_gain": {
                "tau_frame_s": self.nominal_thermal_config.tau_frame_s,
                "tau_scanner_s": self.nominal_thermal_config.tau_scanner_s,
                "frame_gain": self.nominal_thermal_config.frame_gain,
                "scanner_gain": self.nominal_thermal_config.scanner_gain,
            },
            "metadata": self.metadata,
        }


def residual_diagnostics(residuals_C: np.ndarray) -> dict[str, Any]:
    """Basic residual distribution and serial-correlation descriptors."""
    residuals = np.asarray(residuals_C, dtype=float).reshape(-1)
    finite = residuals[np.isfinite(residuals)]
    if finite.size == 0:
        return {
            "n": 0,
            "mean_C": None,
            "std_C": None,
            "rms_C": None,
            "median_C": None,
            "p05_C": None,
            "p95_C": None,
            "lag1_autocorrelation": None,
        }
    centered = finite - np.mean(finite)
    lag1 = None
    if centered.size > 2 and np.dot(centered, centered) > 0.0:
        lag1 = float(np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered))
    return {
        "n": int(finite.size),
        "mean_C": float(np.mean(finite)),
        "std_C": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "rms_C": float(np.sqrt(np.mean(finite**2))),
        "median_C": float(np.median(finite)),
        "p05_C": float(np.percentile(finite, 5.0)),
        "p95_C": float(np.percentile(finite, 95.0)),
        "lag1_autocorrelation": lag1,
    }


def _resolve_active_sensors(
    observations: Sequence[TemperatureObservation],
) -> tuple[int, ...]:
    union: set[int] = set()
    for observation in observations:
        union.update(int(i) for i in observation.sensor_indices)
    if not union:
        raise ValueError("No temperature sensors are available")
    return tuple(sorted(union))


def _predict_temperature(
    observation: TemperatureObservation,
    thermal_config: ThermalConfig,
    program: Any,
    *,
    tau_holder_s: np.ndarray,
    biases_C: np.ndarray,
) -> np.ndarray:
    taus = np.asarray(tau_holder_s, dtype=float)
    x4 = simulate_holder_state_space(program, replace(
        thermal_config, tau_holder_s=tuple(float(v) for v in taus)
    ), output_times_s=observation.time_s)
    sensor_indices = observation.sensor_indices
    return x4[:, list(sensor_indices)] + float(thermal_config.ambient_temperature_C) + biases_C[None, :]


def _residual_vector(
    parameter_vector: np.ndarray,
    *,
    observations: Sequence[TemperatureObservation],
    programs: Mapping[str, Any],
    protocol_names: Sequence[str],
    nominal_thermal: ThermalConfig,
    active_tau_indices: Sequence[int],
    active_sensor_indices: Sequence[int],
    estimate_biases: bool,
    noise_floor_C: float,
    bias_bounds_C: tuple[float, float],
) -> np.ndarray:
    n_active = len(active_tau_indices)
    n_sensors = len(active_sensor_indices)
    tau = np.asarray(nominal_thermal.tau_holder_s, dtype=float).copy()
    tau[list(active_tau_indices)] = np.exp(parameter_vector[:n_active])
    if estimate_biases:
        biases = parameter_vector[n_active : n_active + n_sensors]
    else:
        biases = np.full(n_sensors, np.nan)  # replaced per observation below
    pieces: list[np.ndarray] = []
    for protocol_name, observation in zip(protocol_names, observations):
        if estimate_biases:
            mapping = {
                sensor: float(bias)
                for sensor, bias in zip(active_sensor_indices, biases)
            }
            bias_values = np.asarray(
                [mapping[int(sensor)] for sensor in observation.sensor_indices],
                dtype=float,
            )
        else:
            bias_values = observation.bias_C
        prediction = _predict_temperature(
            observation,
            nominal_thermal,
            programs[protocol_name],
            tau_holder_s=tau,
            biases_C=bias_values,
        )
        sigma = np.maximum(observation.sigma_C, noise_floor_C)
        residual = (observation.values_C - prediction) / sigma
        pieces.append(residual[observation.mask])
    if not pieces:
        raise ValueError("No temperature observations were supplied")
    return np.concatenate([piece.reshape(-1) for piece in pieces])


def _temperature_residuals_C(
    parameter_vector: np.ndarray,
    *,
    observations: Sequence[TemperatureObservation],
    programs: Mapping[str, Any],
    protocol_names: Sequence[str],
    nominal_thermal: ThermalConfig,
    active_tau_indices: Sequence[int],
    active_sensor_indices: Sequence[int],
    estimate_biases: bool,
) -> np.ndarray:
    """Unnormalized measured-minus-predicted temperature residuals in degrees C."""
    n_active = len(active_tau_indices)
    tau = np.asarray(nominal_thermal.tau_holder_s, dtype=float).copy()
    tau[list(active_tau_indices)] = np.exp(parameter_vector[:n_active])
    if estimate_biases:
        mapping = {
            sensor: float(bias)
            for sensor, bias in zip(
                active_sensor_indices, parameter_vector[n_active : n_active + len(active_sensor_indices)]
            )
        }
    pieces: list[np.ndarray] = []
    for protocol_name, observation in zip(protocol_names, observations):
        if estimate_biases:
            biases = np.asarray(
                [mapping[int(sensor)] for sensor in observation.sensor_indices],
                dtype=float,
            )
        else:
            biases = observation.bias_C
        prediction = _predict_temperature(
            observation,
            nominal_thermal,
            programs[protocol_name],
            tau_holder_s=tau,
            biases_C=biases,
        )
        residual = observation.values_C - prediction
        pieces.append(residual[observation.mask])
    if not pieces:
        return np.array([], dtype=float)
    return np.concatenate([piece.reshape(-1) for piece in pieces])


def identify_holder_time_constants(
    observations: Sequence[TemperatureObservation],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    nominal_thermal: ThermalConfig,
    *,
    config: ThermalIdentificationConfig | None = None,
) -> ThermalIdentificationResult:
    """Estimate holder time constants with constrained nonlinear least squares.

    Parameters
    ----------
    observations:
        One or more temperature observations (one per protocol).  Each has its
        own timestamp grid and may expose a different sensor subset.
    protocol_names:
        Protocol names aligned one-to-one with ``observations``.
    programs:
        Protocol objects keyed by name.  Stage temperature is known input.
    nominal_thermal:
        Nominal configuration.  Hidden frame/scanner time constants and gains
        are held fixed; only holder time constants are varied.
    """
    cfg = config or ThermalIdentificationConfig()
    observations = list(observations)
    protocol_names = list(protocol_names)
    if len(observations) == 0:
        raise ValueError("At least one temperature observation is required")
    if len(observations) != len(protocol_names):
        raise ValueError("observations and protocol_names must have equal length")
    missing_protocols = [name for name in protocol_names if name not in programs]
    if missing_protocols:
        raise ValueError(f"Unknown protocols: {missing_protocols}")
    active_sensors = _resolve_active_sensors(observations)
    # A holder time constant is only varied when its own sensor is observed.
    active_taus = active_sensors
    n_taus = len(active_taus)
    nominal_taus = np.asarray(nominal_thermal.tau_holder_s, dtype=float)
    low_factor, high_factor = cfg.tau_bounds_factor
    lower_taus = nominal_taus * low_factor
    upper_taus = nominal_taus * high_factor
    bounds = [np.log(lower_taus[list(active_taus)]), np.log(upper_taus[list(active_taus)])]
    if cfg.estimate_sensor_biases:
        bias_low, bias_high = cfg.bias_bounds_C
        bounds[0] = np.concatenate([bounds[0], np.full(len(active_sensors), bias_low)])
        bounds[1] = np.concatenate([bounds[1], np.full(len(active_sensors), bias_high)])

    initial_guesses: list[np.ndarray] = []
    for factor in cfg.start_factors:
        guess = nominal_taus.copy()
        guess[list(active_taus)] = np.clip(
            nominal_taus[list(active_taus)] * factor,
            lower_taus[list(active_taus)] * 1.0000001,
            upper_taus[list(active_taus)] * 0.9999999,
        )
        vector = np.log(guess[list(active_taus)])
        if cfg.estimate_sensor_biases:
            vector = np.concatenate(
                [vector, np.zeros(len(active_sensors)) if len(initial_guesses) == 0
                 else initial_guesses[-1][n_taus:]]
            )
        initial_guesses.append(vector)

    start_results: list[dict[str, Any]] = []
    best_result = None
    import time

    start_time = time.perf_counter()
    for index, vector in enumerate(initial_guesses):
        trial_start = time.perf_counter()
        try:
            result = least_squares(
                lambda x: _residual_vector(
                    x,
                    observations=observations,
                    programs=programs,
                    protocol_names=protocol_names,
                    nominal_thermal=nominal_thermal,
                    active_tau_indices=active_taus,
                    active_sensor_indices=active_sensors,
                    estimate_biases=cfg.estimate_sensor_biases,
                    noise_floor_C=cfg.noise_floor_C,
                    bias_bounds_C=cfg.bias_bounds_C,
                ),
                vector,
                bounds=(bounds[0], bounds[1]),
                method="trf",
                max_nfev=cfg.max_nfev,
                ftol=cfg.ftol,
                xtol=cfg.xtol,
                gtol=cfg.gtol,
            )
            record = {
                "start_index": index,
                "success": bool(result.success),
                "status": int(result.status),
                "message": str(result.message),
                "cost": float(result.cost),
                "nfev": int(result.nfev),
                "njev": int(result.njev) if result.njev is not None else None,
                "optimality": float(result.optimality),
                "initial_guess_s": np.exp(vector[:n_taus]).tolist(),
                "estimated_s": np.exp(result.x[:n_taus]).tolist(),
                "runtime_s": float(time.perf_counter() - trial_start),
                "error": None,
            }
            if result.success and (best_result is None or result.cost < best_result.cost):
                best_result = result
            start_results.append(record)
        except Exception as exc:  # noqa: BLE001 - optimizer failures are recorded
            record = {
                "start_index": index,
                "success": False,
                "status": -1,
                "message": "Optimizer raised an exception",
                "cost": np.inf,
                "nfev": 0,
                "njev": None,
                "optimality": None,
                "initial_guess_s": np.exp(vector[:n_taus]).tolist(),
                "estimated_s": None,
                "runtime_s": float(time.perf_counter() - trial_start),
                "error": f"{type(exc).__name__}: {exc}",
            }
            start_results.append(record)

    runtime = time.perf_counter() - start_time
    if best_result is None:
        if cfg.raise_on_all_failures:
            raise RuntimeError("All thermal-parameter optimization starts failed")
        # Return a clearly marked failed result instead of fabricating an
        # estimate.  The nominal initial guess is retained only as a fallback.
        fallback_tau = nominal_taus.copy()
        fallback_bias = (
            np.zeros(len(active_sensors)) if cfg.estimate_sensor_biases
            else np.zeros(len(active_sensors))
        )
        return ThermalIdentificationResult(
            tau_hat_s=fallback_tau,
            tau_initial_s=nominal_taus.copy(),
            tau_bounds_s=(lower_taus, upper_taus),
            active_sensor_indices=active_sensors,
            active_tau_indices=active_taus,
            estimate_sensor_biases=cfg.estimate_sensor_biases,
            bias_hat_C=fallback_bias,
            initial_guesses_s=[np.exp(v[:n_taus]).tolist() for v in initial_guesses],
            convergence={
                "success": False,
                "message": "All multi-start optimizations failed; no estimate was accepted.",
                "n_starts": len(initial_guesses),
            },
            per_start=start_results,
            residuals_C=np.array([], dtype=float),
            residual_statistics={"n": 0, "reason": "optimizer failure; no accepted residual vector"},
            covariance_log_tau=None,
            parameter_standard_errors_log=None,
            confidence_interval_95_s=[None] * 4,
            runtime_s=runtime,
            nominal_thermal_config=nominal_thermal,
            metadata={"note": "failed calibration; fallback values are nominal, not estimates"},
        )

    x_hat = best_result.x
    tau_hat = nominal_taus.copy()
    tau_hat[list(active_taus)] = np.exp(x_hat[:n_taus])
    if cfg.estimate_sensor_biases:
        bias_hat = np.asarray(x_hat[n_taus:], dtype=float)
    else:
        bias_hat = np.zeros(len(active_sensors), dtype=float)
    residuals_C = _temperature_residuals_C(
        x_hat,
        observations=observations,
        programs=programs,
        protocol_names=protocol_names,
        nominal_thermal=nominal_thermal,
        active_tau_indices=active_taus,
        active_sensor_indices=active_sensors,
        estimate_biases=cfg.estimate_sensor_biases,
    ).reshape(-1)
    jacobian = np.asarray(best_result.jac, dtype=float)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    tol = np.finfo(float).eps * max(jacobian.shape) * (singular[0] if singular.size else 0.0)
    rank = int(np.sum(singular > tol))
    covariance = None
    standard_errors = None
    if rank == jacobian.shape[1]:
        covariance = np.linalg.inv(jacobian.T @ jacobian)
        standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    intervals: list[list[float] | None] = [[None, None] for _ in range(4)]
    if standard_errors is not None:
        for local_idx, global_idx in enumerate(active_taus):
            low = float(np.exp(x_hat[local_idx] - 1.96 * standard_errors[local_idx]))
            high = float(np.exp(x_hat[local_idx] + 1.96 * standard_errors[local_idx]))
            intervals[global_idx] = [low, high]

    return ThermalIdentificationResult(
        tau_hat_s=tau_hat,
        tau_initial_s=nominal_taus.copy(),
        tau_bounds_s=(lower_taus, upper_taus),
        active_sensor_indices=active_sensors,
        active_tau_indices=active_taus,
        estimate_sensor_biases=cfg.estimate_sensor_biases,
        bias_hat_C=bias_hat,
        initial_guesses_s=[np.exp(v[:n_taus]).tolist() for v in initial_guesses],
        convergence={
            "success": bool(best_result.success),
            "status": int(best_result.status),
            "message": str(best_result.message),
            "cost": float(best_result.cost),
            "nfev": int(best_result.nfev),
            "optimality": float(best_result.optimality),
            "n_starts": len(initial_guesses),
            "successful_starts": int(sum(record["success"] for record in start_results)),
            "jacobian_rank": rank,
            "jacobian_singular_values": singular.tolist(),
        },
        per_start=start_results,
        residuals_C=residuals_C,
        residual_statistics=residual_diagnostics(residuals_C),
        covariance_log_tau=covariance,
        parameter_standard_errors_log=standard_errors,
        confidence_interval_95_s=intervals,
        runtime_s=runtime,
        nominal_thermal_config=nominal_thermal,
        metadata={
            "parameterization": "log(tau_holder_s)",
            "active_holder_parameter_indices": list(active_taus),
            "inactive_holder_time_constants": [
                i for i in range(4) if i not in active_taus
            ],
            "hidden_parameters_fixed": True,
            "hidden_limitation": (
                "Frame/scanner time constants and gains do not influence holder "
                "temperature outputs and cannot be identified from these data."
            ),
            "confidence_interval_note": (
                "Intervals use inverse of the full-rank weighted Jacobian and are "
                "local Gaussian approximations; they are not global identifiability proofs."
            ),
        },
    )


def hidden_state_holder_output_sensitivity(
    program: Any,
    nominal_thermal: ThermalConfig,
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    *,
    epsilon: float = 1.0e-5,
) -> dict[str, Any]:
    """Demonstrate zero holder-temperature sensitivity to hidden thermal parameters.

    The finite-difference Jacobian of holder outputs with respect to frame and
    scanner time constants and gains is evaluated.  It should be exactly zero
    in the Phase 1 topology, not merely small.
    """
    from .observation_model import temperature_prediction

    base = simulate_holder_state_space(
        program, nominal_thermal, output_times_s=program.time_grid()
    )
    # We need a ThermalResult-like trajectory for temperature_prediction.  A
    # direct evaluation is simpler and avoids constructing artificial results.
    from .state_space import simulate_thermal_state_space

    baseline_result = simulate_thermal_state_space(program, nominal_thermal)
    baseline = temperature_prediction(
        baseline_result,
        program.time_grid(),
        sensor_indices=sensor_indices,
    )
    perturbations: dict[str, float] = {}
    for name in ("tau_frame_s", "tau_scanner_s", "frame_gain", "scanner_gain"):
        value = getattr(nominal_thermal, name)
        delta = epsilon * max(abs(value), 1.0)
        if name in {"frame_gain", "scanner_gain"}:
            delta = epsilon
        plus = replace(nominal_thermal, **{name: value + delta})
        minus = replace(nominal_thermal, **{name: value - delta})
        plus_result = simulate_thermal_state_space(program, plus)
        minus_result = simulate_thermal_state_space(program, minus)
        plus_output = temperature_prediction(
            plus_result, program.time_grid(), sensor_indices=sensor_indices
        )
        minus_output = temperature_prediction(
            minus_result, program.time_grid(), sensor_indices=sensor_indices
        )
        derivative = (plus_output - minus_output) / (2.0 * delta)
        perturbations[name] = float(np.max(np.abs(derivative)))
    return {
        "max_abs_holder_output_derivative_C_per_parameter": perturbations,
        "all_zero_within_1e-12": all(value <= 1.0e-12 for value in perturbations.values()),
        "interpretation": (
            "Numerically zero derivative confirms that hidden frame/scanner "
            "parameters are structurally absent from holder temperature outputs."
        ),
    }


__all__ = [
    "ThermalIdentificationConfig",
    "ThermalIdentificationResult",
    "identify_holder_time_constants",
    "hidden_state_holder_output_sensitivity",
    "residual_diagnostics",
]
