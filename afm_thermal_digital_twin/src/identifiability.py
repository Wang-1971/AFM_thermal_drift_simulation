"""Structural and practical parameter identifiability analysis.

Structural identifiability asks whether parameters are uniquely recoverable
from ideal noise-free observations.  Practical identifiability asks whether
they can be estimated with useful precision from finite, noisy data.  They are
analysed separately here.

The local diagnostic is the normalized sensitivity matrix

    J_ij = (1 / sigma_i) * d y_i / d u_j

where ``u`` is a dimensionless parameter coordinate.  The Fisher information
matrix is ``F = J^T R^{-1} J = J^T J`` after output normalization.  A singular
FIM is never inverted; no finite confidence interval is reported for a
rank-deficient problem.  Finite-difference sensitivities are used for thermal
parameters, while coupling and sensor-bias columns are evaluated analytically
from the linear observation operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .coupling_identification import (
    FEATURE_NAMES,
    CouplingIdentificationConfig,
    FeatureTrajectory,
    _assemble_design_and_response,
    feature_trajectory_from_thermal,
)
from .drift_model import AXIS_NAMES, DriftModelConfig, compute_drift
from .joint_calibration import (
    JointCalibrationConfig,
    _build_feature_trajectories,
    _conditional_coupling,
    _joint_residual_vector,
    _prepare_temperature_residuals,
    _thermal_bounds,
    _thermal_from_log_vector,
)
from .observation_model import ObservationDataset
from .state_space import simulate_thermal_state_space
from .thermal_model import ThermalConfig

PARAMETER_KINDS: tuple[str, ...] = (
    "log_tau_holder",
    "log_tau_frame",
    "log_tau_scanner",
    "logit_frame_gain",
    "logit_scanner_gain",
    "coupling",
    "sensor_bias",
)


@dataclass(frozen=True)
class IdentifiabilityConfig:
    """Finite-difference, rank, and classification thresholds."""

    finite_difference_step: float = 1.0e-5
    rank_tolerance: float = 1.0e-10
    null_coherence_threshold: float = 1.0e-6
    weak_relative_std_threshold: float = 0.25
    include_temperature: bool = True
    include_drift: bool = True
    zero_column_tolerance: float = 1.0e-12
    analysis_type: str = "practical"

    def __post_init__(self) -> None:
        if self.finite_difference_step <= 0.0:
            raise ValueError("finite_difference_step must be positive")
        if self.rank_tolerance <= 0.0:
            raise ValueError("rank_tolerance must be positive")
        if self.analysis_type not in {"structural", "practical"}:
            raise ValueError("analysis_type must be 'structural' or 'practical'")


@dataclass
class Parameterization:
    """A local parameterization and its map to physical model parameters."""

    names: tuple[str, ...]
    kinds: tuple[str, ...]
    targets: tuple[Any, ...]
    u_nominal: np.ndarray
    coupling_scale_nm_per_K: float
    bias_scale_C: float
    base_thermal_config: ThermalConfig
    base_coupling_nm_per_K: np.ndarray
    base_sensor_bias_C: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.u_nominal = np.asarray(self.u_nominal, dtype=float)
        self.base_coupling_nm_per_K = np.asarray(self.base_coupling_nm_per_K, dtype=float)
        self.base_sensor_bias_C = np.asarray(self.base_sensor_bias_C, dtype=float)
        if len(self.names) != len(self.kinds) or len(self.names) != len(self.targets):
            raise ValueError("names, kinds, and targets must have equal length")
        if self.u_nominal.shape != (len(self.names),):
            raise ValueError("u_nominal must have one entry per parameter")
        if self.base_coupling_nm_per_K.shape != (3, 5):
            raise ValueError("base_coupling_nm_per_K must have shape (3, 5)")
        if self.base_sensor_bias_C.shape != (4,):
            raise ValueError("base_sensor_bias_C must have shape (4,)")

    @property
    def n_parameters(self) -> int:
        return len(self.names)

    def physical(
        self, u: np.ndarray
    ) -> tuple[ThermalConfig, np.ndarray, np.ndarray]:
        """Map optimization coordinates to thermal config, coupling, and biases."""
        coordinates = np.asarray(u, dtype=float)
        if coordinates.shape != (self.n_parameters,):
            raise ValueError("u has the wrong length")
        if np.any(~np.isfinite(coordinates)):
            raise ValueError("u must contain only finite values")
        taus = np.asarray(self.base_thermal_config.tau_holder_s, dtype=float).copy()
        tau_frame = float(self.base_thermal_config.tau_frame_s)
        tau_scanner = float(self.base_thermal_config.tau_scanner_s)
        frame_gain = float(self.base_thermal_config.frame_gain)
        scanner_gain = float(self.base_thermal_config.scanner_gain)
        coupling = self.base_coupling_nm_per_K.copy()
        biases = self.base_sensor_bias_C.copy()
        for index, (kind, target) in enumerate(zip(self.kinds, self.targets)):
            value = float(coordinates[index])
            if kind == "log_tau_holder":
                taus[int(target)] = np.exp(value)
            elif kind == "log_tau_frame":
                tau_frame = np.exp(value)
            elif kind == "log_tau_scanner":
                tau_scanner = np.exp(value)
            elif kind == "logit_frame_gain":
                frame_gain = 1.0 / (1.0 + np.exp(-value))
            elif kind == "logit_scanner_gain":
                scanner_gain = 1.0 / (1.0 + np.exp(-value))
            elif kind == "coupling":
                axis, feature = target
                coupling[int(axis), int(feature)] = value * self.coupling_scale_nm_per_K
            elif kind == "sensor_bias":
                biases[int(target)] = value * self.bias_scale_C
            else:
                raise ValueError(f"Unsupported parameter kind: {kind}")
        thermal = ThermalConfig(
            tau_holder_s=tuple(float(v) for v in taus),
            tau_frame_s=float(tau_frame),
            tau_scanner_s=float(tau_scanner),
            frame_gain=float(frame_gain),
            scanner_gain=float(scanner_gain),
            ambient_temperature_C=self.base_thermal_config.ambient_temperature_C,
        )
        return thermal, coupling, biases

    def physical_parameters(self, u: np.ndarray | None = None) -> dict[str, Any]:
        coordinates = self.u_nominal if u is None else np.asarray(u, dtype=float)
        thermal, coupling, biases = self.physical(coordinates)
        result: dict[str, Any] = {
            "tau_holder_s": list(thermal.tau_holder_s),
            "tau_frame_s": thermal.tau_frame_s,
            "tau_scanner_s": thermal.tau_scanner_s,
            "frame_gain": thermal.frame_gain,
            "scanner_gain": thermal.scanner_gain,
            "coupling_matrix_nm_per_K": coupling,
            "sensor_bias_C": biases,
        }
        return result

    def parameter_physical_value(self, index: int, u: np.ndarray | None = None) -> float:
        coordinates = self.u_nominal if u is None else np.asarray(u, dtype=float)
        kind = self.kinds[index]
        target = self.targets[index]
        value = float(coordinates[index])
        if kind.startswith("log_tau"):
            return float(np.exp(value))
        if kind.startswith("logit_"):
            return float(1.0 / (1.0 + np.exp(-value)))
        if kind == "coupling":
            return float(value * self.coupling_scale_nm_per_K)
        if kind == "sensor_bias":
            return float(value * self.bias_scale_C)
        raise ValueError(f"Unsupported parameter kind: {kind}")


def _logit(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("A thermal gain must lie strictly inside (0, 1) for logit parameterization")
    return float(np.log(value / (1.0 - value)))


def build_parameterization(
    thermal_config: ThermalConfig,
    coupling_nm_per_K: np.ndarray,
    sensor_bias_C: Sequence[float] | None = None,
    *,
    active_sensor_indices: Sequence[int] = (0, 1, 2, 3),
    active_axes: Sequence[str] = AXIS_NAMES,
    include_hidden_taus: bool = False,
    include_hidden_gains: bool = False,
    include_coupling: bool = True,
    include_sensor_biases: bool = False,
    coupling_scale_nm_per_K: float | None = None,
    bias_scale_C: float = 0.1,
) -> Parameterization:
    """Build a structural or identifiable parameterization."""
    sensors = tuple(int(i) for i in active_sensor_indices)
    axes = tuple(str(a).lower() for a in active_axes)
    if len(set(sensors)) != len(sensors) or any(i < 0 or i > 3 for i in sensors):
        raise ValueError("active_sensor_indices must be unique values in 0..3")
    if len(set(axes)) != len(axes) or any(a not in AXIS_NAMES for a in axes):
        raise ValueError("active_axes contains an unknown axis")
    coupling = np.asarray(coupling_nm_per_K, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("coupling_nm_per_K must have shape (3, 5)")
    biases = (
        np.zeros(4, dtype=float)
        if sensor_bias_C is None
        else np.asarray(sensor_bias_C, dtype=float)
    )
    if biases.shape != (4,):
        raise ValueError("sensor_bias_C must have four entries")
    if coupling_scale_nm_per_K is None:
        selected = []
        for axis in axes:
            selected.append(coupling[AXIS_NAMES.index(axis), :])
        flat = np.concatenate(selected) if selected else np.array([1.0])
        rms = float(np.sqrt(np.mean(flat**2))) if flat.size else 1.0
        coupling_scale = float(rms if rms > 1.0e-12 else 1.0)
    else:
        coupling_scale = float(coupling_scale_nm_per_K)
        if not np.isfinite(coupling_scale) or coupling_scale <= 0.0:
            raise ValueError("coupling_scale_nm_per_K must be finite and positive")
    if not np.isfinite(bias_scale_C) or bias_scale_C <= 0.0:
        raise ValueError("bias_scale_C must be finite and positive")

    names: list[str] = []
    kinds: list[str] = []
    targets: list[Any] = []
    u_values: list[float] = []
    taus = np.asarray(thermal_config.tau_holder_s, dtype=float)
    for sensor in sensors:
        names.append(f"log_tau_holder_{sensor + 1}")
        kinds.append("log_tau_holder")
        targets.append(sensor)
        u_values.append(float(np.log(taus[sensor])))
    if include_hidden_taus:
        names.extend(["log_tau_frame", "log_tau_scanner"])
        kinds.extend(["log_tau_frame", "log_tau_scanner"])
        targets.extend([None, None])
        u_values.extend(
            [
                float(np.log(thermal_config.tau_frame_s)),
                float(np.log(thermal_config.tau_scanner_s)),
            ]
        )
    if include_hidden_gains:
        names.extend(["logit_frame_gain", "logit_scanner_gain"])
        kinds.extend(["logit_frame_gain", "logit_scanner_gain"])
        targets.extend([None, None])
        u_values.extend(
            [_logit(thermal_config.frame_gain), _logit(thermal_config.scanner_gain)]
        )
    if include_coupling:
        for axis in axes:
            axis_idx = AXIS_NAMES.index(axis)
            for feature_idx, feature_name in enumerate(FEATURE_NAMES):
                names.append(f"B_{axis}_{feature_name}")
                kinds.append("coupling")
                targets.append((axis_idx, feature_idx))
                u_values.append(float(coupling[axis_idx, feature_idx] / coupling_scale))
    if include_sensor_biases:
        for sensor in sensors:
            names.append(f"bias_sensor_{sensor + 1}")
            kinds.append("sensor_bias")
            targets.append(sensor)
            u_values.append(float(biases[sensor] / bias_scale_C))
    return Parameterization(
        names=tuple(names),
        kinds=tuple(kinds),
        targets=tuple(targets),
        u_nominal=np.asarray(u_values, dtype=float),
        coupling_scale_nm_per_K=coupling_scale,
        bias_scale_C=float(bias_scale_C),
        base_thermal_config=thermal_config,
        base_coupling_nm_per_K=coupling,
        base_sensor_bias_C=biases,
        metadata={
            "active_sensor_indices": list(sensors),
            "active_axes": list(axes),
            "include_hidden_taus": include_hidden_taus,
            "include_hidden_gains": include_hidden_gains,
            "include_coupling": include_coupling,
            "include_sensor_biases": include_sensor_biases,
        },
    )


def build_structural_parameterization(
    thermal_config: ThermalConfig,
    coupling_nm_per_K: np.ndarray,
    sensor_bias_C: Sequence[float] | None = None,
    *,
    include_coupling: bool = True,
    include_sensor_biases: bool = True,
    active_sensor_indices: Sequence[int] = (0, 1, 2, 3),
    active_axes: Sequence[str] = AXIS_NAMES,
) -> Parameterization:
    return build_parameterization(
        thermal_config,
        coupling_nm_per_K,
        sensor_bias_C,
        active_sensor_indices=active_sensor_indices,
        active_axes=active_axes,
        include_hidden_taus=True,
        include_hidden_gains=True,
        include_coupling=include_coupling,
        include_sensor_biases=include_sensor_biases,
    )


def build_practical_parameterization(
    thermal_config: ThermalConfig,
    coupling_nm_per_K: np.ndarray,
    sensor_bias_C: Sequence[float] | None = None,
    *,
    active_sensor_indices: Sequence[int] = (0, 1, 2, 3),
    active_axes: Sequence[str] = AXIS_NAMES,
) -> Parameterization:
    return build_parameterization(
        thermal_config,
        coupling_nm_per_K,
        sensor_bias_C,
        active_sensor_indices=active_sensor_indices,
        active_axes=active_axes,
        include_hidden_taus=False,
        include_hidden_gains=False,
        include_coupling=True,
        include_sensor_biases=False,
    )


# ---------------------------------------------------------------------------
# Normalized prediction system and Fisher information
# ---------------------------------------------------------------------------
@dataclass
class PredictionSystem:
    """Normalized model-output vector and the linear blocks needed for derivatives."""

    predicted: np.ndarray
    observed: np.ndarray
    temperature_sensor_for_row: np.ndarray
    temperature_sigma_for_row: np.ndarray
    drift_blocks: dict[str, dict[str, Any]]
    n_temperature_rows: int
    n_drift_rows: int

    @property
    def residual(self) -> np.ndarray:
        return self.observed - self.predicted


def _protocol_grid_for_observations(
    program: Any, observation: ObservationDataset
) -> np.ndarray:
    parts = [np.asarray(program.time_grid(), dtype=float)]
    if observation.temperature is not None:
        parts.append(np.asarray(observation.temperature.time_s, dtype=float))
    if observation.drift is not None:
        parts.append(np.asarray(observation.drift.time_s, dtype=float))
        if observation.drift.frame_start_time_s is not None:
            parts.append(np.asarray(observation.drift.frame_start_time_s, dtype=float))
        if observation.drift.frame_end_time_s is not None:
            parts.append(np.asarray(observation.drift.frame_end_time_s, dtype=float))
    return np.unique(np.concatenate(parts))


def build_prediction_system(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    thermal_config: ThermalConfig,
    coupling_nm_per_K: np.ndarray,
    sensor_bias_C: Sequence[float],
    *,
    include_temperature: bool = True,
    include_drift: bool = True,
) -> PredictionSystem:
    """Construct the normalized predicted/observed output vector.

    Temperature rows are flattened by observation sensor order.  Drift rows are
    grouped by axis after temperature rows.  Coupling and sensor-bias
    sensitivities can then be inserted analytically.  This function evaluates a
    known forward simulation; it is not a state observer.
    """
    observations = list(observations)
    protocol_names = list(protocol_names)
    if len(observations) != len(protocol_names):
        raise ValueError("observations and protocol_names must have equal length")
    coupling = np.asarray(coupling_nm_per_K, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("coupling_nm_per_K must have shape (3, 5)")
    biases = np.asarray(sensor_bias_C, dtype=float)
    if biases.shape != (4,):
        raise ValueError("sensor_bias_C must have four entries")
    simulate: dict[str, Any] = {}
    features: dict[str, FeatureTrajectory] = {}
    for protocol_name, observation in zip(protocol_names, observations):
        grid = _protocol_grid_for_observations(programs[protocol_name], observation)
        sim = simulate_thermal_state_space(
            programs[protocol_name], thermal_config, output_times_s=grid
        )
        simulate[protocol_name] = sim
        features[protocol_name] = feature_trajectory_from_thermal(sim)

    predicted_parts: list[np.ndarray] = []
    observed_parts: list[np.ndarray] = []
    temp_sensor_rows: list[np.ndarray] = []
    temp_sigma_rows: list[np.ndarray] = []
    if include_temperature:
        for protocol_name, observation in zip(protocol_names, observations):
            temp = observation.temperature
            if temp is None:
                continue
            sim = simulate[protocol_name]
            idx = np.searchsorted(sim.time_s, temp.time_s)
            if np.any(idx >= sim.time_s.size) or np.any(
                ~np.isclose(sim.time_s[idx], temp.time_s, rtol=0.0, atol=1.0e-9)
            ):
                raise RuntimeError("Temperature observation time was not retained in simulation")
            states = sim.temperatures_C[idx]
            sensor_indices = np.asarray(temp.sensor_indices, dtype=int)
            pred = states[:, sensor_indices] + biases[sensor_indices][None, :]
            sigma = np.maximum(np.asarray(temp.sigma_C, dtype=float), 1.0e-12)
            mask = np.asarray(temp.mask, dtype=bool)
            pred_norm = pred / sigma
            obs_norm = np.asarray(temp.values_C, dtype=float) / sigma
            predicted_parts.append(pred_norm[mask])
            observed_parts.append(obs_norm[mask])
            sensor_matrix = np.broadcast_to(sensor_indices[None, :], mask.shape)
            sigma_matrix = np.asarray(temp.sigma_C, dtype=float)
            temp_sensor_rows.append(sensor_matrix[mask])
            temp_sigma_rows.append(sigma_matrix[mask])
    n_temperature_rows_before_drift = int(
        sum(part.size for part in predicted_parts if part.size)
    )
    if include_drift:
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
        if drift_observations:
            assembled = _assemble_design_and_response(
                drift_observations,
                drift_names,
                features,
                config=CouplingIdentificationConfig(method="wls"),
            )
            drift_blocks: dict[str, dict[str, Any]] = {}
            running = int(sum(part.size for part in predicted_parts))
            for axis in AXIS_NAMES:
                if not assembled["design_rows"][axis]:
                    continue
                design = np.vstack(assembled["design_rows"][axis])
                response = np.concatenate(assembled["response_rows"][axis])
                weights = np.concatenate(assembled["weight_rows"][axis])
                axis_index = AXIS_NAMES.index(axis)
                predicted = weights * (design @ coupling[axis_index, :5])
                observed = weights * response
                start = running
                running += predicted.size
                predicted_parts.append(predicted)
                observed_parts.append(observed)
                drift_blocks[axis] = {
                    "start": start,
                    "stop": running,
                    "design": design,
                    "weights": weights,
                    "response": response,
                }
            n_drift_rows = running - int(
                sum(part.size for part in predicted_parts) - running
            )
        else:
            drift_blocks = {}
    else:
        drift_blocks = {}
    if not predicted_parts:
        raise ValueError("No observation rows are available for the selected outputs")
    predicted = np.concatenate([part.reshape(-1) for part in predicted_parts if part.size])
    observed = np.concatenate([part.reshape(-1) for part in observed_parts if part.size])
    if predicted.shape != observed.shape:
        raise RuntimeError("Predicted and observed vectors have inconsistent lengths")
    sensor_rows = (
        np.concatenate(temp_sensor_rows).reshape(-1)
        if temp_sensor_rows
        else np.array([], dtype=int)
    )
    sigma_rows = (
        np.concatenate(temp_sigma_rows).reshape(-1)
        if temp_sigma_rows
        else np.array([], dtype=float)
    )
    n_temperature_rows = int(sensor_rows.size)
    return PredictionSystem(
        predicted=predicted,
        observed=observed,
        temperature_sensor_for_row=sensor_rows,
        temperature_sigma_for_row=sigma_rows,
        drift_blocks=drift_blocks,
        n_temperature_rows=n_temperature_rows,
        n_drift_rows=int(predicted.size - n_temperature_rows_before_drift),
    )


def _parameter_step(step: float, value: float) -> float:
    return float(step * max(1.0, abs(float(value))))


def fisher_analysis(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    parameterization: Parameterization,
    *,
    config: IdentifiabilityConfig | None = None,
) -> "IdentifiabilityResult":
    """Compute the normalized sensitivity matrix and local Fisher information."""
    cfg = config or IdentifiabilityConfig()
    observations = list(observations)
    protocol_names = list(protocol_names)
    u0 = parameterization.u_nominal.copy()
    thermal0, coupling0, biases0 = parameterization.physical(u0)
    base_system = build_prediction_system(
        observations,
        protocol_names,
        programs,
        thermal0,
        coupling0,
        biases0,
        include_temperature=cfg.include_temperature,
        include_drift=cfg.include_drift,
    )
    n_parameters = parameterization.n_parameters
    jacobian = np.zeros((base_system.predicted.size, n_parameters), dtype=float)
    for index, (kind, target) in enumerate(zip(parameterization.kinds, parameterization.targets)):
        if kind == "coupling":
            axis, feature = target
            axis_name = AXIS_NAMES[int(axis)]
            block = base_system.drift_blocks.get(axis_name)
            if block is not None:
                rows = slice(block["start"], block["stop"])
                jacobian[rows, index] = (
                    block["weights"] * block["design"][:, int(feature)]
                ) * parameterization.coupling_scale_nm_per_K
        elif kind == "sensor_bias":
            sensor = int(target)
            mask = base_system.temperature_sensor_for_row == sensor
            if np.any(mask):
                # Temperature rows are the leading block of the output vector.
                rows = np.flatnonzero(mask)
                jacobian[rows, index] = (
                    parameterization.bias_scale_C
                    / base_system.temperature_sigma_for_row[mask]
                )
        elif kind in {
            "log_tau_holder", "log_tau_frame", "log_tau_scanner",
            "logit_frame_gain", "logit_scanner_gain",
        }:
            step = _parameter_step(cfg.finite_difference_step, u0[index])
            u_plus = u0.copy()
            u_minus = u0.copy()
            u_plus[index] += step
            u_minus[index] -= step
            thermal_plus, coupling_plus, biases_plus = parameterization.physical(u_plus)
            thermal_minus, coupling_minus, biases_minus = parameterization.physical(u_minus)
            plus = build_prediction_system(
                observations,
                protocol_names,
                programs,
                thermal_plus,
                coupling_plus,
                biases_plus,
                include_temperature=cfg.include_temperature,
                include_drift=cfg.include_drift,
            )
            minus = build_prediction_system(
                observations,
                protocol_names,
                programs,
                thermal_minus,
                coupling_minus,
                biases_minus,
                include_temperature=cfg.include_temperature,
                include_drift=cfg.include_drift,
            )
            jacobian[:, index] = (plus.predicted - minus.predicted) / (2.0 * step)
        else:
            raise ValueError(f"Unsupported parameter kind: {kind}")

    # Singular spectrum of J gives a numerically stable basis for rank and
    # covariance.  This is analysis at the nominal/fitted point only.
    U, singular, Vh = np.linalg.svd(jacobian, full_matrices=False)
    if singular.size:
        tolerance = cfg.rank_tolerance * max(jacobian.shape) * singular[0]
    else:
        tolerance = cfg.rank_tolerance
    rank = int(np.sum(singular > tolerance))
    fisher = jacobian.T @ jacobian
    singular_fisher = singular**2
    column_norms = np.linalg.norm(jacobian, axis=0)
    max_column = float(np.max(column_norms)) if column_norms.size else 0.0
    near_zero = column_norms <= max(cfg.zero_column_tolerance * max_column, 1.0e-15)

    null_coherence = np.zeros(n_parameters, dtype=float)
    rank_deficient = rank < n_parameters
    if rank_deficient:
        # Vh rows beyond rank span the local null space.
        null_basis = Vh[rank:, :]
        null_coherence = np.sum(null_basis**2, axis=0)

    covariance_u: np.ndarray | None = None
    standard_errors_u: np.ndarray | None = None
    correlations: list[list[float]] | None = None
    if not rank_deficient:
        # F = V diag(s^2) V^T, so the local covariance is V diag(1/s^2) V^T.
        covariance_u = (Vh.T / singular_fisher[None, :]) @ Vh
        covariance_u = 0.5 * (covariance_u + covariance_u.T)
        standard_errors_u = np.sqrt(np.maximum(np.diag(covariance_u), 0.0))
        scale = np.sqrt(np.maximum(np.diag(covariance_u), 1.0e-30))
        correlations = (covariance_u / np.outer(scale, scale)).tolist()

    # Physical parameter values and interval transformations.
    physical_values: list[float] = []
    confidence_intervals: list[list[float] | None] = []
    relative_std: list[float | None] = []
    if standard_errors_u is None:
        for index in range(n_parameters):
            physical_values.append(parameterization.parameter_physical_value(index, u0))
            confidence_intervals.append(None)
            relative_std.append(None)
    else:
        for index, (kind, target) in enumerate(zip(parameterization.kinds, parameterization.targets)):
            value_u = float(u0[index])
            std_u = float(standard_errors_u[index])
            value_physical = parameterization.parameter_physical_value(index, u0)
            physical_values.append(value_physical)
            if kind.startswith("log_tau"):
                low = float(np.exp(value_u - 1.96 * std_u))
                high = float(np.exp(value_u + 1.96 * std_u))
                confidence_intervals.append([low, high])
                rel = std_u  # log-parameter standard error is a relative error.
            elif kind.startswith("logit_"):
                low = float(1.0 / (1.0 + np.exp(-(value_u - 1.96 * std_u))))
                high = float(1.0 / (1.0 + np.exp(-(value_u + 1.96 * std_u))))
                confidence_intervals.append([low, high])
                gain = value_physical
                rel = std_u * gain * (1.0 - gain) / max(gain, 1.0e-12)
            elif kind == "coupling":
                physical_std = std_u * parameterization.coupling_scale_nm_per_K
                confidence_intervals.append(
                    [value_physical - 1.96 * physical_std, value_physical + 1.96 * physical_std]
                )
                denominator = max(
                    abs(value_physical), 0.1 * parameterization.coupling_scale_nm_per_K
                )
                rel = physical_std / denominator
            elif kind == "sensor_bias":
                physical_std = std_u * parameterization.bias_scale_C
                confidence_intervals.append(
                    [value_physical - 1.96 * physical_std, value_physical + 1.96 * physical_std]
                )
                rel = physical_std / max(abs(value_physical), 0.1 * parameterization.bias_scale_C)
            else:
                confidence_intervals.append(None)
                rel = None
            relative_std.append(rel)

    classifications: list[str] = []
    for index in range(n_parameters):
        if near_zero[index]:
            classifications.append("not_identifiable_from_available_observations")
        elif rank_deficient:
            if null_coherence[index] > cfg.null_coherence_threshold:
                class_name = (
                    "structurally_confounded"
                    if cfg.analysis_type == "structural"
                    else "not_identifiable_from_available_observations"
                )
                classifications.append(class_name)
            else:
                classifications.append("identifiable_under_tested_observation_conditions")
        else:
            rel = relative_std[index]
            if rel is not None and rel > cfg.weak_relative_std_threshold:
                classifications.append("weakly_identifiable")
            else:
                classifications.append("identifiable_under_tested_observation_conditions")

    condition_number = None
    if singular.size and singular[-1] > tolerance:
        condition_number = float(singular[0] / singular[-1])
    effective_condition = (
        float(singular[0] / singular[rank - 1])
        if rank > 0 and singular.size
        else None
    )
    information_rank = int(rank)
    profile_threshold = 3.841458820694124  # chi-square, 1 dof, 95 %
    return IdentifiabilityResult(
        parameterization=parameterization,
        parameter_names=parameterization.names,
        jacobian=jacobian,
        fisher=fisher,
        singular_values=singular,
        fisher_eigenvalues=singular_fisher,
        rank=information_rank,
        condition_number=condition_number,
        effective_condition_number=effective_condition,
        covariance_u=covariance_u,
        standard_errors_u=standard_errors_u,
        parameter_correlations=correlations,
        physical_values=physical_values,
        relative_standard_errors=relative_std,
        confidence_intervals=confidence_intervals,
        classifications=classifications,
        column_norms=column_norms,
        null_coherence=null_coherence,
        null_space=Vh[rank:, :].tolist() if rank_deficient else [],
        near_zero_columns=near_zero.tolist(),
        analysis_type=cfg.analysis_type,
        n_temperature_rows=base_system.n_temperature_rows,
        n_drift_rows=base_system.n_drift_rows,
        n_outputs=int(base_system.predicted.size),
        metadata={
            "rank_tolerance": float(tolerance),
            "null_coherence_threshold": float(cfg.null_coherence_threshold),
            "weak_relative_std_threshold": float(cfg.weak_relative_std_threshold),
            "finite_difference_step": float(cfg.finite_difference_step),
            "coupling_parameter_scale_nm_per_K": parameterization.coupling_scale_nm_per_K,
            "bias_parameter_scale_C": parameterization.bias_scale_C,
            "analysis_type": cfg.analysis_type,
            "fim_definition": "F = J^T R^{-1} J with output rows normalized by measurement sigma",
            "confidence_interval_note": (
                "Intervals are local linearized approximations and are withheld when the "
                "FIM is rank deficient. They are not global identifiability proofs."
            ),
        },
    )


@dataclass
class IdentifiabilityResult:
    """Local Fisher-information diagnostics for one parameterization."""

    parameterization: Parameterization
    parameter_names: tuple[str, ...]
    jacobian: np.ndarray
    fisher: np.ndarray
    singular_values: np.ndarray
    fisher_eigenvalues: np.ndarray
    rank: int
    condition_number: float | None
    effective_condition_number: float | None
    covariance_u: np.ndarray | None
    standard_errors_u: np.ndarray | None
    parameter_correlations: list[list[float]] | None
    physical_values: list[float]
    relative_standard_errors: list[float | None]
    confidence_intervals: list[list[float] | None]
    classifications: list[str]
    column_norms: np.ndarray
    null_coherence: np.ndarray
    null_space: list[list[float]]
    near_zero_columns: list[bool]
    analysis_type: str
    n_temperature_rows: int
    n_drift_rows: int
    n_outputs: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_names": list(self.parameter_names),
            "kinds": list(self.parameterization.kinds),
            "targets": [
                target if not isinstance(target, tuple) else list(target)
                for target in self.parameterization.targets
            ],
            "u_nominal": self.parameterization.u_nominal.tolist(),
            "analysis_type": self.analysis_type,
            "rank": self.rank,
            "number_of_parameters": len(self.parameter_names),
            "singular_values": self.singular_values.tolist(),
            "fisher_eigenvalues": self.fisher_eigenvalues.tolist(),
            "condition_number": self.condition_number,
            "effective_condition_number": self.effective_condition_number,
            "physical_values": self.physical_values,
            "relative_standard_errors": self.relative_standard_errors,
            "confidence_intervals": self.confidence_intervals,
            "classifications": dict(zip(self.parameter_names, self.classifications)),
            "column_norms": self.column_norms.tolist(),
            "null_coherence": self.null_coherence.tolist(),
            "near_zero_columns": self.near_zero_columns,
            "n_temperature_rows": self.n_temperature_rows,
            "n_drift_rows": self.n_drift_rows,
            "n_outputs": self.n_outputs,
            "parameter_correlations": self.parameter_correlations,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Structural symmetries
# ---------------------------------------------------------------------------
def gain_coupling_scaling_equivalence(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    hidden: str = "frame",
    scale: float = 1.25,
) -> dict[str, Any]:
    """Verify the exact gain-coupling scaling symmetry of a hidden state.

    Replacing ``g_k -> c g_k`` and ``B[:, k] -> B[:, k] / c`` leaves the
    predicted displacement unchanged when the hidden state starts at ambient.
    """
    if hidden not in {"frame", "scanner"}:
        raise ValueError("hidden must be 'frame' or 'scanner'")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive")
    if hidden == "frame":
        gain = thermal_config.frame_gain
        if not (0.0 < gain * scale <= 1.0):
            raise ValueError("Scaled frame_gain must remain inside (0, 1]")
        thermal_scaled = replace(thermal_config, frame_gain=gain * scale)
        column = 3
    else:
        gain = thermal_config.scanner_gain
        if not (0.0 < gain * scale <= 1.0):
            raise ValueError("Scaled scanner_gain must remain inside (0, 1]")
        thermal_scaled = replace(thermal_config, scanner_gain=gain * scale)
        column = 4
    coupling = np.asarray(coupling_matrix, dtype=float).copy()
    coupling[:, column] = coupling[:, column] / scale
    base = simulate_thermal_state_space(program, thermal_config)
    scaled = simulate_thermal_state_space(program, thermal_scaled)
    base_drift = compute_drift(
        base, DriftModelConfig(tuple(tuple(row) for row in np.asarray(coupling_matrix, dtype=float)))
    ).displacement_nm
    scaled_drift = compute_drift(
        scaled, DriftModelConfig(tuple(tuple(row) for row in coupling))
    ).displacement_nm
    difference = float(np.max(np.abs(base_drift - scaled_drift))) if base_drift.size else 0.0
    return {
        "hidden_state": hidden,
        "gain_scale": float(scale),
        "original_gain": float(gain),
        "scaled_gain": float(gain * scale),
        "coupling_column_scale": float(1.0 / scale),
        "max_abs_drift_difference_nm": difference,
        "verified": bool(difference <= 1.0e-8),
        "interpretation": (
            "Only the product of the hidden thermal gain and its thermo-mechanical "
            "coupling column is identified from displacement when the hidden state is "
            "driven linearly and initialized at ambient."
        ),
    }


def hidden_mode_label_swap_equivalence(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
) -> dict[str, Any]:
    """Verify that unlabeled frame and scanner modes can be exchanged.

    Both hidden states are driven by the same holder mean.  Exchanging their
    time constants, gains, and coupling columns leaves all holder temperatures
    and the three displacement components unchanged.  Without an independent
    frame/scanner temperature measurement, the labels are not identifiable.
    """
    swapped_thermal = replace(
        thermal_config,
        tau_frame_s=thermal_config.tau_scanner_s,
        tau_scanner_s=thermal_config.tau_frame_s,
        frame_gain=thermal_config.scanner_gain,
        scanner_gain=thermal_config.frame_gain,
    )
    coupling = np.asarray(coupling_matrix, dtype=float).copy()
    coupling[:, [3, 4]] = coupling[:, [4, 3]]
    base_result = simulate_thermal_state_space(program, thermal_config)
    swapped_result = simulate_thermal_state_space(program, swapped_thermal)
    base_drift = compute_drift(
        base_result,
        DriftModelConfig(tuple(tuple(row) for row in np.asarray(coupling_matrix, dtype=float))),
    ).displacement_nm
    swapped_drift = compute_drift(
        swapped_result, DriftModelConfig(tuple(tuple(row) for row in coupling))
    ).displacement_nm
    drift_difference = float(np.max(np.abs(base_drift - swapped_drift)))
    temp_difference = float(
        np.max(
            np.abs(
                base_result.holder_temperatures_C
                - swapped_result.holder_temperatures_C
            )
        )
    )
    return {
        "max_abs_drift_difference_nm": drift_difference,
        "max_abs_holder_temperature_difference_C": temp_difference,
        "verified": bool(drift_difference <= 1.0e-8 and temp_difference <= 1.0e-10),
        "interpretation": (
            "Relabeling the two hidden modes and swapping their coupling columns "
            "leaves the observable six-state output unchanged; the labels require an "
            "independent temperature measurement to be anchored."
        ),
    }


def build_structural_identifiability_report(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    sensor_bias_C: Sequence[float] | None = None,
    *,
    protocol_for_symmetry: Any | None = None,
) -> dict[str, Any]:
    """Run the structural analyses and exact symmetry demonstrations."""
    biases = np.zeros(4) if sensor_bias_C is None else np.asarray(sensor_bias_C, dtype=float)
    temp_only = fisher_analysis(
        observations,
        protocol_names,
        programs,
        build_structural_parameterization(
            thermal_config,
            coupling_matrix,
            biases,
            include_coupling=False,
            include_sensor_biases=True,
        ),
        config=IdentifiabilityConfig(
            include_temperature=True,
            include_drift=False,
            analysis_type="structural",
        ),
    )
    joint = fisher_analysis(
        observations,
        protocol_names,
        programs,
        build_structural_parameterization(
            thermal_config,
            coupling_matrix,
            biases,
            include_coupling=True,
            include_sensor_biases=True,
        ),
        config=IdentifiabilityConfig(
            include_temperature=True,
            include_drift=True,
            analysis_type="structural",
        ),
    )
    symmetry_program = protocol_for_symmetry or programs[protocol_names[0]]
    frame_scale = min(1.25, 0.99 / max(thermal_config.frame_gain, 1.0e-6))
    scanner_scale = min(1.25, 0.99 / max(thermal_config.scanner_gain, 1.0e-6))
    return {
        "temperature_only_structural": temp_only,
        "joint_structural": joint,
        "symmetry_checks": {
            "gain_coupling_frame": gain_coupling_scaling_equivalence(
                symmetry_program, thermal_config, coupling_matrix, hidden="frame", scale=frame_scale
            ),
            "gain_coupling_scanner": gain_coupling_scaling_equivalence(
                symmetry_program, thermal_config, coupling_matrix, hidden="scanner", scale=scanner_scale
            ),
            "hidden_mode_label_swap": hidden_mode_label_swap_equivalence(
                symmetry_program, thermal_config, coupling_matrix
            ),
        },
        "notes": {
            "structural_vs_practical": (
                "The structural analysis uses local sensitivity rank plus exact "
                "analytical symmetries. Local rank deficiency is a diagnostic and is "
                "not by itself a proof of global structural non-identifiability."
            ),
            "hidden_temperature_limit": (
                "Holder-only temperature data have zero sensitivity to frame/scanner "
                "time constants and gains in the Phase 1 one-way topology."
            ),
            "gain_coupling_limit": (
                "With gain and coupling both free, only their product is identified; "
                "frame/scanner labels are interchangeable without independent labels."
            ),
            "chosen_parameterization": (
                "Phase 2 calibration fixes hidden gains to nominal, fixes hidden time "
                "constants, and estimates effective coupling coefficients. This is an "
                "explicit identifiable parameterization, not evidence that the hidden "
                "parameters are experimentally known."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Practical comparison helpers
# ---------------------------------------------------------------------------
def analyze_practical_identifiability(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    active_sensor_indices: Sequence[int] = (0, 1, 2, 3),
    active_axes: Sequence[str] = AXIS_NAMES,
    sensor_bias_C: Sequence[float] | None = None,
    config: IdentifiabilityConfig | None = None,
) -> IdentifiabilityResult:
    parameterization = build_practical_parameterization(
        thermal_config,
        coupling_matrix,
        sensor_bias_C,
        active_sensor_indices=active_sensor_indices,
        active_axes=active_axes,
    )
    cfg = config or IdentifiabilityConfig(analysis_type="practical")
    return fisher_analysis(
        observations, protocol_names, programs, parameterization, config=cfg
    )


def _conditional_coupling_with_fixed_entry(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    feature_trajectories: Mapping[str, FeatureTrajectory],
    *,
    active_axes: Sequence[str],
    b_prior: np.ndarray,
    lambda_d: float,
    lambda_r: float,
    regularization_scale: float,
    fixed_axis: str,
    fixed_feature: int,
    fixed_value: float,
) -> np.ndarray:
    """Conditional WLS residual vector with one coupling coefficient fixed.

    Other coupling coefficients are solved linearly, so this supports an exact
    profile over a coupling coefficient without optimizing a high-dimensional
    nuisance parameterization explicitly.
    """
    drift_observations = [
        observation.drift for observation in observations if observation.drift is not None
    ]
    drift_names = [
        name
        for name, observation in zip(protocol_names, observations)
        if observation.drift is not None
    ]
    assembled = _assemble_design_and_response(
        drift_observations,
        drift_names,
        feature_trajectories,
        config=CouplingIdentificationConfig(method="wls"),
    )
    sqrt_lambda_d = np.sqrt(max(lambda_d, 0.0))
    sqrt_lambda_r = np.sqrt(max(lambda_r, 0.0))
    residual_parts: list[np.ndarray] = []
    for axis in active_axes:
        if not assembled["design_rows"][axis]:
            continue
        design = np.vstack(assembled["design_rows"][axis])
        response = np.concatenate(assembled["response_rows"][axis])
        weights = np.concatenate(assembled["weight_rows"][axis])
        prior = np.asarray(b_prior[AXIS_NAMES.index(axis), :], dtype=float)
        solution = np.empty(5, dtype=float)
        if axis == fixed_axis:
            j = int(fixed_feature)
            solution[j] = float(fixed_value)
            free = [k for k in range(5) if k != j]
            weighted_design = design[:, free] * (sqrt_lambda_d * weights[:, None])
            weighted_response = (
                response - design[:, j] * float(fixed_value)
            ) * (sqrt_lambda_d * weights)
            if sqrt_lambda_r > 0.0:
                ridge = sqrt_lambda_r / regularization_scale
                weighted_design = np.vstack(
                    [weighted_design, ridge * np.eye(4, dtype=float)]
                )
                weighted_response = np.concatenate(
                    [weighted_response, ridge * prior[free]]
                )
            solution[free] = np.linalg.lstsq(
                weighted_design, weighted_response, rcond=None
            )[0]
        else:
            weighted_design = design * (sqrt_lambda_d * weights[:, None])
            weighted_response = response * (sqrt_lambda_d * weights)
            if sqrt_lambda_r > 0.0:
                ridge = sqrt_lambda_r / regularization_scale
                weighted_design = np.vstack(
                    [weighted_design, ridge * np.eye(5, dtype=float)]
                )
                weighted_response = np.concatenate(
                    [weighted_response, ridge * prior]
                )
            solution = np.linalg.lstsq(
                weighted_design, weighted_response, rcond=None
            )[0]
        drift_residual = (sqrt_lambda_d * weights) * (response - design @ solution)
        residual_parts.append(drift_residual)
        if sqrt_lambda_r > 0.0:
            residual_parts.append(
                (sqrt_lambda_r / regularization_scale) * (solution - prior)
            )
    if not residual_parts:
        return np.array([], dtype=float)
    return np.concatenate([part.reshape(-1) for part in residual_parts])


def profile_likelihood(
    parameter_name: str,
    grid_values: Sequence[float],
    *,
    parameterization: Parameterization,
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    b_prior: np.ndarray,
    config: JointCalibrationConfig | None = None,
    max_nfev: int = 60,
) -> dict[str, Any]:
    """Profile a thermal time constant or coupling coefficient with nuisance re-estimation.

    Thermal parameters are profiled in their physical (second) units; coupling
    parameters are profiled in nm/K.  Coupling nuisance coefficients are solved
    conditionally for each nuisance thermal candidate, so the profile is exact
    for the variable-projection objective (including the configured weak prior).
    """
    from .joint_calibration import (
        _active_thermal_entries,
        _thermal_from_log_vector,
    )

    cfg = config or JointCalibrationConfig()
    if parameter_name not in parameterization.names:
        raise ValueError(f"Unknown parameter name: {parameter_name!r}")
    selected_index = parameterization.names.index(parameter_name)
    selected_kind = parameterization.kinds[selected_index]
    selected_target = parameterization.targets[selected_index]
    active_axes = tuple(parameterization.metadata["active_axes"])
    if selected_kind not in {
        "log_tau_holder", "log_tau_frame", "log_tau_scanner", "coupling"
    }:
        raise ValueError(
            f"Profile likelihood is implemented for thermal time constants and "
            f"coupling coefficients, not {selected_kind!r}"
        )
    thermal_indices: list[int] = []
    entries: list[tuple[str, int | None]] = []
    for index, (kind, target) in enumerate(zip(parameterization.kinds, parameterization.targets)):
        if kind in {
            "log_tau_holder", "log_tau_frame", "log_tau_scanner"
        }:
            thermal_indices.append(index)
            if kind == "log_tau_holder":
                entries.append(("holder", int(target)))
            elif kind == "log_tau_frame":
                entries.append(("frame", None))
            else:
                entries.append(("scanner", None))
        elif kind == "coupling":
            continue
        else:
            raise ValueError(
                "Profile likelihood requires a parameterization containing thermal "
                "time constants and coupling coefficients only"
            )
    if not thermal_indices:
        raise ValueError("Parameterization contains no thermal time constants")
    thermal_logs = np.asarray(
        parameterization.u_nominal[thermal_indices], dtype=float
    )
    lower, upper = _thermal_bounds(
        parameterization.base_thermal_config, entries, cfg.tau_bounds_factor
    )
    records: list[dict[str, Any]] = []
    chi2_values: list[float] = []
    if selected_kind == "coupling":
        fixed_axis = AXIS_NAMES[int(selected_target[0])]
        fixed_feature = int(selected_target[1])
        for value in grid_values:
            value = float(value)
            if not np.isfinite(value):
                raise ValueError("grid_values must be finite")

            def residual(thermal_vector: np.ndarray) -> np.ndarray:
                thermal_config = _thermal_from_log_vector(
                    parameterization.base_thermal_config, entries, thermal_vector
                )
                _, temp_weighted = _prepare_temperature_residuals(
                    observations, programs, protocol_names, thermal_config
                )
                features = _build_feature_trajectories(
                    observations, programs, protocol_names, thermal_config
                )
                drift_weighted = _conditional_coupling_with_fixed_entry(
                    observations,
                    protocol_names,
                    features,
                    active_axes=active_axes,
                    b_prior=np.asarray(b_prior, dtype=float),
                    lambda_d=cfg.lambda_d,
                    lambda_r=cfg.lambda_r,
                    regularization_scale=cfg.regularization_scale_nm_per_K,
                    fixed_axis=fixed_axis,
                    fixed_feature=fixed_feature,
                    fixed_value=value,
                )
                return np.concatenate([temp_weighted, drift_weighted])

            try:
                if len(thermal_logs):
                    result = least_squares(
                        residual,
                        thermal_logs,
                        bounds=(lower, upper),
                        method="trf",
                        max_nfev=max_nfev,
                        ftol=cfg.ftol,
                        xtol=cfg.xtol,
                        gtol=cfg.gtol,
                    )
                    success = bool(result.success)
                    chi2 = 2.0 * float(result.cost)
                    nuisance = thermal_logs  # overwritten below
                    nfev = int(result.nfev)
                    message = str(result.message)
                    nuisance = result.x
                else:
                    vector = residual(thermal_logs)
                    success = True
                    chi2 = float(np.dot(vector, vector))
                    nfev = 1
                    message = "no nuisance thermal parameters"
                    nuisance = thermal_logs.copy()
            except Exception as exc:  # noqa: BLE001
                success = False
                chi2 = float("inf")
                nfev = 0
                message = f"{type(exc).__name__}: {exc}"
                nuisance = thermal_logs.copy()
            records.append(
                {
                    "value": value,
                    "chi2": chi2,
                    "success": success,
                    "nfev": nfev,
                    "message": message,
                    "nuisance_thermal_logs": np.asarray(nuisance).tolist(),
                }
            )
            chi2_values.append(chi2)
    else:
        thermal_position = thermal_indices.index(selected_index)
        if selected_kind == "log_tau_holder":
            entry = ("holder", int(selected_target))
        elif selected_kind == "log_tau_frame":
            entry = ("frame", None)
        else:
            entry = ("scanner", None)
        for value in grid_values:
            value = float(value)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("Thermal time-constant profile values must be positive")
            target_log = float(np.log(value))
            nuisance_logs = np.delete(thermal_logs, thermal_position)

            def residual(nuisance: np.ndarray) -> np.ndarray:
                full = np.insert(nuisance, thermal_position, target_log)
                return _joint_residual_vector(
                    full,
                    observations=observations,
                    protocol_names=protocol_names,
                    programs=programs,
                    nominal_thermal=parameterization.base_thermal_config,
                    thermal_entries=entries,
                    active_axes=active_axes,
                    coupling_prior=np.asarray(b_prior, dtype=float),
                    config=cfg,
                    b_prior=np.asarray(b_prior, dtype=float),
                    explicit_b=False,
                )

            nuisance_lower = np.delete(lower, thermal_position)
            nuisance_upper = np.delete(upper, thermal_position)
            try:
                if nuisance_logs.size:
                    result = least_squares(
                        residual,
                        nuisance_logs,
                        bounds=(nuisance_lower, nuisance_upper),
                        method="trf",
                        max_nfev=max_nfev,
                        ftol=cfg.ftol,
                        xtol=cfg.xtol,
                        gtol=cfg.gtol,
                    )
                    success = bool(result.success)
                    chi2 = 2.0 * float(result.cost)
                    nfev = int(result.nfev)
                    message = str(result.message)
                    nuisance = result.x
                else:
                    vector = residual(nuisance_logs)
                    success = True
                    chi2 = float(np.dot(vector, vector))
                    nfev = 1
                    message = "no nuisance thermal parameters"
                    nuisance = nuisance_logs.copy()
            except Exception as exc:  # noqa: BLE001
                success = False
                chi2 = float("inf")
                nfev = 0
                message = f"{type(exc).__name__}: {exc}"
                nuisance = nuisance_logs.copy()
            records.append(
                {
                    "value": value,
                    "chi2": chi2,
                    "success": success,
                    "nfev": nfev,
                    "message": message,
                    "nuisance_thermal_logs": np.asarray(nuisance).tolist(),
                }
            )
            chi2_values.append(chi2)
    finite = np.asarray(chi2_values, dtype=float)
    minimum = float(np.min(finite[np.isfinite(finite)])) if np.any(np.isfinite(finite)) else None
    if minimum is not None:
        for record in records:
            if np.isfinite(record["chi2"]):
                record["delta_chi2"] = float(record["chi2"] - minimum)
            else:
                record["delta_chi2"] = None
    else:
        for record in records:
            record["delta_chi2"] = None
    threshold = 3.841458820694124
    approximate_interval: list[float] | None = None
    if minimum is not None:
        order = np.argsort([record["value"] for record in records])
        ordered = [records[i] for i in order]
        inside = [
            record
            for record in ordered
            if record["delta_chi2"] is not None and record["delta_chi2"] <= threshold
        ]
        if inside:
            approximate_interval = [
                float(min(record["value"] for record in inside)),
                float(max(record["value"] for record in inside)),
            ]
    return {
        "parameter_name": parameter_name,
        "kind": selected_kind,
        "grid_values": [float(v) for v in grid_values],
        "records": records,
        "minimum_chi2": minimum,
        "delta_chi2_threshold_95_one_dof": threshold,
        "approximate_95_interval_on_grid": approximate_interval,
        "interval_note": (
            "Interval is obtained from the grid points inside the Delta-chi2 <= 3.84 "
            "set; it is a local profile on the tested grid, not a global confidence set."
        ),
        "objective_note": (
            "Profiles include the configured measurement weights and the weak coupling "
            "prior; coupling nuisance coefficients are solved conditionally."
        ),
    }


def protocol_information_comparison(
    observation_groups: Mapping[str, tuple[Sequence[ObservationDataset], Sequence[str]]],
    programs: Mapping[str, Any],
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    sensor_bias_C: Sequence[float] | None = None,
    active_sensor_indices: Sequence[int] = (0, 1, 2, 3),
    active_axes: Sequence[str] = AXIS_NAMES,
) -> dict[str, dict[str, Any]]:
    """Compare local FIM diagnostics for named protocol groups."""
    output: dict[str, dict[str, Any]] = {}
    for label, (observations, protocol_names) in observation_groups.items():
        result = analyze_practical_identifiability(
            observations,
            protocol_names,
            programs,
            thermal_config,
            coupling_matrix,
            active_sensor_indices=active_sensor_indices,
            active_axes=active_axes,
            sensor_bias_C=sensor_bias_C,
        )
        output[label] = result.to_dict()
    return output


__all__ = [
    "IdentifiabilityConfig",
    "Parameterization",
    "PredictionSystem",
    "IdentifiabilityResult",
    "build_parameterization",
    "build_structural_parameterization",
    "build_practical_parameterization",
    "build_prediction_system",
    "fisher_analysis",
    "gain_coupling_scaling_equivalence",
    "hidden_mode_label_swap_equivalence",
    "build_structural_identifiability_report",
    "analyze_practical_identifiability",
    "profile_likelihood",
    "protocol_information_comparison",
]
