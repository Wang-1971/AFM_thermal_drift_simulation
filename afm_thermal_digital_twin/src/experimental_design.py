"""Experimental design analysis for future AFM thermal-drift calibration.

Candidate protocols are compared by their local Fisher information for the
chosen identifiable parameterization.  Because the full parameter vector can
contain weak or non-identifiable directions, D- and A-optimality are evaluated
on the numerically identifiable subspace defined by the SVD of the Jacobian;
singular directions are never inverted as if they were known.

Expected drift-prediction uncertainty is obtained by propagating the retained
local covariance into the drift trajectory of a fixed reference protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .drift_model import AXIS_NAMES, DriftModelConfig, compute_drift
from .identifiability import (
    IdentifiabilityConfig,
    IdentifiabilityResult,
    Parameterization,
    build_parameterization,
    fisher_analysis,
)
from .observation_model import (
    DriftObservation,
    ObservationDataset,
    SignConvention,
    TemperatureObservation,
)
from .state_space import simulate_thermal_state_space

FEATURE_NAMES: tuple[str, ...] = (
    "holder_mean",
    "east_west_difference",
    "north_south_difference",
    "frame",
    "scanner",
)


@dataclass(frozen=True)
class DesignAnalysisConfig:
    """Sampling, noise, rank, and constraint settings for design scoring."""

    sampling_interval_s: float = 1.0
    temperature_noise_std_C: float = 0.035
    drift_noise_std_nm: tuple[float, float, float] = (0.75, 0.75, 0.20)
    rank_tolerance: float = 1.0e-10
    max_duration_s: float = 3000.0
    max_temperature_C: float = 60.0
    reference_protocol_name: str = "P1"
    sensor_indices: tuple[int, ...] = (0, 1, 2, 3)
    active_axes: tuple[str, ...] = ("x", "y", "z")

    def __post_init__(self) -> None:
        if self.sampling_interval_s <= 0.0:
            raise ValueError("sampling_interval_s must be positive")
        if self.temperature_noise_std_C <= 0.0:
            raise ValueError("temperature_noise_std_C must be positive")
        if len(self.drift_noise_std_nm) != 3 or any(v <= 0.0 for v in self.drift_noise_std_nm):
            raise ValueError("drift_noise_std_nm must contain three positive values")
        if self.rank_tolerance <= 0.0:
            raise ValueError("rank_tolerance must be positive")
        if self.max_duration_s <= 0.0 or self.max_temperature_C <= 0.0:
            raise ValueError("duration and temperature constraints must be positive")


@dataclass
class DesignScore:
    """Fisher-information and predictive-uncertainty score for one protocol option."""

    protocol_name: str
    duration_s: float
    peak_temperature_C: float
    identifiable_rank: int
    n_parameters: int
    singular_values: np.ndarray
    min_informative_singular_value: float | None
    log_determinant_information: float | None
    a_optimality_trace_inverse: float | None
    expected_drift_prediction_std_nm: dict[str, float] | None
    expected_drift_prediction_rms_std_nm: float | None
    within_duration_constraint: bool
    within_temperature_constraint: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_name": self.protocol_name,
            "duration_s": self.duration_s,
            "peak_temperature_C": self.peak_temperature_C,
            "identifiable_rank": self.identifiable_rank,
            "n_parameters": self.n_parameters,
            "singular_values": self.singular_values.tolist(),
            "min_informative_singular_value": self.min_informative_singular_value,
            "log_determinant_information": self.log_determinant_information,
            "a_optimality_trace_inverse": self.a_optimality_trace_inverse,
            "expected_drift_prediction_std_nm": self.expected_drift_prediction_std_nm,
            "expected_drift_prediction_rms_std_nm": self.expected_drift_prediction_rms_std_nm,
            "within_duration_constraint": self.within_duration_constraint,
            "within_temperature_constraint": self.within_temperature_constraint,
            "metadata": self.metadata,
        }


def _sampled_times(program: Any, interval_s: float) -> np.ndarray:
    full = np.asarray(program.time_grid(), dtype=float)
    if interval_s <= 0.0:
        raise ValueError("interval_s must be positive")
    selected = full[
        np.isclose(full % interval_s, 0.0, rtol=0.0, atol=1.0e-9)
        | np.isclose(full, full[-1], rtol=0.0, atol=1.0e-9)
    ]
    if selected.size == 0 or selected[0] != 0.0:
        selected = np.unique(np.concatenate([[0.0], selected]))
    return selected


def build_design_observation(
    program: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    *,
    sampling_interval_s: float = 1.0,
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    drift_axes: Sequence[str] = AXIS_NAMES,
    temperature_noise_std_C: float = 0.035,
    drift_noise_std_nm: Sequence[float] = (0.75, 0.75, 0.20),
    reference_time_s: float = 0.0,
) -> ObservationDataset:
    """Construct a noiseless design observation with known measurement variances.

    These are planned observations, not fabricated experimental measurements.
    Values are nominal model predictions and are used only to define sampling
    times, masks, measurement weights, and reference conventions for the FIM.
    """
    times = _sampled_times(program, sampling_interval_s)
    thermal = simulate_thermal_state_space(
        program, thermal_config, output_times_s=times
    )
    coupling = np.asarray(coupling_matrix, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("coupling_matrix must have shape (3, 5)")
    drift = compute_drift(
        thermal,
        DriftModelConfig(tuple(tuple(float(v) for v in row) for row in coupling)),
    )
    sensor_indices = tuple(int(i) for i in sensor_indices)
    drift_axes = tuple(str(a).lower() for a in drift_axes)
    temperature = TemperatureObservation(
        time_s=times.copy(),
        sensor_indices=sensor_indices,
        values_C=thermal.temperatures_C[:, sensor_indices].copy(),
        sigma_C=np.full((times.size, len(sensor_indices)), float(temperature_noise_std_C)),
        mask=np.ones((times.size, len(sensor_indices)), dtype=bool),
        bias_C=np.zeros(len(sensor_indices), dtype=float),
    )
    axis_indices = [AXIS_NAMES.index(axis) for axis in drift_axes]
    drift_observation = DriftObservation(
        time_s=times.copy(),
        axes=drift_axes,
        values_nm=drift.displacement_nm[:, axis_indices].copy(),
        sigma_nm=np.tile(
            np.asarray(drift_noise_std_nm, dtype=float)[axis_indices],
            (times.size, 1),
        ),
        mask=np.ones((times.size, len(drift_axes)), dtype=bool),
        bias_nm=np.zeros(len(drift_axes), dtype=float),
        reference_time_s=float(reference_time_s),
        mode="instantaneous",
        sign_convention=SignConvention(source="sampling_coordinate"),
    )
    return ObservationDataset(
        run_id=f"design_{program.name}",
        protocol_name=program.name,
        temperature=temperature,
        drift=drift_observation,
        metadata={"design_only": True},
    )


def _identifiable_subspace(
    result: IdentifiabilityResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    singular = np.asarray(result.singular_values, dtype=float)
    tolerance = float(result.metadata.get("rank_tolerance", 0.0))
    keep = singular > tolerance
    rank = int(np.sum(keep))
    u, s, vh = np.linalg.svd(result.jacobian, full_matrices=False)
    return u, s, vh, rank


def _truncated_covariance(result: IdentifiabilityResult) -> np.ndarray:
    _u, s, vh, rank = _identifiable_subspace(result)
    if rank == 0:
        return np.zeros((result.parameterization.n_parameters,) * 2, dtype=float)
    singular = s[:rank]
    basis = vh[:rank, :]
    return (basis.T / (singular**2)[None, :]) @ basis


def drift_prediction_jacobian(
    program: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    parameterization: Parameterization,
    *,
    sampling_interval_s: float = 1.0,
    drift_axes: Sequence[str] = AXIS_NAMES,
    sampling_rate: float = 1.0,
) -> np.ndarray:
    """Jacobian of drift predictions on a reference protocol with respect to u.

    A unit-noise design observation is used, so rows are derivatives in nm per
    unit optimization parameter.  Named ``sampling_rate`` is retained only as a
    compatibility label; sampling is controlled by ``sampling_interval_s``.
    """
    reference = build_design_observation(
        program,
        thermal_config,
        coupling_matrix,
        sampling_interval_s=sampling_interval_s,
        sensor_indices=parameterization.metadata["active_sensor_indices"],
        drift_axes=drift_axes,
        temperature_noise_std_C=1.0,
        drift_noise_std_nm=(1.0, 1.0, 1.0),
        reference_time_s=0.0,
    )
    analysis = fisher_analysis(
        [reference],
        [program.name],
        {program.name: program},
        parameterization,
        config=IdentifiabilityConfig(
            finite_difference_step=1.0e-5,
            rank_tolerance=1.0e-10,
            include_temperature=False,
            include_drift=True,
            analysis_type="practical",
        ),
    )
    return np.asarray(analysis.jacobian, dtype=float)


def score_protocol_design(
    protocol_name: str,
    design_observation: ObservationDataset,
    program: Any,
    parameterization: Parameterization,
    programs: Mapping[str, Any],
    *,
    reference_jacobian: np.ndarray | None = None,
    reference_axis_blocks: Mapping[str, tuple[int, int]] | None = None,
    config: DesignAnalysisConfig | None = None,
) -> DesignScore:
    """Score one protocol option by FIM criteria and propagated drift uncertainty."""
    cfg = config or DesignAnalysisConfig()
    analysis = fisher_analysis(
        [design_observation],
        [protocol_name],
        programs,
        parameterization,
        config=IdentifiabilityConfig(
            finite_difference_step=1.0e-5,
            rank_tolerance=cfg.rank_tolerance,
            include_temperature=True,
            include_drift=True,
            analysis_type="practical",
        ),
    )
    singular = np.asarray(analysis.singular_values, dtype=float)
    tolerance = float(analysis.metadata["rank_tolerance"])
    keep = singular > tolerance
    informative = singular[keep]
    logdet = (
        float(np.sum(np.log(informative**2))) if informative.size else None
    )
    a_opt = float(np.sum(1.0 / informative**2)) if informative.size else None
    expected_std: dict[str, float] | None = None
    expected_rms: float | None = None
    if reference_jacobian is not None and reference_axis_blocks is not None:
        covariance = _truncated_covariance(analysis)
        variance = np.einsum(
            "ij,jk,ik->i", reference_jacobian, covariance, reference_jacobian
        )
        std = np.sqrt(np.maximum(variance, 0.0))
        expected_std = {}
        for axis, (start, stop) in reference_axis_blocks.items():
            expected_std[axis] = float(np.sqrt(np.mean(std[start:stop] ** 2)))
        expected_rms = float(np.sqrt(np.mean(std**2)))
    times = np.asarray(program.time_grid(), dtype=float)
    peak = float(np.max(program.temperature_at(times)))
    duration = float(program.total_duration_s)
    return DesignScore(
        protocol_name=protocol_name,
        duration_s=duration,
        peak_temperature_C=peak,
        identifiable_rank=int(analysis.rank),
        n_parameters=parameterization.n_parameters,
        singular_values=singular,
        min_informative_singular_value=float(informative[-1]) if informative.size else None,
        log_determinant_information=logdet,
        a_optimality_trace_inverse=a_opt,
        expected_drift_prediction_std_nm=expected_std,
        expected_drift_prediction_rms_std_nm=expected_rms,
        within_duration_constraint=bool(duration <= cfg.max_duration_s),
        within_temperature_constraint=bool(peak <= cfg.max_temperature_C),
        metadata={
            "rank_tolerance": tolerance,
            "identifiable_rank_note": (
                "D- and A-optimality use only singular values above the numerical "
                "rank tolerance; singular directions are not inverted."
            ),
            "expected_drift_note": (
                "Local linear propagation from the retained FIM inverse into a fixed "
                "reference protocol; it is not a full nonlinear predictive distribution."
            ),
        },
    )


def reference_drift_uncertainty_jacobian(
    reference_program: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    parameterization: Parameterization,
    *,
    sampling_interval_s: float = 1.0,
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Compute the reference drift Jacobian and its per-axis row blocks."""
    drift_axes = tuple(parameterization.metadata["active_axes"])
    jacobian = drift_prediction_jacobian(
        reference_program,
        thermal_config,
        coupling_matrix,
        parameterization,
        sampling_interval_s=sampling_interval_s,
        drift_axes=drift_axes,
    )
    n_times = len(_sampled_times(reference_program, sampling_interval_s))
    blocks: dict[str, tuple[int, int]] = {}
    for index, axis in enumerate(drift_axes):
        start = index * n_times
        blocks[axis] = (start, start + n_times)
    if jacobian.shape[0] != len(drift_axes) * n_times:
        raise RuntimeError("Reference drift Jacobian shape is inconsistent with the design grid")
    return jacobian, blocks


def analyze_protocol_candidates(
    protocols: Mapping[str, Any],
    programs: Mapping[str, Any],
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    *,
    parameterization: Parameterization | None = None,
    config: DesignAnalysisConfig | None = None,
    reference_protocol_name: str | None = None,
) -> dict[str, Any]:
    """Score all candidate protocols and return a ranked design table."""
    cfg = config or DesignAnalysisConfig()
    parameterization = parameterization or build_parameterization(
        thermal_config,
        coupling_matrix,
        active_sensor_indices=cfg.sensor_indices,
        active_axes=cfg.active_axes,
        include_hidden_taus=True,
        include_hidden_gains=False,
        include_coupling=True,
        include_sensor_biases=False,
    )
    reference_name = reference_protocol_name or cfg.reference_protocol_name
    if reference_name not in protocols:
        raise ValueError("Reference protocol is not among candidate protocols")
    reference_jacobian, blocks = reference_drift_uncertainty_jacobian(
        protocols[reference_name],
        thermal_config,
        coupling_matrix,
        parameterization,
        sampling_interval_s=cfg.sampling_interval_s,
    )
    rows: list[DesignScore] = []
    for name, program in protocols.items():
        observation = build_design_observation(
            program,
            thermal_config,
            coupling_matrix,
            sampling_interval_s=cfg.sampling_interval_s,
            sensor_indices=cfg.sensor_indices,
            drift_axes=cfg.active_axes,
            temperature_noise_std_C=cfg.temperature_noise_std_C,
            drift_noise_std_nm=cfg.drift_noise_std_nm,
        )
        rows.append(
            score_protocol_design(
                name,
                observation,
                program,
                parameterization,
                {name: program},
                reference_jacobian=reference_jacobian,
                reference_axis_blocks=blocks,
                config=cfg,
            )
        )
    ranked = sorted(
        [row.to_dict() | {"protocol_name": row.protocol_name} for row in rows],
        key=lambda row: (
            row["expected_drift_prediction_rms_std_nm"]
            if row["expected_drift_prediction_rms_std_nm"] is not None
            else np.inf
        ),
    )
    return {
        "parameterization_dimension": parameterization.n_parameters,
        "active_sensor_indices": list(cfg.sensor_indices),
        "active_axes": list(cfg.active_axes),
        "reference_protocol": reference_name,
        "scores": [row.to_dict() for row in rows],
        "ranking_lowest_expected_drift_uncertainty": [row["protocol_name"] for row in ranked],
        "reference": reference_name,
        "note": (
            "The expected drift-prediction uncertainty is local and conditional on the "
            "chosen parameterization and reference protocol. It is not a substitute for "
            "an experiment on a real instrument."
        ),
    }


# ---------------------------------------------------------------------------
# Focused sweeps
# ---------------------------------------------------------------------------
def sampling_rate_sweep(
    protocol: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    *,
    sampling_intervals_s: Sequence[float] = (1.0, 2.0, 5.0, 10.0, 20.0),
    parameterization: Parameterization | None = None,
    config: DesignAnalysisConfig | None = None,
) -> list[dict[str, Any]]:
    """Evaluate how the information content depends on the sampling interval."""
    cfg = config or DesignAnalysisConfig()
    parameterization = parameterization or build_parameterization(
        thermal_config,
        coupling_matrix,
        active_sensor_indices=cfg.sensor_indices,
        active_axes=cfg.active_axes,
        include_hidden_taus=True,
        include_hidden_gains=False,
        include_coupling=True,
    )
    rows: list[dict[str, Any]] = []
    for interval in sampling_intervals_s:
        observation = build_design_observation(
            protocol,
            thermal_config,
            coupling_matrix,
            sampling_interval_s=float(interval),
            sensor_indices=cfg.sensor_indices,
            drift_axes=cfg.active_axes,
            temperature_noise_std_C=cfg.temperature_noise_std_C,
            drift_noise_std_nm=cfg.drift_noise_std_nm,
        )
        analysis = fisher_analysis(
            [observation],
            [protocol.name],
            {protocol.name: protocol},
            parameterization,
            config=IdentifiabilityConfig(
                rank_tolerance=cfg.rank_tolerance,
                include_temperature=True,
                include_drift=True,
                analysis_type="practical",
            ),
        )
        singular = np.asarray(analysis.singular_values, dtype=float)
        keep = singular > float(analysis.metadata["rank_tolerance"])
        informative = singular[keep]
        rows.append(
            {
                "sampling_interval_s": float(interval),
                "sampling_rate_hz": float(1.0 / interval),
                "identifiable_rank": int(analysis.rank),
                "min_informative_singular_value": float(informative[-1]) if informative.size else None,
                "log_determinant_information": float(np.sum(np.log(informative**2)))
                if informative.size
                else None,
                "a_optimality_trace_inverse": float(np.sum(1.0 / informative**2))
                if informative.size
                else None,
            }
        )
    return rows


def noise_level_sweep(
    protocol: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    *,
    noise_scales: Sequence[float] = (0.5, 1.0, 2.0),
    parameterization: Parameterization | None = None,
    config: DesignAnalysisConfig | None = None,
) -> list[dict[str, Any]]:
    """Evaluate how local information content degrades with measurement noise."""
    cfg = config or DesignAnalysisConfig()
    parameterization = parameterization or build_parameterization(
        thermal_config,
        coupling_matrix,
        active_sensor_indices=cfg.sensor_indices,
        active_axes=cfg.active_axes,
        include_hidden_taus=True,
        include_hidden_gains=False,
        include_coupling=True,
    )
    rows: list[dict[str, Any]] = []
    for scale in noise_scales:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("noise scales must be finite and positive")
        observation = build_design_observation(
            protocol,
            thermal_config,
            coupling_matrix,
            sampling_interval_s=cfg.sampling_interval_s,
            sensor_indices=cfg.sensor_indices,
            drift_axes=cfg.active_axes,
            temperature_noise_std_C=cfg.temperature_noise_std_C * float(scale),
            drift_noise_std_nm=tuple(
                value * float(scale) for value in cfg.drift_noise_std_nm
            ),
        )
        analysis = fisher_analysis(
            [observation],
            [protocol.name],
            {protocol.name: protocol},
            parameterization,
            config=IdentifiabilityConfig(
                rank_tolerance=cfg.rank_tolerance,
                include_temperature=True,
                include_drift=True,
                analysis_type="practical",
            ),
        )
        singular = np.asarray(analysis.singular_values, dtype=float)
        keep = singular > float(analysis.metadata["rank_tolerance"])
        informative = singular[keep]
        rows.append(
            {
                "noise_scale": float(scale),
                "temperature_noise_std_C": float(cfg.temperature_noise_std_C * scale),
                "drift_noise_std_nm": [float(v * scale) for v in cfg.drift_noise_std_nm],
                "identifiable_rank": int(analysis.rank),
                "min_informative_singular_value": float(informative[-1]) if informative.size else None,
                "log_determinant_information": float(np.sum(np.log(informative**2)))
                if informative.size
                else None,
                "a_optimality_trace_inverse": float(np.sum(1.0 / informative**2))
                if informative.size
                else None,
            }
        )
    return rows


def axis_availability_sweep(
    protocol: Any,
    thermal_config: Any,
    coupling_matrix: np.ndarray,
    *,
    axis_sets: Sequence[Sequence[str]] = (
        ("x",),
        ("y",),
        ("x", "y"),
        ("x", "y", "z"),
    ),
    config: DesignAnalysisConfig | None = None,
) -> list[dict[str, Any]]:
    """Compare drift-axis availability for one protocol."""
    cfg = config or DesignAnalysisConfig()
    rows: list[dict[str, Any]] = []
    for axes in axis_sets:
        axes_tuple = tuple(str(a).lower() for a in axes)
        parameterization = build_parameterization(
            thermal_config,
            coupling_matrix,
            active_sensor_indices=cfg.sensor_indices,
            active_axes=axes_tuple,
            include_hidden_taus=True,
            include_hidden_gains=False,
            include_coupling=True,
        )
        observation = build_design_observation(
            protocol,
            thermal_config,
            coupling_matrix,
            sampling_interval_s=cfg.sampling_interval_s,
            sensor_indices=cfg.sensor_indices,
            drift_axes=axes_tuple,
            temperature_noise_std_C=cfg.temperature_noise_std_C,
            drift_noise_std_nm=cfg.drift_noise_std_nm,
        )
        analysis = fisher_analysis(
            [observation],
            [protocol.name],
            {protocol.name: protocol},
            parameterization,
            config=IdentifiabilityConfig(
                rank_tolerance=cfg.rank_tolerance,
                include_temperature=True,
                include_drift=True,
                analysis_type="practical",
            ),
        )
        singular = np.asarray(analysis.singular_values, dtype=float)
        keep = singular > float(analysis.metadata["rank_tolerance"])
        informative = singular[keep]
        rows.append(
            {
                "axes": list(axes_tuple),
                "n_parameters": parameterization.n_parameters,
                "identifiable_rank": int(analysis.rank),
                "min_informative_singular_value": float(informative[-1]) if informative.size else None,
                "log_determinant_information": float(np.sum(np.log(informative**2)))
                if informative.size
                else None,
                "condition_number": analysis.condition_number,
            }
        )
    return rows


__all__ = [
    "DesignAnalysisConfig",
    "DesignScore",
    "build_design_observation",
    "drift_prediction_jacobian",
    "reference_drift_uncertainty_jacobian",
    "score_protocol_design",
    "analyze_protocol_candidates",
    "sampling_rate_sweep",
    "noise_level_sweep",
    "axis_availability_sweep",
]
