"""Reproducible synthetic calibration benchmark for the AFM digital twin.

Two benchmark categories are intentionally separated:

* ``matched``: data come from the same six-state model structure used for
  calibration, with alternative identifiable instrument parameters.
* ``mismatch_<mechanism>``: data contain one additional physical mechanism
  that the six-state calibration model does not contain.

The five mismatch mechanisms are configured separately: weak neighbouring
holder coupling, a small ambient-temperature fluctuation, an additional slow
thermal mode, temperature-dependent coupling, and a weak nonthermal drift.
Calibration algorithms receive only observations, protocols, known ambient
temperature, and measurement uncertainties.  Hidden ground-truth states and
parameters are kept in ``SyntheticRun.truth`` and are used for evaluation only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .configuration import InstrumentConfigs
from .drift_model import AXIS_NAMES, DriftModelConfig, compute_drift, thermal_features
from .observation_model import (
    DriftObservation,
    ObservationDataset,
    SignConvention,
    TemperatureObservation,
)
from .phase2_protocols import build_benchmark_protocols
from .state_space import (
    propagate_linear_system,
    propagate_linear_system_multi,
    simulate_thermal_state_space,
    thermal_state_space_matrices,
)
from .thermal_model import ThermalConfig, ThermalResult

MISMATCH_MECHANISMS: tuple[str, ...] = (
    "holder_coupling",
    "ambient_fluctuation",
    "extra_slow_mode",
    "temperature_dependent_coupling",
    "nonthermal_drift",
)
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "holder_mean",
    "east_west_difference",
    "north_south_difference",
    "frame",
    "scanner",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SyntheticBenchmarkConfig:
    """Settings for deterministic benchmark generation and protocol splits."""

    random_seed: int = 202601
    calibration_protocols: tuple[str, ...] = ("P1", "P2", "P3", "P6")
    validation_protocols: tuple[str, ...] = ("P4",)
    test_protocols: tuple[str, ...] = ("P5",)
    n_instruments: int = 3
    primary_instrument_id: str = "I0"
    perturb_hidden_in_nuisance_instruments: bool = True
    tau_holder_multiplier_range: tuple[float, float] = (0.5, 2.0)
    coupling_multiplier_range: tuple[float, float] = (0.7, 1.3)
    tau_hidden_multiplier_range: tuple[float, float] = (0.5, 2.0)
    gain_multiplier_range: tuple[float, float] = (0.8, 1.2)
    temperature_noise_std_C: float = 0.035
    drift_noise_std_nm: tuple[float, float, float] = (0.75, 0.75, 0.20)
    noise_levels: tuple[tuple[str, float], ...] = (
        ("low", 0.5),
        ("nominal", 1.0),
        ("high", 2.5),
    )
    mismatch_mechanisms: tuple[str, ...] = MISMATCH_MECHANISMS
    output_interval_s: float = 1.0

    def __post_init__(self) -> None:
        overlap = (
            (set(self.calibration_protocols) & set(self.validation_protocols))
            | (set(self.calibration_protocols) & set(self.test_protocols))
            | (set(self.validation_protocols) & set(self.test_protocols))
        )
        if overlap:
            raise ValueError(f"Protocol splits overlap: {sorted(overlap)}")
        if not self.calibration_protocols or not self.test_protocols:
            raise ValueError("Calibration and test protocol sets must be non-empty")
        if self.n_instruments < 1:
            raise ValueError("n_instruments must be >= 1")
        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer")
        for name in (
            "tau_holder_multiplier_range",
            "coupling_multiplier_range",
            "tau_hidden_multiplier_range",
            "gain_multiplier_range",
        ):
            low, high = getattr(self, name)
            if low <= 0.0 or high < low:
                raise ValueError(f"{name} must satisfy 0 < low <= high")
        if self.temperature_noise_std_C < 0.0:
            raise ValueError("temperature_noise_std_C must be non-negative")
        if len(self.drift_noise_std_nm) != 3 or any(v < 0.0 for v in self.drift_noise_std_nm):
            raise ValueError("drift_noise_std_nm must contain three non-negative values")
        labels = [label for label, _ in self.noise_levels]
        if len(set(labels)) != len(labels):
            raise ValueError("noise level labels must be unique")
        if any(scale <= 0.0 for _, scale in self.noise_levels):
            raise ValueError("noise level scales must be positive")
        unknown = set(self.mismatch_mechanisms) - set(MISMATCH_MECHANISMS)
        if unknown:
            raise ValueError(f"Unknown mismatch mechanisms: {sorted(unknown)}")
        if self.output_interval_s <= 0.0:
            raise ValueError("output_interval_s must be positive")

    def split_for(self, protocol_name: str) -> str:
        if protocol_name in self.calibration_protocols:
            return "calibration"
        if protocol_name in self.validation_protocols:
            return "validation"
        if protocol_name in self.test_protocols:
            return "test"
        raise ValueError(f"Protocol {protocol_name!r} is not assigned to a split")

    def noise_scale(self, label: str) -> float:
        for name, scale in self.noise_levels:
            if name == label:
                return float(scale)
        raise ValueError(f"Unknown noise level label: {label!r}")


@dataclass(frozen=True)
class ModelMismatchConfig:
    """One separately configurable model-mismatch mechanism."""

    mechanism: str | None = None
    holder_coupling_strength: float = 0.20
    ambient_amplitude_C: float = 0.12
    ambient_period_1_s: float = 420.0
    ambient_period_2_s: float = 73.0
    ambient_period_2_amplitude_fraction: float = 0.35
    extra_mode_tau_factor: float = 3.0
    extra_mode_sensor_fraction: float = 0.10
    extra_mode_coupling_nm_per_K: tuple[float, float, float] = (0.40, -0.20, 0.10)
    temperature_coupling_fraction_per_K: float = 0.005
    nonthermal_amplitude_nm: tuple[float, float, float] = (0.60, -0.35, 0.15)
    nonthermal_time_constant_s: float = 300.0

    def __post_init__(self) -> None:
        if self.mechanism is not None and self.mechanism not in MISMATCH_MECHANISMS:
            raise ValueError(f"Unknown mismatch mechanism: {self.mechanism!r}")
        if self.holder_coupling_strength < 0.0:
            raise ValueError("holder_coupling_strength must be non-negative")
        if self.ambient_amplitude_C < 0.0:
            raise ValueError("ambient_amplitude_C must be non-negative")
        if self.extra_mode_tau_factor <= 0.0:
            raise ValueError("extra_mode_tau_factor must be positive")
        if self.temperature_coupling_fraction_per_K < 0.0:
            raise ValueError("temperature_coupling_fraction_per_K must be non-negative")
        if self.nonthermal_time_constant_s <= 0.0:
            raise ValueError("nonthermal_time_constant_s must be positive")


def default_mismatch_config(mechanism: str) -> ModelMismatchConfig:
    if mechanism not in MISMATCH_MECHANISMS:
        raise ValueError(f"Unknown mismatch mechanism: {mechanism!r}")
    return ModelMismatchConfig(mechanism=mechanism)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class GroundTruthInstrument:
    """A synthetic instrument with identifiable and (optionally) hidden perturbations."""

    instrument_id: str
    thermal: ThermalConfig
    coupling_matrix_nm_per_K: np.ndarray
    hidden_perturbed: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneralDriftTrajectory:
    """Drift trajectory with an arbitrary number of features.

    The Phase 1 :class:`DriftTrajectory` fixes five features.  Mismatch
    mechanisms add features (an extra slow mode, coupling interactions, or a
    nonthermal creep term), so this lightweight object carries the same public
    displacement/velocity fields while allowing a variable feature count.  It is
    compatible with the Phase 1 interpolation and raster scanner functions,
    which require ``time_s`` and ``displacement_nm``.
    """

    time_s: np.ndarray
    displacement_nm: np.ndarray
    velocity_nm_s: np.ndarray
    theta: np.ndarray
    mode_contributions_nm: np.ndarray
    feature_names: tuple[str, ...]
    coupling_matrix: np.ndarray
    config: Any = None

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.displacement_nm = np.asarray(self.displacement_nm, dtype=float)
        self.velocity_nm_s = np.asarray(self.velocity_nm_s, dtype=float)
        self.theta = np.asarray(self.theta, dtype=float)
        self.mode_contributions_nm = np.asarray(self.mode_contributions_nm, dtype=float)
        n = self.time_s.size
        if self.displacement_nm.shape != (n, 3) or self.velocity_nm_s.shape != (n, 3):
            raise ValueError("displacement and velocity must have shape (n_times, 3)")
        if self.theta.ndim != 2 or self.theta.shape[0] != n:
            raise ValueError("theta must have shape (n_times, n_features)")
        if self.mode_contributions_nm.shape != (n, 3, self.theta.shape[1]):
            raise ValueError("mode_contributions_nm shape does not match theta")

    @property
    def x_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 0]

    @property
    def y_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 1]

    @property
    def z_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 2]

    @property
    def lateral_magnitude_nm(self) -> np.ndarray:
        return np.hypot(self.displacement_nm[:, 0], self.displacement_nm[:, 1])

    @property
    def speed_nm_s(self) -> np.ndarray:
        return np.linalg.norm(self.velocity_nm_s, axis=1)


@dataclass
class GroundTruthRun:
    """Hidden truth for one synthetic run (never passed to calibration)."""

    time_s: np.ndarray
    stage_temperature_C: np.ndarray
    sensor_true_C: np.ndarray
    drift_nm: np.ndarray
    velocity_nm_s: np.ndarray
    theta: np.ndarray
    feature_names: tuple[str, ...]
    coupling_matrix: np.ndarray
    thermal_config: ThermalConfig
    instrument_id: str
    protocol_name: str
    category: str
    hidden_states_C: np.ndarray | None = None
    extra_state_values: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def drift_trajectory(self) -> GeneralDriftTrajectory:
        contributions = (
            self.theta[:, None, :] * self.coupling_matrix[None, :, :]
            if self.theta.shape[1] == self.coupling_matrix.shape[1]
            else np.zeros((self.time_s.size, 3, self.theta.shape[1]))
        )
        return GeneralDriftTrajectory(
            time_s=self.time_s,
            displacement_nm=self.drift_nm,
            velocity_nm_s=self.velocity_nm_s,
            theta=self.theta,
            mode_contributions_nm=contributions,
            feature_names=self.feature_names,
            coupling_matrix=self.coupling_matrix,
        )


@dataclass
class SyntheticRun:
    """Observations plus the hidden truth used only for later evaluation."""

    instrument_id: str
    protocol_name: str
    category: str
    noise_label: str
    split: str
    observation: ObservationDataset
    truth: GroundTruthRun
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SyntheticBenchmark:
    config: SyntheticBenchmarkConfig
    nominal_instrument: InstrumentConfigs
    protocols: dict[str, Any]
    instruments: dict[str, GroundTruthInstrument]
    runs: dict[str, SyntheticRun]

    def key(
        self,
        instrument_id: str,
        protocol_name: str,
        *,
        category: str = "matched",
        noise_label: str = "nominal",
    ) -> str:
        return f"{instrument_id}|{protocol_name}|{category}|{noise_label}"

    def get(
        self,
        instrument_id: str,
        protocol_name: str,
        *,
        category: str = "matched",
        noise_label: str = "nominal",
    ) -> SyntheticRun:
        return self.runs[
            self.key(instrument_id, protocol_name, category=category, noise_label=noise_label)
        ]

    def observations_for(
        self,
        instrument_id: str,
        split: str,
        *,
        category: str = "matched",
        noise_label: str = "nominal",
    ) -> list[tuple[str, ObservationDataset]]:
        """Return only observations for a split; no hidden truth is included."""
        selected: list[tuple[str, ObservationDataset]] = []
        for protocol_name in self.protocols:
            if self.config.split_for(protocol_name) != split:
                continue
            key = self.key(
                instrument_id,
                protocol_name,
                category=category,
                noise_label=noise_label,
            )
            if key in self.runs:
                selected.append((protocol_name, self.runs[key].observation))
        return selected


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
def _stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _sample_multiplier(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _perturb_matrix(
    matrix: np.ndarray, rng: np.random.Generator, low: float, high: float
) -> np.ndarray:
    perturbed = np.asarray(matrix, dtype=float).copy()
    multipliers = np.exp(rng.uniform(np.log(low), np.log(high), size=perturbed.shape))
    return np.where(np.abs(perturbed) > 1.0e-15, perturbed * multipliers, 0.0)


def build_synthetic_instruments(
    nominal: InstrumentConfigs,
    config: SyntheticBenchmarkConfig,
) -> dict[str, GroundTruthInstrument]:
    """Create alternative instruments with fixed, documented seeding."""
    instruments: dict[str, GroundTruthInstrument] = {}
    holder_taus = np.asarray(nominal.thermal.tau_holder_s, dtype=float)
    for index in range(config.n_instruments):
        instrument_id = f"I{index}"
        rng = np.random.default_rng(
            np.random.SeedSequence(_stable_seed(config.random_seed, "instrument", instrument_id))
        )
        tau_holder = holder_taus * np.array(
            [
                _sample_multiplier(
                    rng,
                    config.tau_holder_multiplier_range[0],
                    config.tau_holder_multiplier_range[1],
                )
                for _ in range(4)
            ]
        )
        coupling = _perturb_matrix(
            nominal.thermo_mechanical.matrix,
            rng,
            config.coupling_multiplier_range[0],
            config.coupling_multiplier_range[1],
        )
        hidden_perturbed = bool(
            index != 0 and config.perturb_hidden_in_nuisance_instruments
        )
        tau_frame = float(nominal.thermal.tau_frame_s)
        tau_scanner = float(nominal.thermal.tau_scanner_s)
        frame_gain = float(nominal.thermal.frame_gain)
        scanner_gain = float(nominal.thermal.scanner_gain)
        if hidden_perturbed:
            tau_frame *= _sample_multiplier(
                rng,
                config.tau_hidden_multiplier_range[0],
                config.tau_hidden_multiplier_range[1],
            )
            tau_scanner *= _sample_multiplier(
                rng,
                config.tau_hidden_multiplier_range[0],
                config.tau_hidden_multiplier_range[1],
            )
            frame_gain = float(
                np.clip(
                    frame_gain
                    * rng.uniform(
                        config.gain_multiplier_range[0], config.gain_multiplier_range[1]
                    ),
                    0.05,
                    0.95,
                )
            )
            scanner_gain = float(
                np.clip(
                    scanner_gain
                    * rng.uniform(
                        config.gain_multiplier_range[0], config.gain_multiplier_range[1]
                    ),
                    0.05,
                    0.95,
                )
            )
        thermal = ThermalConfig(
            tau_holder_s=tuple(float(v) for v in tau_holder),
            tau_frame_s=tau_frame,
            tau_scanner_s=tau_scanner,
            frame_gain=frame_gain,
            scanner_gain=scanner_gain,
            ambient_temperature_C=nominal.thermal.ambient_temperature_C,
        )
        instruments[instrument_id] = GroundTruthInstrument(
            instrument_id=instrument_id,
            thermal=thermal,
            coupling_matrix_nm_per_K=coupling,
            hidden_perturbed=hidden_perturbed,
            metadata={
                "tau_holder_multipliers": (tau_holder / holder_taus).tolist(),
                "coupling_multipliers": (
                    np.divide(
                        coupling,
                        nominal.thermo_mechanical.matrix,
                        out=np.zeros_like(coupling),
                        where=np.abs(nominal.thermo_mechanical.matrix) > 1.0e-15,
                    )
                ).tolist(),
            },
        )
    return instruments


# ---------------------------------------------------------------------------
# Forward generation
# ---------------------------------------------------------------------------
def _base_thermal_result(program: Any, thermal_config: ThermalConfig) -> ThermalResult:
    times = np.asarray(program.time_grid(), dtype=float)
    return simulate_thermal_state_space(program, thermal_config, output_times_s=times)


def _result_from_states(
    program: Any,
    thermal_config: ThermalConfig,
    times: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    input_matrix: np.ndarray,
    input_values: np.ndarray,
) -> ThermalResult:
    stage = np.asarray(program.temperature_at(times), dtype=float)
    rates = x @ a.T + input_values @ input_matrix.T
    return ThermalResult(
        time_s=times,
        stage_temperature_C=stage,
        temperatures_C=x + thermal_config.ambient_temperature_C,
        rates_C_per_s=rates,
        phase=np.asarray(program.phase_at(times)),
        config=thermal_config,
        program=program,
        method="benchmark_extended",
    )


def _holder_coupling_matrix(thermal_config: ThermalConfig, strength: float) -> np.ndarray:
    a, _ = thermal_state_space_matrices(thermal_config)
    a = a.copy()
    taus = np.asarray(thermal_config.tau_holder_s, dtype=float)
    base_rates = 1.0 / taus
    pairs = ((0, 1), (1, 3), (3, 2), (2, 0))
    for i, j in pairs:
        rate = strength * 0.25 * (base_rates[i] + base_rates[j])
        a[i, j] += rate
        a[j, i] += rate
        a[i, i] -= rate
        a[j, j] -= rate
    return a


def simulate_ground_truth(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    mismatch: ModelMismatchConfig | None = None,
    instrument_id: str = "I0",
) -> GroundTruthRun:
    """Simulate one ground-truth thermal and drift trajectory.

    The returned hidden states, parameters, and features are for evaluation;
    only separately generated noisy observations may be given to calibration.
    """
    mismatch = mismatch or ModelMismatchConfig()
    mechanism = mismatch.mechanism
    category = "matched" if mechanism is None else f"mismatch_{mechanism}"
    times = np.asarray(program.time_grid(), dtype=float)
    stage = np.asarray(program.temperature_at(times), dtype=float)
    ambient = thermal_config.ambient_temperature_C
    coupling_nominal = np.asarray(coupling_matrix, dtype=float).copy()
    feature_names: list[str] = list(BASE_FEATURE_NAMES)

    base_result = simulate_thermal_state_space(
        program, thermal_config, output_times_s=times
    )
    theta, theta_rate = thermal_features(base_result)
    coupling = coupling_nominal.copy()
    sensor_true = base_result.holder_temperatures_C.copy()
    hidden_states = base_result.temperatures_C.copy()
    extra_state = None

    if mechanism == "holder_coupling":
        a_mod = _holder_coupling_matrix(thermal_config, mismatch.holder_coupling_strength)
        a_base, g_stage = thermal_state_space_matrices(thermal_config)
        x = propagate_linear_system(
            a_mod, g_stage, program, times, ambient_temperature_C=ambient
        )
        result = _result_from_states(
            program,
            thermal_config,
            times,
            x,
            a_mod,
            g_stage.reshape(-1, 1),
            (stage - ambient).reshape(-1, 1),
        )
        theta, theta_rate = thermal_features(result)
        sensor_true = result.holder_temperatures_C.copy()
        hidden_states = result.temperatures_C.copy()
    elif mechanism == "ambient_fluctuation":
        a_base, g_stage = thermal_state_space_matrices(thermal_config)
        g_ambient = np.zeros(6, dtype=float)
        g_ambient[4] = (1.0 - thermal_config.frame_gain) / thermal_config.tau_frame_s
        g_ambient[5] = (1.0 - thermal_config.scanner_gain) / thermal_config.tau_scanner_s

        def ambient_at(t: np.ndarray) -> np.ndarray:
            tt = np.asarray(t, dtype=float)
            return mismatch.ambient_amplitude_C * np.sin(
                2.0 * np.pi * tt / mismatch.ambient_period_1_s
            ) + (
                mismatch.ambient_amplitude_C
                * mismatch.ambient_period_2_amplitude_fraction
                * np.sin(2.0 * np.pi * tt / mismatch.ambient_period_2_s + 0.4)
            )

        g_matrix = np.column_stack([g_stage, g_ambient])
        x = propagate_linear_system_multi(
            a_base,
            g_matrix,
            [lambda t: program.temperature_at(t) - ambient, ambient_at],
            program,
            times,
            ambient_temperature_C=ambient,
        )
        input_values = np.column_stack([stage - ambient, ambient_at(times)])
        result = _result_from_states(
            program, thermal_config, times, x, a_base, g_matrix, input_values
        )
        theta, theta_rate = thermal_features(result)
        sensor_true = result.holder_temperatures_C.copy()
        hidden_states = result.temperatures_C.copy()
    elif mechanism == "extra_slow_mode":
        a_base, g_stage = thermal_state_space_matrices(thermal_config)
        tau_extra = mismatch.extra_mode_tau_factor * max(
            max(thermal_config.tau_holder_s), thermal_config.tau_frame_s
        )
        a_ext = np.zeros((7, 7), dtype=float)
        a_ext[:6, :6] = a_base
        a_ext[6, 6] = -1.0 / tau_extra
        g_ext = np.zeros(7, dtype=float)
        g_ext[:6] = g_stage
        g_ext[6] = 1.0 / tau_extra
        x_full = propagate_linear_system(
            a_ext, g_ext, program, times, ambient_temperature_C=ambient
        )
        x6 = x_full[:, :6]
        extra = x_full[:, 6]
        base_result = _result_from_states(
            program,
            thermal_config,
            times,
            x6,
            a_base,
            g_stage.reshape(-1, 1),
            (stage - ambient).reshape(-1, 1),
        )
        theta_base, theta_rate_base = thermal_features(base_result)
        rates_ext = x_full @ a_ext.T + (stage - ambient)[:, None] * g_ext[None, :]
        theta = np.column_stack([theta_base, extra])
        theta_rate = np.column_stack([theta_rate_base, rates_ext[:, 6]])
        coupling = np.column_stack(
            [
                coupling_nominal,
                np.asarray(mismatch.extra_mode_coupling_nm_per_K, dtype=float),
            ]
        )
        feature_names.append("extra_slow_mode")
        sensor_true = (
            base_result.holder_temperatures_C
            + mismatch.extra_mode_sensor_fraction * extra[:, None]
        )
        hidden_states = np.column_stack([base_result.temperatures_C, extra])
        extra_state = extra.copy()
    elif mechanism == "temperature_dependent_coupling":
        theta_base = theta.copy()
        theta_rate_base = theta_rate.copy()
        theta_mean = theta_base[:, 0]
        factor = mismatch.temperature_coupling_fraction_per_K
        theta = np.column_stack([theta_base, theta_mean[:, None] * theta_base])
        theta_rate = np.column_stack(
            [
                theta_rate_base,
                theta_rate_base[:, 0:1] * theta_base
                + theta_mean[:, None] * theta_rate_base,
            ]
        )
        coupling = np.column_stack([coupling_nominal, factor * coupling_nominal])
        feature_names.extend(f"{name}__times_holder_mean" for name in BASE_FEATURE_NAMES)
    elif mechanism == "nonthermal_drift":
        amplitude = np.asarray(mismatch.nonthermal_amplitude_nm, dtype=float)
        shape = 1.0 - np.exp(-times / mismatch.nonthermal_time_constant_s)
        shape_rate = (
            np.exp(-times / mismatch.nonthermal_time_constant_s)
            / mismatch.nonthermal_time_constant_s
        )
        theta = np.column_stack([theta, shape])
        theta_rate = np.column_stack([theta_rate, shape_rate])
        coupling = np.column_stack([coupling_nominal, amplitude])
        feature_names.append("nonthermal_creep")
    elif mechanism is not None:
        raise ValueError(f"Unsupported mismatch mechanism: {mechanism}")

    if theta.shape[1] != coupling.shape[1]:
        raise RuntimeError("Feature count and coupling matrix width are inconsistent")
    displacement = theta @ coupling.T
    velocity = theta_rate @ coupling.T
    # Verify that the stored contributions reproduce the stored displacement.
    contributions = theta[:, None, :] * coupling[None, :, :]
    if not np.allclose(displacement, contributions.sum(axis=2), rtol=0.0, atol=1.0e-9):
        raise RuntimeError("Ground-truth mode contributions do not sum to displacement")

    return GroundTruthRun(
        time_s=times,
        stage_temperature_C=stage,
        sensor_true_C=sensor_true,
        drift_nm=displacement,
        velocity_nm_s=velocity,
        theta=theta,
        feature_names=tuple(feature_names),
        coupling_matrix=coupling,
        thermal_config=thermal_config,
        instrument_id=instrument_id,
        protocol_name=program.name,
        category=category,
        hidden_states_C=hidden_states,
        extra_state_values=extra_state,
        metadata={
            "mechanism": mechanism,
            "category": category,
            "feature_count": int(theta.shape[1]),
        },
    )


# ---------------------------------------------------------------------------
# Observations and benchmark assembly
# ---------------------------------------------------------------------------
def generate_noisy_observations(
    truth: GroundTruthRun,
    *,
    temperature_noise_std_C: float,
    drift_noise_std_nm: Sequence[float],
    noise_scale: float,
    random_seed: int,
    ambient_temperature_C: float,
) -> ObservationDataset:
    """Add independent Gaussian measurement noise to a ground-truth run.

    Only the noisy measurements are returned.  The returned run metadata does
    not contain the ground-truth parameters or states.
    """
    times = truth.time_s
    rng = np.random.default_rng(
        np.random.SeedSequence(_stable_seed(random_seed, truth.instrument_id, truth.protocol_name))
    )
    temp_children = rng.spawn(2)
    temp_rng = np.random.default_rng(temp_children[0])
    drift_rng = np.random.default_rng(temp_children[1])
    temp_sigma = float(temperature_noise_std_C) * float(noise_scale)
    drift_sigma = np.asarray(drift_noise_std_nm, dtype=float) * float(noise_scale)
    temp_values = truth.sensor_true_C + temp_rng.normal(0.0, temp_sigma, size=truth.sensor_true_C.shape)
    drift_values = truth.drift_nm + drift_rng.normal(
        0.0, drift_sigma, size=truth.drift_nm.shape
    )
    temperature = TemperatureObservation(
        time_s=times.copy(),
        sensor_indices=(0, 1, 2, 3),
        values_C=temp_values,
        sigma_C=np.full_like(temp_values, temp_sigma),
        mask=np.ones_like(temp_values, dtype=bool),
        bias_C=np.zeros(4, dtype=float),
    )
    drift = DriftObservation(
        time_s=times.copy(),
        axes=AXIS_NAMES,
        values_nm=drift_values,
        sigma_nm=np.tile(drift_sigma, (times.size, 1)),
        mask=np.ones_like(drift_values, dtype=bool),
        bias_nm=np.zeros(3, dtype=float),
        reference_time_s=0.0,
        mode="instantaneous",
        sign_convention=SignConvention(source="sampling_coordinate"),
    )
    return ObservationDataset(
        run_id=f"{truth.instrument_id}_{truth.protocol_name}_{truth.category}",
        protocol_name=truth.protocol_name,
        temperature=temperature,
        drift=drift,
        metadata={
            "ambient_temperature_C": float(ambient_temperature_C),
            "temperature_noise_std_C": temp_sigma,
            "drift_noise_std_nm": drift_sigma.tolist(),
            "noise_scale": float(noise_scale),
            "random_seed": int(random_seed),
            "drift_reference_time_s": 0.0,
            "data_availability_mode": "A",
            "is_synthetic": True,
        },
    )


def build_synthetic_benchmark(
    config: SyntheticBenchmarkConfig,
    nominal_instrument: InstrumentConfigs,
    *,
    protocols: Mapping[str, Any] | None = None,
) -> SyntheticBenchmark:
    """Build the complete matched and model-mismatch benchmark.

    Protocol splits are deterministic and are never random timestamp splits.
    The test protocols are generated and held out from calibration.
    """
    protocols = (
        build_benchmark_protocols(
            initial_temperature_C=nominal_instrument.thermal.ambient_temperature_C,
            output_interval_s=config.output_interval_s,
        )
        if protocols is None
        else dict(protocols)
    )
    for protocol_name in (
        set(config.calibration_protocols)
        | set(config.validation_protocols)
        | set(config.test_protocols)
    ):
        if protocol_name not in protocols:
            raise ValueError(f"Protocol {protocol_name!r} is not defined")
    all_instruments = build_synthetic_instruments(nominal_instrument, config)
    primary_id = config.primary_instrument_id
    if primary_id not in all_instruments:
        raise ValueError("primary_instrument_id is not among generated instruments")
    runs: dict[str, SyntheticRun] = {}
    noise_labels = {label for label, _ in config.noise_levels}

    def add_run(
        instrument_id: str,
        protocol_name: str,
        truth: GroundTruthRun,
        noise_label: str,
    ) -> None:
        noise_scale = config.noise_scale(noise_label)
        observation = generate_noisy_observations(
            truth,
            temperature_noise_std_C=config.temperature_noise_std_C,
            drift_noise_std_nm=config.drift_noise_std_nm,
            noise_scale=noise_scale,
            random_seed=_stable_seed(
                config.random_seed, "observation", instrument_id, protocol_name, truth.category, noise_label
            ),
            ambient_temperature_C=nominal_instrument.thermal.ambient_temperature_C,
        )
        key = f"{instrument_id}|{protocol_name}|{truth.category}|{noise_label}"
        if key in runs:
            raise RuntimeError(f"Duplicate synthetic run key: {key}")
        runs[key] = SyntheticRun(
            instrument_id=instrument_id,
            protocol_name=protocol_name,
            category=truth.category,
            noise_label=noise_label,
            split=config.split_for(protocol_name),
            observation=observation,
            truth=truth,
            metadata={
                "split": config.split_for(protocol_name),
                "instrument_hidden_perturbed": all_instruments[instrument_id].hidden_perturbed,
            },
        )

    for instrument_id, instrument in all_instruments.items():
        for protocol_name, program in protocols.items():
            truth = simulate_ground_truth(
                program,
                instrument.thermal,
                instrument.coupling_matrix_nm_per_K,
                instrument_id=instrument_id,
            )
            add_run(instrument_id, protocol_name, truth, "nominal")
        if instrument_id == primary_id:
            for noise_label in sorted(noise_labels - {"nominal"}):
                for protocol_name, program in protocols.items():
                    # Generate the truth once per protocol; observations get a
                    # different seed only through noise_label.
                    truth = simulate_ground_truth(
                        program,
                        instrument.thermal,
                        instrument.coupling_matrix_nm_per_K,
                        instrument_id=instrument_id,
                    )
                    add_run(instrument_id, protocol_name, truth, noise_label)

    primary = all_instruments[primary_id]
    for mechanism in config.mismatch_mechanisms:
        mismatch = default_mismatch_config(mechanism)
        for protocol_name, program in protocols.items():
            truth = simulate_ground_truth(
                program,
                primary.thermal,
                primary.coupling_matrix_nm_per_K,
                mismatch=mismatch,
                instrument_id=primary_id,
            )
            add_run(primary_id, protocol_name, truth, "nominal")

    return SyntheticBenchmark(
        config=config,
        nominal_instrument=nominal_instrument,
        protocols=protocols,
        instruments=all_instruments,
        runs=runs,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def export_synthetic_benchmark(benchmark: SyntheticBenchmark, output_dir: str | Path) -> dict[str, Any]:
    """Write machine-readable protocol, observation, truth, and split files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocols_dir = output_dir / "protocols"
    protocols_dir.mkdir(parents=True, exist_ok=True)
    protocol_rows: list[dict[str, Any]] = []
    for name, program in benchmark.protocols.items():
        times = np.asarray(program.time_grid(), dtype=float)
        frame = pd.DataFrame(
            {
                "protocol_name": name,
                "time_s": times,
                "phase": program.phase_at(times),
                "stage_temperature_C": program.temperature_at(times),
            }
        )
        frame.to_csv(protocols_dir / f"{name}_temperature_program.csv", index=False)
        protocol_rows.append(
            {
                "protocol_name": name,
                "split": benchmark.config.split_for(name),
                "total_duration_s": float(program.total_duration_s),
                "stage_peak_C": float(np.max(program.temperature_at(times))),
                "stage_min_C": float(np.min(program.temperature_at(times))),
                "split_policy": "complete runs; no random timestamp splitting",
            }
        )
    pd.DataFrame(protocol_rows).to_csv(output_dir / "protocols.csv", index=False)
    (output_dir / "splits.json").write_text(
        json.dumps(
            {
                "calibration_protocols": list(benchmark.config.calibration_protocols),
                "validation_protocols": list(benchmark.config.validation_protocols),
                "test_protocols": list(benchmark.config.test_protocols),
                "split_unit": "complete protocol run",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    instrument_payload = {
        instrument_id: {
            "thermal": instrument.thermal.to_dict(),
            "coupling_matrix_nm_per_K": instrument.coupling_matrix_nm_per_K.tolist(),
            "hidden_perturbed": instrument.hidden_perturbed,
            "metadata": instrument.metadata,
        }
        for instrument_id, instrument in benchmark.instruments.items()
    }
    (output_dir / "ground_truth_instruments.json").write_text(
        json.dumps(_jsonable(instrument_payload), indent=2) + "\n", encoding="utf-8"
    )
    observation_dir = output_dir / "observations"
    truth_dir = output_dir / "ground_truth"
    rows: list[dict[str, Any]] = []
    for key, run in benchmark.runs.items():
        safe = (
            run.instrument_id.replace("/", "_")
            + "__"
            + run.protocol_name
            + "__"
            + run.category
            + "__"
            + run.noise_label
        )
        obs_dir = observation_dir / run.category / run.instrument_id
        obs_dir.mkdir(parents=True, exist_ok=True)
        obs = run.observation
        temperature = obs.temperature
        drift = obs.drift
        if temperature is not None:
            np.savez_compressed(
                obs_dir / f"{run.protocol_name}__{run.noise_label}.npz",
                time_s=temperature.time_s,
                sensor_values_C=temperature.values_C,
                sensor_sigma_C=temperature.sigma_C,
                sensor_mask=temperature.mask,
                sensor_indices=np.asarray(temperature.sensor_indices, dtype=int),
                ambient_temperature_C=np.asarray(
                    obs.metadata.get("ambient_temperature_C", np.nan), dtype=float
                ),
            )
        if drift is not None and temperature is None:
            np.savez_compressed(
                obs_dir / f"{run.protocol_name}__{run.noise_label}.npz",
                time_s=drift.time_s,
                drift_values_nm=drift.values_nm,
                drift_sigma_nm=drift.sigma_nm,
                drift_mask=drift.mask,
                drift_axes=np.asarray(drift.axes, dtype=str),
            )
        elif drift is not None:
            # Add drift arrays to the same observation archive.
            with np.load(obs_dir / f"{run.protocol_name}__{run.noise_label}.npz") as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays.update(
                {
                    "drift_time_s": drift.time_s,
                    "drift_values_nm": drift.values_nm,
                    "drift_sigma_nm": drift.sigma_nm,
                    "drift_mask": drift.mask,
                    "drift_axes": np.asarray(drift.axes, dtype=str),
                }
            )
            np.savez_compressed(
                obs_dir / f"{run.protocol_name}__{run.noise_label}.npz", **arrays
            )
        truth_path = truth_dir / run.category / run.instrument_id / f"{run.protocol_name}__{run.noise_label}.npz"
        truth_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            truth_path,
            time_s=run.truth.time_s,
            sensor_true_C=run.truth.sensor_true_C,
            drift_nm=run.truth.drift_nm,
            velocity_nm_s=run.truth.velocity_nm_s,
            theta=run.truth.theta,
            feature_names=np.asarray(run.truth.feature_names, dtype=str),
            coupling_matrix=run.truth.coupling_matrix,
            stage_temperature_C=run.truth.stage_temperature_C,
        )
        rows.append(
            {
                "key": key,
                "instrument_id": run.instrument_id,
                "protocol_name": run.protocol_name,
                "category": run.category,
                "noise_label": run.noise_label,
                "split": run.split,
                "n_samples": int(run.truth.time_s.size),
                "hidden_perturbed": run.metadata["instrument_hidden_perturbed"],
                "observation_file": str(
                    (obs_dir / f"{run.protocol_name}__{run.noise_label}.npz").relative_to(output_dir)
                ),
                "truth_file": str(truth_path.relative_to(output_dir)),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "run_index.csv", index=False)
    manifest = {
        "benchmark_kind": "synthetic_inverse_problem",
        "config": asdict(benchmark.config),
        "protocols": list(benchmark.protocols),
        "instruments": list(benchmark.instruments),
        "n_runs": len(benchmark.runs),
        "matched_runs": int(sum(run.category == "matched" for run in benchmark.runs.values())),
        "mismatch_runs": int(sum(run.category.startswith("mismatch_") for run in benchmark.runs.values())),
        "inverse_crime_categories": ["matched", "model_mismatch"],
        "hidden_truth_policy": (
            "Ground-truth parameters, states, and features are written separately and are "
            "not part of any ObservationDataset passed to a calibration routine."
        ),
    }
    (output_dir / "benchmark_manifest.json").write_text(
        json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8"
    )
    return manifest
