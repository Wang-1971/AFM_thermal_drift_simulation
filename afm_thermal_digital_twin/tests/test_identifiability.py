"""Phase 2 structural and practical identifiability tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.coupling_identification import (
    CouplingIdentificationConfig,
    FeatureTrajectory,
    estimate_coupling,
    feature_trajectory_from_thermal,
)
from src.state_space import feature_correlation
from src.drift_model import DriftModelConfig, compute_drift
from src.identifiability import (
    IdentifiabilityConfig,
    build_structural_parameterization,
    fisher_analysis,
    gain_coupling_scaling_equivalence,
    hidden_mode_label_swap_equivalence,
)
from src.observation_model import (
    DriftObservation,
    generate_temperature_observation,
)
from src.state_space import simulate_thermal_state_space
from src.synthetic_benchmark import SyntheticBenchmarkConfig, build_synthetic_benchmark
from src.thermal_identification import hidden_state_holder_output_sensitivity


def _drift_observation(thermal, B, reference_time_s=None):
    drift = compute_drift(
        thermal,
        DriftModelConfig(tuple(tuple(float(v) for v in row) for row in B)),
    )
    return DriftObservation(
        time_s=drift.time_s,
        axes=("x", "y", "z"),
        values_nm=drift.displacement_nm,
        sigma_nm=np.ones_like(drift.displacement_nm),
        mask=np.ones_like(drift.displacement_nm, dtype=bool),
        bias_nm=np.zeros(3),
        reference_time_s=reference_time_s,
    )


def test_exact_gain_coupling_scaling_degeneracy(instrument, fast_program):
    frame = gain_coupling_scaling_equivalence(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        hidden="frame",
        scale=1.2,
    )
    scanner = gain_coupling_scaling_equivalence(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        hidden="scanner",
        scale=0.7,
    )
    assert frame["verified"]
    assert scanner["verified"]
    assert frame["max_abs_drift_difference_nm"] < 1.0e-8
    assert scanner["max_abs_drift_difference_nm"] < 1.0e-8


def test_hidden_mode_label_interchangeability(instrument, fast_program):
    result = hidden_mode_label_swap_equivalence(
        fast_program, instrument.thermal, instrument.thermo_mechanical.matrix
    )
    assert result["verified"]
    assert result["max_abs_drift_difference_nm"] < 1.0e-8
    assert result["max_abs_holder_temperature_difference_C"] < 1.0e-10


def test_rank_deficient_thermal_feature_matrix_is_detected(instrument, fast_program):
    thermal = simulate_thermal_state_space(fast_program, instrument.thermal)
    features = feature_trajectory_from_thermal(thermal)
    theta = features.theta.copy()
    theta[:, 2] = theta[:, 1]  # duplicate NS difference column
    deficient = FeatureTrajectory(features.time_s, theta)
    rank_info = feature_correlation(deficient.theta)
    assert rank_info["rank"] < 5
    drift = _drift_observation(thermal, instrument.thermo_mechanical.matrix)
    estimated = estimate_coupling(
        [drift],
        ["P1"],
        {"P1": deficient},
        config=CouplingIdentificationConfig(method="wls"),
    )
    assert estimated.rank_by_axis["x"] < 5
    assert estimated.covariance_by_axis["x"] is None
    assert any("Rank-deficient" in warning for warning in estimated.warnings)


def test_hidden_state_holder_output_sensitivity_is_zero(instrument, fast_program):
    check = hidden_state_holder_output_sensitivity(
        fast_program, instrument.thermal, sensor_indices=(0, 1, 2, 3)
    )
    assert check["all_zero_within_1e-12"]
    assert all(value <= 1.0e-12 for value in check["max_abs_holder_output_derivative_C_per_parameter"].values())


def test_singular_structural_fim_is_not_inverted(instrument, fast_program):
    thermal = simulate_thermal_state_space(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    temp_obs = generate_temperature_observation(
        thermal,
        times_s=thermal.time_s,
        noise_std_C=0.035,
        random_seed=1,
    )
    drift_obs = DriftObservation(
        time_s=drift.time_s,
        axes=("x", "y", "z"),
        values_nm=drift.displacement_nm,
        sigma_nm=np.ones_like(drift.displacement_nm),
        mask=np.ones_like(drift.displacement_nm, dtype=bool),
        bias_nm=np.zeros(3),
        reference_time_s=0.0,
    )
    parameterization = build_structural_parameterization(
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        sensor_bias_C=np.zeros(4),
    )
    from src.observation_model import ObservationDataset

    dataset = ObservationDataset(
        run_id="test",
        protocol_name="fast",
        temperature=temp_obs,
        drift=drift_obs,
    )
    result = fisher_analysis(
        [dataset],
        ["fast"],
        {"fast": fast_program},
        parameterization,
        config=IdentifiabilityConfig(analysis_type="structural"),
    )
    assert result.rank < len(result.parameter_names)
    assert result.covariance_u is None
    assert all(interval is None for interval in result.confidence_intervals)
    assert result.metadata["confidence_interval_note"].startswith("Intervals are local")


def test_protocol_split_is_run_level_and_observation_has_no_hidden_truth():
    config = SyntheticBenchmarkConfig(
        n_instruments=1,
        noise_levels=(("nominal", 1.0),),
        mismatch_mechanisms=(),
    )
    from src.configuration import load_instrument_configs
    from src.phase2_protocols import build_benchmark_protocols

    instrument = load_instrument_configs("configs/instrument.yaml")
    benchmark = build_synthetic_benchmark(
        config, instrument, protocols=build_benchmark_protocols()
    )
    assert not (
        set(config.calibration_protocols) & set(config.test_protocols)
    )
    assert not (
        set(config.calibration_protocols) & set(config.validation_protocols)
    )
    calibration = benchmark.observations_for("I0", "calibration")
    test = benchmark.observations_for("I0", "test")
    assert {name for name, _ in calibration} == set(config.calibration_protocols)
    assert {name for name, _ in test} == set(config.test_protocols)
    for _, observation in calibration:
        assert not hasattr(observation, "truth")
        assert "thermal_config" not in observation.metadata
        assert "coupling_matrix" not in observation.metadata
    assert hasattr(benchmark.get("I0", config.test_protocols[0]), "truth")
    assert benchmark.get("I0", config.test_protocols[0]).truth is not None


def test_parameter_identifiability_result_does_not_claim_global_proof(instrument, fast_program):
    # A compact practical check: the local FIM metadata carries the required
    # local/global distinction, and the result is explicit about its scope.
    thermal = simulate_thermal_state_space(fast_program, instrument.thermal)
    from src.observation_model import generate_temperature_observation

    temp_obs = generate_temperature_observation(
        thermal, times_s=thermal.time_s, noise_std_C=0.035, random_seed=2
    )
    from src.identifiability import build_practical_parameterization

    parameterization = build_practical_parameterization(
        instrument.thermal, instrument.thermo_mechanical.matrix
    )
    from src.observation_model import ObservationDataset

    result = fisher_analysis(
        [ObservationDataset("local", "fast", temp_obs, None)],
        ["fast"],
        {"fast": fast_program},
        parameterization,
        config=IdentifiabilityConfig(include_drift=False),
    )
    assert "not global identifiability proofs" in result.metadata["confidence_interval_note"].lower()
    assert result.metadata["fim_definition"].startswith("F = J^T")
