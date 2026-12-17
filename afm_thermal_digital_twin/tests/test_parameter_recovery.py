"""Phase 2 parameter-recovery tests under identifiable conditions."""

from __future__ import annotations

import numpy as np
import pytest

from src.coupling_identification import (
    CouplingIdentificationConfig,
    feature_trajectory_from_thermal,
    estimate_coupling,
)
from src.drift_model import DriftModelConfig, compute_drift
from src.observation_model import (
    DriftObservation,
    TemperatureObservation,
    generate_drift_observation,
    generate_temperature_observation,
)
from src.synthetic_benchmark import (
    generate_noisy_observations,
    simulate_ground_truth,
)
from src.state_space import simulate_thermal_state_space
from src.temperature_program import TemperatureProgramConfig
from src.thermal_identification import (
    ThermalIdentificationConfig,
    identify_holder_time_constants,
)
from src.thermal_model import ThermalConfig


def _short_program(name: str = "short") -> TemperatureProgramConfig:
    return TemperatureProgramConfig(
        name=name,
        initial_temperature_C=25.0,
        target_temperature_C=40.0,
        heating_duration_s=20.0,
        holding_duration_s=40.0,
        cooling_duration_s=10.0,
        recovery_duration_s=20.0,
        output_interval_s=1.0,
    )


def _temperature_observation(program, config, sensor_indices=(0, 1, 2, 3)):
    thermal = simulate_thermal_state_space(program, config)
    return generate_temperature_observation(
        thermal,
        times_s=thermal.time_s,
        sensor_indices=sensor_indices,
        noise_std_C=0.0,
        random_seed=11,
    )


def test_noise_free_holder_time_constant_recovery(instrument):
    program = _short_program()
    observation = _temperature_observation(program, instrument.thermal)
    result = identify_holder_time_constants(
        [observation],
        ["short"],
        {"short": program},
        instrument.thermal,
        config=ThermalIdentificationConfig(
            start_factors=(0.8, 1.2), max_nfev=150
        ),
    )
    assert result.success
    assert np.allclose(result.tau_hat_s, instrument.thermal.tau_holder_s, rtol=1.0e-5)
    assert len(result.per_start) == 2
    assert result.residual_statistics["rms_C"] < 1.0e-8


def test_missing_sensor_leaves_its_time_constant_unidentified(instrument):
    program = _short_program()
    observation = _temperature_observation(
        program, instrument.thermal, sensor_indices=(0, 1, 3)
    )
    result = identify_holder_time_constants(
        [observation],
        ["short"],
        {"short": program},
        instrument.thermal,
        config=ThermalIdentificationConfig(start_factors=(1.0,)),
    )
    assert result.success
    assert result.active_tau_indices == (0, 1, 3)
    assert result.tau_hat_s[2] == pytest.approx(instrument.thermal.tau_holder_s[2])
    assert result.tau_hat_s[0] == pytest.approx(instrument.thermal.tau_holder_s[0], rel=1.0e-4)
    assert result.tau_hat_s[1] == pytest.approx(instrument.thermal.tau_holder_s[1], rel=1.0e-4)


def test_coupling_recovery_from_full_rank_excitation(instrument, fast_program, slow_program):
    programs = {"fast": fast_program, "slow": slow_program}
    features = {}
    observations = []
    for name, program in programs.items():
        thermal = simulate_thermal_state_space(program, instrument.thermal)
        features[name] = feature_trajectory_from_thermal(thermal)
        trajectory = compute_drift(thermal, instrument.thermo_mechanical)
        observations.append(
            generate_drift_observation(
                trajectory,
                times_s=trajectory.time_s,
                axes=("x", "y", "z"),
                noise_std_nm=(0.0, 0.0, 0.0),
                random_seed=3,
                reference_time_s=0.0,
            )
        )
    result = estimate_coupling(
        observations,
        ["fast", "slow"],
        features,
        config=CouplingIdentificationConfig(method="wls"),
    )
    assert result.success
    assert all(result.rank_by_axis[axis] == 5 for axis in ("x", "y", "z"))
    assert np.allclose(
        result.coupling_nm_per_K, instrument.thermo_mechanical.matrix, atol=1.0e-7
    )


def test_relative_drift_reference_offset_is_handled(instrument, fast_program):
    thermal = simulate_thermal_state_space(fast_program, instrument.thermal)
    trajectory = compute_drift(thermal, instrument.thermo_mechanical)
    reference_time = 300.0
    reference_value = compute_drift(
        simulate_thermal_state_space(
            fast_program,
            instrument.thermal,
            output_times_s=np.array([reference_time]),
        ),
        instrument.thermo_mechanical,
    ).displacement_nm[0]
    values = trajectory.displacement_nm - reference_value[None, :]
    observation = DriftObservation(
        time_s=trajectory.time_s,
        axes=("x", "y", "z"),
        values_nm=values,
        sigma_nm=np.ones((trajectory.time_s.size, 3)),
        mask=np.ones((trajectory.time_s.size, 3), dtype=bool),
        bias_nm=np.zeros(3),
        reference_time_s=reference_time,
        mode="instantaneous",
    )
    features = {"fast": feature_trajectory_from_thermal(thermal)}
    result = estimate_coupling(
        [observation],
        ["fast"],
        features,
        config=CouplingIdentificationConfig(method="wls"),
    )
    assert np.allclose(
        result.coupling_nm_per_K, instrument.thermo_mechanical.matrix, atol=1.0e-6
    )
    design = result.design_by_axis["x"]
    reference_row = int(np.argmin(np.abs(trajectory.time_s - reference_time)))
    assert np.allclose(design[reference_row], 0.0, atol=1.0e-10)


def test_xy_only_fit_does_not_claim_z_identification(instrument, fast_program):
    thermal = simulate_thermal_state_space(fast_program, instrument.thermal)
    trajectory = compute_drift(thermal, instrument.thermo_mechanical)
    xy = DriftObservation(
        time_s=trajectory.time_s,
        axes=("x", "y"),
        values_nm=trajectory.displacement_nm[:, :2],
        sigma_nm=np.ones((trajectory.time_s.size, 2)),
        mask=np.ones((trajectory.time_s.size, 2), dtype=bool),
        bias_nm=np.zeros(2),
        reference_time_s=0.0,
    )
    result = estimate_coupling(
        [xy],
        ["fast"],
        {"fast": feature_trajectory_from_thermal(thermal)},
        config=CouplingIdentificationConfig(method="wls"),
    )
    assert result.estimated_axes == ("x", "y")
    assert result.unobserved_axes == ("z",)
    assert np.isnan(result.coupling_nm_per_K[2, :]).all()
    assert any("not identified" in warning for warning in result.warnings)


def test_optimizer_failure_is_flagged_not_fabricated(instrument, monkeypatch):
    program = _short_program()
    observation = _temperature_observation(program, instrument.thermal)

    def fail(*args, **kwargs):
        raise RuntimeError("simulated optimizer failure")

    import src.thermal_identification as thermal_identification

    monkeypatch.setattr(thermal_identification, "least_squares", fail)
    result = thermal_identification.identify_holder_time_constants(
        [observation],
        ["short"],
        {"short": program},
        instrument.thermal,
        config=ThermalIdentificationConfig(start_factors=(1.0,)),
    )
    assert not result.success
    assert "failed" in result.convergence["message"].lower()
    assert result.residual_statistics["n"] == 0
    assert result.metadata["note"] == "failed calibration; fallback values are nominal, not estimates"


def test_synthetic_observations_are_reproducible(instrument, fast_program):
    truth = simulate_ground_truth(
        fast_program, instrument.thermal, instrument.thermo_mechanical.matrix
    )
    first = generate_noisy_observations(
        truth,
        temperature_noise_std_C=0.05,
        drift_noise_std_nm=(0.5, 0.5, 0.2),
        noise_scale=1.0,
        random_seed=12345,
        ambient_temperature_C=instrument.thermal.ambient_temperature_C,
    )
    second = generate_noisy_observations(
        truth,
        temperature_noise_std_C=0.05,
        drift_noise_std_nm=(0.5, 0.5, 0.2),
        noise_scale=1.0,
        random_seed=12345,
        ambient_temperature_C=instrument.thermal.ambient_temperature_C,
    )
    assert np.array_equal(first.temperature.values_C, second.temperature.values_C)
    assert np.array_equal(first.drift.values_nm, second.drift.values_nm)
    other = generate_noisy_observations(
        truth,
        temperature_noise_std_C=0.05,
        drift_noise_std_nm=(0.5, 0.5, 0.2),
        noise_scale=1.0,
        random_seed=54321,
        ambient_temperature_C=instrument.thermal.ambient_temperature_C,
    )
    assert not np.array_equal(first.temperature.values_C, other.temperature.values_C)


def test_positive_time_constants_and_admissible_bound_configuration():
    with pytest.raises(ValueError):
        ThermalConfig(tau_holder_s=(-1.0, 2.0, 3.0, 4.0))
    with pytest.raises(ValueError):
        ThermalConfig(frame_gain=1.2)
    with pytest.raises(ValueError):
        ThermalIdentificationConfig(start_factors=())
    with pytest.raises(ValueError):
        ThermalIdentificationConfig(tau_bounds_factor=(2.0, 1.0))
