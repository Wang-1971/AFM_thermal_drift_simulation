"""Phase 2 state-space verification tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.drift_model import DriftModelConfig, compute_drift
from src.state_space import (
    equivalence_to_phase1,
    feature_matrix,
    simulate_holder_state_space,
    simulate_thermal_state_space,
    state_space_model,
    temperature_observation_matrix,
    thermal_features_from_states,
    thermal_state_space_matrices,
)


def test_state_space_reproduces_phase1_ode(instrument, fast_program):
    result = equivalence_to_phase1(fast_program, instrument.thermal)
    assert result["max_abs_temperature_difference_C"] < 1.0e-5
    assert result["max_abs_feature_difference_K"] < 1.0e-5
    assert result["max_abs_rate_difference_C_per_s"] < 1.0e-6


def test_state_space_matrix_shapes_and_initial_condition(instrument, fast_program):
    a, g = thermal_state_space_matrices(instrument.thermal)
    assert a.shape == (6, 6)
    assert g.shape == (6,)
    assert np.all(np.linalg.eigvals(a) < 0.0)
    assert np.allclose(g[4:], 0.0)
    result = simulate_thermal_state_space(fast_program, instrument.thermal)
    assert np.allclose(result.temperatures_C[0], instrument.thermal.ambient_temperature_C)
    assert result.temperatures_C.shape == (fast_program.time_grid().size, 6)


def test_feature_matrix_and_drift_operator_match_phase1(instrument, fast_program):
    result = simulate_thermal_state_space(fast_program, instrument.thermal)
    x = result.temperatures_C - instrument.thermal.ambient_temperature_C
    features = thermal_features_from_states(x)
    drift = compute_drift(result, instrument.thermo_mechanical)
    assert np.allclose(features, drift.theta)
    assert np.allclose(
        feature_matrix(),
        np.array(
            [
                [0.25, 0.25, 0.25, 0.25, 0.0, 0.0],
                [-0.5, 0.5, -0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, -0.5, -0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    assert drift.displacement_nm.shape == (x.shape[0], 3)


def test_observation_operators_do_not_expose_unobserved_states(instrument):
    c_t = temperature_observation_matrix((0, 2))
    assert c_t.shape == (2, 6)
    assert np.allclose(c_t[:, 4:], 0.0)
    axes = instrument.thermo_mechanical.matrix
    model = state_space_model(instrument.thermal, instrument.thermo_mechanical)
    assert model["C_d"].shape == (3, 6)
    assert np.allclose(model["C_d"], axes @ feature_matrix())


def test_holder_simulation_is_a_restriction_of_the_full_model(instrument, fast_program):
    full = simulate_thermal_state_space(fast_program, instrument.thermal)
    holders = simulate_holder_state_space(
        fast_program, instrument.thermal, output_times_s=fast_program.time_grid()
    )
    assert np.allclose(
        holders + instrument.thermal.ambient_temperature_C,
        full.holder_temperatures_C,
        atol=1.0e-7,
    )


def test_invalid_state_space_configuration_is_rejected():
    from src.thermal_model import ThermalConfig

    with pytest.raises(ValueError):
        ThermalConfig(tau_holder_s=(0.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        ThermalConfig(tau_frame_s=-1.0)
