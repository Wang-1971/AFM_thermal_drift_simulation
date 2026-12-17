"""Tests for the thermo-mechanical XYZ drift model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.drift_model import (
    DriftModelConfig,
    compute_drift,
    drift_at_times,
    drift_reversal_diagnostics,
    relative_drift,
    thermal_features,
    velocity_at_times,
)
from src.temperature_program import TemperatureProgramConfig
from src.thermal_model import simulate_thermal


def test_constant_ambient_temperature_produces_zero_drift(instrument):
    program = TemperatureProgramConfig(
        name="constant_ambient",
        initial_temperature_C=25.0,
        target_temperature_C=25.0,
        heating_duration_s=30.0,
        holding_duration_s=30.0,
        cooling_duration_s=30.0,
        recovery_duration_s=30.0,
        output_interval_s=1.0,
    )
    thermal = simulate_thermal(program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    assert np.allclose(drift.displacement_nm, 0.0)
    assert np.allclose(drift.velocity_nm_s, 0.0)
    assert np.allclose(drift.theta, 0.0)


def test_zero_coupling_produces_zero_displacement_even_for_warm_holders(
    instrument, fast_program
):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, DriftModelConfig.zero())
    assert np.allclose(drift.displacement_nm, 0.0)
    assert drift.theta.max() > 1.0  # the thermal excitation is not zero


def test_feature_definition_and_contribution_sum(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    theta, theta_rate = thermal_features(thermal)
    assert np.allclose(drift.theta, theta)
    assert np.allclose(
        drift.mode_contributions_nm.sum(axis=2),
        drift.displacement_nm,
    )
    assert np.allclose(drift.velocity_nm_s, theta_rate @ instrument.thermo_mechanical.matrix.T)
    assert drift.displacement_nm[0].tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_analytic_velocity_agrees_with_finite_difference(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    # Smooth interior point away from stage-boundary kinks.
    idx = 250
    dt = thermal.time_s[idx + 1] - thermal.time_s[idx]
    finite_difference = (
        drift.displacement_nm[idx + 1] - drift.displacement_nm[idx - 1]
    ) / (2.0 * dt)
    assert np.allclose(drift.velocity_nm_s[idx], finite_difference, atol=2.0e-2)


def test_absolute_and_scan_start_relative_displacement_are_distinct(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    scan_start = fast_program.phase_start_time("holding")
    relative = relative_drift(drift, scan_start)
    at_start = drift_at_times(drift, np.array([scan_start]))[0]
    assert np.allclose(relative[0], -at_start, atol=1.0e-12)
    assert np.linalg.norm(at_start) > 1.0
    assert relative[0].tolist() == pytest.approx([-at_start[0], -at_start[1], -at_start[2]], abs=1.0e-12)
    assert not np.allclose(relative[-1], drift.displacement_nm[-1])


def test_drift_reversals_are_detected(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    diagnostics = drift_reversal_diagnostics(drift)
    counts = [
        diagnostics["axes"][axis]["number_of_velocity_sign_reversals"]
        for axis in ("x", "y", "z")
    ]
    assert sum(counts) > 0
    assert diagnostics["max_speed_nm_s"] > 0.0
    assert all(np.isfinite(v) for v in counts)


def test_velocity_interpolation_and_time_validation(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    drift = compute_drift(thermal, instrument.thermo_mechanical)
    requested = np.array([0.0, 50.5, 200.0, 1860.0])
    velocity = velocity_at_times(drift, requested)
    assert velocity.shape == (4, 3)
    with pytest.raises(ValueError):
        velocity_at_times(drift, np.array([-1.0, 10.0]))
    with pytest.raises(ValueError):
        drift_at_times(drift, np.array([2000.0]))


def test_coupling_matrix_validation():
    with pytest.raises(ValueError):
        DriftModelConfig(coupling_matrix_nm_per_K=((1.0, 2.0), (3.0, 4.0)))
    with pytest.raises(ValueError):
        DriftModelConfig(
            coupling_matrix_nm_per_K=(
                (1.0, 2.0, 3.0, 4.0, 5.0),
                (1.0, 2.0, 3.0, 4.0, np.nan),
                (1.0, 2.0, 3.0, 4.0, 5.0),
            )
        )
    config = DriftModelConfig()
    assert config.matrix.shape == (3, 5)
