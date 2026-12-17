"""Tests for the six-state effective thermal model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.thermal_model import (
    ThermalConfig,
    compute_thermal_diagnostics,
    simulate_thermal,
)


def test_six_state_solution_has_expected_structure(instrument, fast_program):
    result = simulate_thermal(fast_program, instrument.thermal)
    assert result.temperatures_C.shape == (fast_program.time_grid().size, 6)
    assert result.rates_C_per_s.shape == result.temperatures_C.shape
    assert np.allclose(result.temperatures_C[0], instrument.thermal.ambient_temperature_C)
    assert result.phase[0] == "heating"
    assert result.phase[-1] == "recovery"
    assert np.isfinite(result.temperatures_C).all()
    assert np.isfinite(result.rates_C_per_s).all()


def test_thermal_states_remain_bounded_and_stable(instrument, fast_program):
    result = simulate_thermal(fast_program, instrument.thermal)
    minimum = float(result.temperatures_C.min())
    maximum = float(result.temperatures_C.max())
    assert minimum >= instrument.thermal.ambient_temperature_C - 0.05
    assert maximum <= fast_program.target_temperature_C + 0.05
    # A bounded, non-oscillatory relaxation with physically reasonable rates.
    assert np.max(np.abs(result.rates_C_per_s)) < 0.5
    assert result.temperatures_C[-1].max() >= instrument.thermal.ambient_temperature_C


def test_hidden_states_are_warmer_than_ambient_but_below_holder_limit(instrument, fast_program):
    result = simulate_thermal(fast_program, instrument.thermal)
    frame_peak = float(result.frame_temperature_C.max())
    scanner_peak = float(result.scanner_temperature_C.max())
    assert instrument.thermal.ambient_temperature_C < frame_peak < fast_program.target_temperature_C
    assert instrument.thermal.ambient_temperature_C < scanner_peak < fast_program.target_temperature_C
    # Scanner gain (0.75) is larger than frame gain (0.45), so at comparable
    # forcing it should warm more; both have different time constants.
    assert scanner_peak > frame_peak


def test_constant_stage_temperature_does_not_imply_equilibrium(instrument, fast_program):
    result = simulate_thermal(fast_program, instrument.thermal)
    diagnostics = compute_thermal_diagnostics(result)
    assert diagnostics["holder_mean_hold_end_C"] > diagnostics["holder_mean_hold_start_C"]
    assert diagnostics["holder_mean_relaxation_during_hold_K"] > 0.1
    assert diagnostics["isothermal_hold_max_abs_holder_mean_rate_C_per_s"] > 0.0
    # All four local states keep evolving during the constant-temperature hold.
    for change in diagnostics["four_holder_temperature_change_during_hold_K"]:
        assert change > 0.1
    assert diagnostics["holding_plateau_relaxes"] is True


def test_states_recover_toward_ambient_after_long_recovery(instrument, fast_program):
    long_program = replace(fast_program, recovery_duration_s=6000.0)
    result = simulate_thermal(long_program, instrument.thermal)
    assert np.max(np.abs(result.temperatures_C[-1] - instrument.thermal.ambient_temperature_C)) < 1.0e-3
    assert result.temperatures_C[-1, 4] == pytest.approx(instrument.thermal.ambient_temperature_C, abs=1.0e-3)
    assert result.temperatures_C[-1, 5] == pytest.approx(instrument.thermal.ambient_temperature_C, abs=1.0e-3)


def test_time_constants_and_gains_are_validated():
    with pytest.raises(ValueError):
        ThermalConfig(tau_holder_s=(0.0, 70.0, 100.0, 150.0))
    with pytest.raises(ValueError):
        ThermalConfig(tau_frame_s=-10.0)
    with pytest.raises(ValueError):
        ThermalConfig(frame_gain=1.5)
    with pytest.raises(ValueError):
        ThermalConfig(scanner_gain=-0.1)
    with pytest.raises(ValueError):
        ThermalConfig(tau_holder_s=(35.0, 70.0, 100.0))


def test_thermal_parameters_are_independent_of_protocol(instrument, fast_program):
    # Same instrument, two different stage histories: the resulting responses
    # must differ only because the forcing differs, not because parameters do.
    slow_like = replace(fast_program, heating_duration_s=360.0, name="medium")
    fast = simulate_thermal(fast_program, instrument.thermal)
    other = simulate_thermal(slow_like, instrument.thermal)
    assert fast.temperatures_C.shape[0] == fast_program.time_grid().size
    assert other.temperatures_C.shape[0] == slow_like.time_grid().size
    assert instrument.thermal.tau_holder_s == (35.0, 70.0, 100.0, 150.0)
    assert instrument.thermal.tau_frame_s == 420.0
    assert instrument.thermal.tau_scanner_s == 210.0


def test_ode_step_reduction_does_not_materially_change_results(instrument, fast_program):
    coarse = simulate_thermal(fast_program, instrument.thermal, max_step_s=5.0)
    fine = simulate_thermal(fast_program, instrument.thermal, max_step_s=1.0)
    difference = np.max(np.abs(coarse.temperatures_C - fine.temperatures_C))
    assert difference < 1.0e-3
    assert np.max(np.abs(coarse.stage_temperature_C - fine.stage_temperature_C)) == 0.0


def test_output_times_are_preserved_and_include_stage_boundaries_when_requested(
    instrument, fast_program
):
    times = np.array([0.0, 5.0, 180.0, 181.0, 660.0, 960.0, 1860.0])
    result = simulate_thermal(fast_program, instrument.thermal, output_times_s=times)
    assert np.allclose(result.time_s, times)
    with_boundaries = simulate_thermal(
        fast_program,
        instrument.thermal,
        output_times_s=np.array([0.0, 5.0, 1860.0]),
        include_stage_boundaries=True,
    )
    assert np.allclose(
        with_boundaries.time_s,
        [0.0, 5.0, 180.0, 660.0, 960.0, 1860.0],
    )


def test_thermal_result_subset_requires_exact_time_membership(instrument, fast_program):
    result = simulate_thermal(
        fast_program,
        instrument.thermal,
        output_times_s=np.array([0.0, 10.0, 20.0, 1860.0]),
    )
    subset = result.subset([0.0, 10.0])
    assert np.allclose(subset.time_s, [0.0, 10.0])
    with pytest.raises(ValueError):
        result.subset([5.0])
