"""Tests for virtual sensor observations and their separation from physics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.configuration import InstrumentConfigs
from src.pipeline import run_protocol
from src.thermal_model import simulate_thermal
from src.virtual_sensors import SensorConfig, measure_virtual_sensors, sensor_values_on_grid


def test_noise_free_unbiased_enabled_sensors_match_true_states(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    config = SensorConfig(
        enabled=(True, True, True, True),
        bias_C=(0.0, 0.0, 0.0, 0.0),
        noise_std_C=0.0,
        sampling_rate_hz=1.0,
        random_seed=11,
    )
    sensors = measure_virtual_sensors(thermal, config)
    assert np.allclose(sensors.times_s, thermal.time_s)
    assert np.allclose(sensors.measurements_C, sensors.true_temperatures_C)
    assert np.allclose(sensors.true_temperatures_C, thermal.temperatures_C[:, :4])


def test_sensor_bias_and_noise_are_applied_per_sensor(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    config = SensorConfig(
        enabled=(True, True, True, True),
        bias_C=(0.1, -0.2, 0.3, -0.4),
        noise_std_C=0.0,
        sampling_rate_hz=1.0,
        random_seed=5,
    )
    sensors = measure_virtual_sensors(thermal, config)
    for idx, bias in enumerate(config.bias_C):
        assert np.allclose(
            sensors.measurements_C[:, idx],
            thermal.temperatures_C[:, idx] + bias,
        )


def test_fixed_random_seed_reproduces_noisy_sensor_measurements(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    config = SensorConfig(random_seed=12345, noise_std_C=0.035)
    first = measure_virtual_sensors(thermal, config)
    second = measure_virtual_sensors(thermal, config)
    assert np.array_equal(first.measurements_C, second.measurements_C)
    assert np.allclose(first.residuals_C.mean(axis=0), 0.0, atol=5.0e-3)
    assert 0.01 < np.std(first.residuals_C) < 0.06


def test_disabled_sensors_return_nan_but_keep_true_temperature_column(instrument, fast_program):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    config = SensorConfig(
        enabled=(True, False, True, False),
        noise_std_C=0.0,
        random_seed=7,
    )
    sensors = measure_virtual_sensors(thermal, config)
    assert np.isfinite(sensors.measurements_C[:, 0]).all()
    assert np.isnan(sensors.measurements_C[:, 1]).all()
    assert np.isfinite(sensors.measurements_C[:, 2]).all()
    assert np.isnan(sensors.measurements_C[:, 3]).all()
    assert np.isfinite(sensors.true_temperatures_C).all()


def test_sampling_rate_controls_times_and_noncoincident_grid_is_preserved(
    instrument, fast_program
):
    thermal = simulate_thermal(fast_program, instrument.thermal)
    config = SensorConfig(
        sampling_rate_hz=0.5,
        noise_std_C=0.0,
        random_seed=3,
    )
    sensors = measure_virtual_sensors(thermal, config)
    assert sensors.times_s.size == fast_program.total_duration_s / 2.0 + 1.0
    values, _ = sensor_values_on_grid(sensors, thermal.time_s)
    # A 0.5 Hz sensor samples every other 1 s export point; at unsampled points
    # the value is NaN rather than interpolated noise.
    assert np.isfinite(values[0::2]).all()
    assert np.isnan(values[1::2]).all()


def test_sensor_noise_does_not_enter_forward_physics(
    instrument, fast_program, small_surface, small_scan
):
    clean_instrument = replace(
        instrument,
        sensors=replace(instrument.sensors, noise_std_C=0.0),
    )
    noisy_instrument = replace(
        instrument,
        sensors=replace(instrument.sensors, noise_std_C=10.0, random_seed=99),
    )
    clean = run_protocol(
        fast_program,
        clean_instrument,
        small_scan,
        reference_surface=small_surface,
    )
    noisy = run_protocol(
        fast_program,
        noisy_instrument,
        small_scan,
        reference_surface=small_surface,
    )
    assert np.array_equal(clean.drift.displacement_nm, noisy.drift.displacement_nm)
    assert np.array_equal(clean.drift.velocity_nm_s, noisy.drift.velocity_nm_s)
    assert clean.scan.x_actual_nm.tolist() == noisy.scan.x_actual_nm.tolist()
    assert np.allclose(clean.scan.image_xyz_nm, noisy.scan.image_xyz_nm, equal_nan=True)
    # The observations themselves do differ.
    assert clean.sensor_on_main_grid[0, 0] != pytest.approx(noisy.sensor_on_main_grid[0, 0])
