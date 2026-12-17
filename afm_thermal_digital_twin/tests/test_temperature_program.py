"""Tests for the instrument-independent synthetic temperature program."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.temperature_program import (
    TemperatureProgramConfig,
    build_temperature_program,
)


def test_default_program_timing_and_rates():
    program = TemperatureProgramConfig()
    assert program.heating_duration_s == 180.0
    assert program.holding_duration_s == 480.0
    assert program.cooling_duration_s == 300.0
    assert program.recovery_duration_s == 900.0
    assert program.total_duration_s == 1860.0
    assert program.heating_rate_C_per_s == pytest.approx(20.0 / 180.0)
    assert program.cooling_rate_C_per_s == pytest.approx(-20.0 / 300.0)
    assert program.phase_start_time("holding") == 180.0
    assert program.scan_start_default_s == 180.0


def test_piecewise_temperature_is_continuous_at_stage_boundaries():
    program = TemperatureProgramConfig()
    for boundary, expected in (
        (0.0, 25.0),
        (180.0, 45.0),
        (660.0, 45.0),
        (960.0, 25.0),
        (1860.0, 25.0),
    ):
        assert program.temperature_at(boundary) == pytest.approx(expected)
    left = program.temperature_at(960.0 - 1.0e-8)
    right = program.temperature_at(960.0 + 1.0e-8)
    assert left == pytest.approx(25.0, abs=1.0e-6)
    assert right == pytest.approx(25.0, abs=1.0e-6)
    assert program.temperature_at(180.0 + 1.0e-8) == pytest.approx(45.0)


def test_phase_labels_follow_half_open_stage_convention():
    program = TemperatureProgramConfig()
    assert program.phase_at(0.0) == "heating"
    assert program.phase_at(179.999) == "heating"
    assert program.phase_at(180.0) == "holding"
    assert program.phase_at(659.999) == "holding"
    assert program.phase_at(660.0) == "cooling"
    assert program.phase_at(959.999) == "cooling"
    assert program.phase_at(960.0) == "recovery"
    assert program.phase_at(1860.0) == "recovery"
    assert list(program.phase_at(np.array([0.0, 180.0, 660.0, 960.0]))) == [
        "heating",
        "holding",
        "cooling",
        "recovery",
    ]


def test_output_grid_always_includes_final_time():
    program = TemperatureProgramConfig(output_interval_s=0.7)
    grid = program.time_grid()
    assert grid[0] == 0.0
    assert grid[-1] == pytest.approx(program.total_duration_s)
    assert np.all(np.diff(grid) > 0.0)
    # The appended final interval is allowed to be shorter than the requested
    # interval, but it is never silently dropped.
    assert np.all(np.diff(grid)[:-1] == pytest.approx(0.7))


def test_constant_program_is_valid_and_zero_rate():
    program = TemperatureProgramConfig(
        name="constant_25C",
        initial_temperature_C=25.0,
        target_temperature_C=25.0,
        heating_duration_s=10.0,
        holding_duration_s=20.0,
        cooling_duration_s=10.0,
        recovery_duration_s=20.0,
    )
    assert program.heating_rate_C_per_s == 0.0
    assert program.cooling_rate_C_per_s == 0.0
    times = np.linspace(0.0, program.total_duration_s, 100)
    assert np.allclose(program.temperature_at(times), 25.0)


def test_from_rates_constructs_arbitrary_rate_program():
    program = TemperatureProgramConfig.from_rates(
        initial_temperature_C=25.0,
        target_temperature_C=45.0,
        heating_rate_C_per_s=0.05,
        holding_duration_s=480.0,
        cooling_rate_C_per_s=0.1,
        recovery_duration_s=900.0,
        output_interval_s=1.0,
        name="custom_rates",
    )
    assert program.heating_duration_s == pytest.approx(20.0 / 0.05)
    assert program.cooling_duration_s == pytest.approx(20.0 / 0.1)
    assert program.heating_rate_C_per_s == pytest.approx(0.05)
    assert program.cooling_rate_C_per_s == pytest.approx(-0.1)


def test_temperature_frame_metadata():
    program = TemperatureProgramConfig()
    frame = build_temperature_program(program, include_boundaries=True)
    assert list(frame.columns) == ["time_s", "phase", "stage_temperature_C"]
    assert set(frame["phase"]) == {"heating", "holding", "cooling", "recovery"}
    assert frame["time_s"].iloc[-1] == pytest.approx(program.total_duration_s)
    assert frame.attrs["heating_rate_C_per_s"] == pytest.approx(program.heating_rate_C_per_s)


@pytest.mark.parametrize(
    "changes",
    [
        {"heating_duration_s": 0.0},
        {"holding_duration_s": -1.0},
        {"cooling_duration_s": np.nan},
        {"recovery_duration_s": np.inf},
        {"output_interval_s": 0.0},
        {"target_temperature_C": 20.0},
        {"initial_temperature_C": -300.0},
    ],
)
def test_invalid_program_parameters_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(TemperatureProgramConfig(), **changes)


def test_evaluation_outside_program_is_rejected():
    program = TemperatureProgramConfig()
    with pytest.raises(ValueError):
        program.temperature_at(-0.1)
    with pytest.raises(ValueError):
        program.temperature_at(program.total_duration_s + 0.1)
    with pytest.raises(ValueError):
        program.temperature_at(np.nan)
