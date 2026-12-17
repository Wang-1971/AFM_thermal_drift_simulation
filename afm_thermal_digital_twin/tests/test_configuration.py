"""Tests for typed configuration loading and protocol/instrument separation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.configuration import (
    load_instrument_configs,
    load_scan_config,
    load_temperature_program,
    write_config_snapshot,
)
from src.configuration import SimulationConfig
from src.pipeline import run_protocol_comparison
from src.raster_scan import ScanConfig


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_instrument_sections_are_typed_and_have_expected_defaults(instrument):
    assert instrument.thermal.tau_holder_s == (35.0, 70.0, 100.0, 150.0)
    assert instrument.thermal.tau_frame_s == 420.0
    assert instrument.thermal.tau_scanner_s == 210.0
    assert instrument.thermal.frame_gain == 0.45
    assert instrument.thermal.scanner_gain == 0.75
    assert instrument.thermo_mechanical.matrix.shape == (3, 5)
    assert instrument.sensors.noise_std_C == 0.035
    assert instrument.sensors.random_seed == 2025
    assert instrument.reference_surface.fov_width_nm == 1000.0
    assert instrument.reference_surface.fov_height_nm == 1000.0


def test_protocols_use_identical_instrument_parameters(fast_program, slow_program, instrument):
    assert fast_program.initial_temperature_C == slow_program.initial_temperature_C
    assert fast_program.target_temperature_C == slow_program.target_temperature_C
    assert fast_program.heating_duration_s != slow_program.heating_duration_s
    # The instrument is loaded independently of either protocol and is shared,
    # not reconstructed from protocol parameters.
    sim_fast = SimulationConfig(
        instrument=instrument,
        temperature_program=fast_program,
        scan=load_scan_config(CONFIG_DIR / "scan.yaml"),
    )
    sim_slow = SimulationConfig(
        instrument=instrument,
        temperature_program=slow_program,
        scan=load_scan_config(CONFIG_DIR / "scan.yaml"),
    )
    assert sim_fast.instrument == sim_slow.instrument
    assert sim_fast.scan == sim_slow.scan
    assert sim_fast.temperature_program.name == "fast_heating"
    assert sim_slow.temperature_program.name == "slow_heating"


def test_comparison_pipeline_shares_one_instrument_and_one_surface(
    instrument, fast_program, slow_program, small_surface, small_scan
):
    fast_run, slow_run = run_protocol_comparison(
        fast_program,
        slow_program,
        instrument,
        small_scan,
        reference_surface=small_surface,
    )
    assert fast_run.instrument is slow_run.instrument
    assert fast_run.surface is slow_run.surface
    assert fast_run.instrument.thermal == slow_run.instrument.thermal
    assert fast_run.instrument.thermo_mechanical == slow_run.instrument.thermo_mechanical
    assert fast_run.program.heating_duration_s == 180.0
    assert slow_run.program.heating_duration_s == 600.0


def test_missing_instrument_section_is_rejected(test_tmp_path):
    source = CONFIG_DIR / "instrument.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    del data["sensors"]
    bad_path = test_tmp_path / "bad_instrument.yaml"
    bad_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing instrument sections"):
        load_instrument_configs(bad_path)


def test_scan_config_validation():
    with pytest.raises(ValueError):
        ScanConfig(trace_fraction=0.9, retrace_fraction=0.2)
    with pytest.raises(ValueError):
        ScanConfig(trace_fraction=1.0, retrace_fraction=0.0, bidirectional=True)
    with pytest.raises(ValueError):
        ScanConfig(start_at="not_a_phase")
    with pytest.raises(ValueError):
        ScanConfig(fast_axis="y")
    with pytest.raises(ValueError):
        ScanConfig(n_x=1)


def test_protocol_files_load_independently(fast_program, slow_program):
    assert fast_program.holding_duration_s == slow_program.holding_duration_s == 480.0
    assert fast_program.cooling_duration_s == slow_program.cooling_duration_s == 300.0
    assert fast_program.recovery_duration_s == slow_program.recovery_duration_s == 900.0


def test_config_snapshot_round_trip(test_tmp_path, instrument, fast_program, scan_config):
    snapshot = test_tmp_path / "snapshot.yaml"
    config = SimulationConfig(
        instrument=instrument,
        temperature_program=fast_program,
        scan=scan_config,
    )
    write_config_snapshot(config, snapshot)
    data = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
    assert "instrument" in data
    assert "temperature_program" in data
    assert "scan" in data
    assert data["temperature_program"]["name"] == "fast_heating"
    assert data["scan"]["n_x"] == 192
