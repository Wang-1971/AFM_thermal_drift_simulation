"""Phase 2 end-to-end consistency and Phase 1 preservation tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.drift_model import drift_at_times
from src.phase2_evaluation import simulate_phase1_model
from src.raster_scan import simulate_raster_scan
from src.temperature_program import TemperatureProgramConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scan_program() -> TemperatureProgramConfig:
    return TemperatureProgramConfig(
        name="phase2_test",
        initial_temperature_C=25.0,
        target_temperature_C=40.0,
        heating_duration_s=20.0,
        holding_duration_s=80.0,
        cooling_duration_s=10.0,
        recovery_duration_s=20.0,
        output_interval_s=1.0,
    )


def test_predicted_trajectory_is_consistent_with_raster_generation(
    instrument, small_surface, small_scan
):
    program = _scan_program()
    model = simulate_phase1_model(
        program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        small_scan,
        small_surface,
        model_name="consistency_test",
    )
    expected_absolute = drift_at_times(
        model.drift, model.scan.acquisition_time_s.reshape(-1)
    ).reshape(model.scan.acquisition_time_s.shape + (3,))
    assert np.allclose(model.scan.absolute_drift_nm, expected_absolute, atol=1.0e-9)
    direct = simulate_raster_scan(
        model.drift, small_surface, small_scan, program
    )
    assert np.allclose(model.scan.image_xyz_nm, direct.image_xyz_nm, atol=1.0e-10)
    assert model.scan.image_xyz_nm.shape == (small_scan.n_y, small_scan.n_x)


def test_phase1_forward_results_are_preserved():
    fast = json.loads((PROJECT_ROOT / "results" / "fast_heating" / "metrics.json").read_text())
    slow = json.loads((PROJECT_ROOT / "results" / "slow_heating" / "metrics.json").read_text())
    assert fast["max_intra_scan_lateral_displacement_nm"] == pytest.approx(48.50925327, rel=1.0e-6)
    assert slow["max_intra_scan_lateral_displacement_nm"] == pytest.approx(12.36073005, rel=1.0e-6)
    assert fast["image_metrics"]["combined_xyz"]["rmse_nm"] == pytest.approx(1.396853236, rel=1.0e-6)
    assert slow["image_metrics"]["combined_xyz"]["ssim"] == pytest.approx(0.1855965399, rel=1.0e-6)
    assert fast["absolute_lateral_at_scan_start_nm"] == pytest.approx(54.49268548, rel=1.0e-6)
    assert slow["absolute_lateral_at_scan_start_nm"] == pytest.approx(58.18125733, rel=1.0e-6)
    assert fast["feature_localization"]["combined_xyz"]["mean_error_nm"] == pytest.approx(38.05795185, rel=1.0e-6)
    assert slow["feature_localization"]["combined_xyz"]["mean_error_nm"] == pytest.approx(6.469788124, rel=1.0e-6)


def test_phase1_verification_artifacts_are_preserved():
    summary = (PROJECT_ROOT / "results" / "verification" / "verification_summary.md").read_text(
        encoding="utf-8"
    )
    assert "60 passed" in summary
    assert (PROJECT_ROOT / "main.py").exists()
    assert (PROJECT_ROOT / "notebooks" / "01_forward_simulation.ipynb").exists()
    assert (PROJECT_ROOT / "results" / "comparison" / "selected_metrics_comparison.csv").exists()
    assert (PROJECT_ROOT / "results" / "reference_surface_highres.npz").exists()


def test_no_experimental_data_is_fabricated_in_templates():
    template = PROJECT_ROOT / "data" / "experimental" / "trajectory_template.csv"
    lines = template.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1  # header only; no invented measurement rows
    assert "time_s" in lines[0]
    assert "drift_x_nm" in lines[0]
    metadata = (PROJECT_ROOT / "data" / "experimental" / "metadata_template.yaml").read_text(
        encoding="utf-8"
    )
    assert "experiment_id: null" in metadata


def test_phase2_does_not_import_machine_learning_or_kalman_filtering_frameworks():
    forbidden = ("torch", "tensorflow", "jax", "sklearn", "pykalman")
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (PROJECT_ROOT / "src").glob("*.py")
    )
    for package in forbidden:
        assert f"import {package}" not in source
        assert f"from {package}" not in source
