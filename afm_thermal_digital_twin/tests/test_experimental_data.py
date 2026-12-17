"""Phase 2 experimental data interface tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experimental_data import (
    CoordinateTransformConfig,
    DataAvailabilityMode,
    ExperimentalDataConfig,
    SignConvention,
    align_experimental_trajectory,
    drift_only_statistics,
    load_experimental_trajectory,
    simulated_statistics_from_arrays,
)
from src.observation_model import (
    frame_average_timeseries,
    frame_averaged_operator,
    generate_drift_observation,
)


def _write_template_csv(path, **overrides):
    times = np.arange(5, dtype=float)
    data = {
        "experiment_id": ["run_1"] * 5,
        "time_s": times,
        "stage_temperature_C": np.full(5, 25.0),
        "sensor_1_C": 25.0 + 0.1 * times,
        "sensor_2_C": 25.0 + 0.2 * times,
        "sensor_3_C": 25.0 + 0.3 * times,
        "sensor_4_C": 25.0 + 0.4 * times,
        "drift_x_nm": np.linspace(0.0, 4.0, 5),
        "drift_y_nm": np.linspace(0.0, 8.0, 5),
        "drift_z_nm": np.linspace(0.0, 2.0, 5),
    }
    data.update(overrides)
    pd.DataFrame(data).to_csv(path, index=False)


def test_csv_ingestion_units_and_sign_convention(test_tmp_path):
    path = test_tmp_path / "trajectory.csv"
    _write_template_csv(
        path,
        stage_temperature_C=np.full(5, 298.15),
        sensor_1_C=np.full(5, 298.15),
        drift_x_nm=np.linspace(0.0, 0.004, 5),
        drift_y_nm=np.linspace(0.0, 0.008, 5),
        drift_z_nm=np.linspace(0.0, 0.002, 5),
    )
    config = ExperimentalDataConfig(
        temperature_unit="K",
        displacement_unit="um",
        time_unit="s",
        sign_convention=SignConvention(source="image_registration"),
    )
    trajectory = load_experimental_trajectory(path, config=config)
    assert np.allclose(trajectory.stage_temperature_C, 25.0)
    assert np.allclose(trajectory.sensor_temperatures_C[:, 0], 25.0)
    assert np.allclose(trajectory.drift_nm[0], 0.0)
    assert np.allclose(trajectory.drift_nm[-1], [-4.0, -8.0, 2.0])
    assert trajectory.sensor_available == (True, True, True, True)


def test_duplicate_timestamp_detection(test_tmp_path):
    path = test_tmp_path / "duplicate.csv"
    _write_template_csv(path, time_s=[0.0, 1.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        load_experimental_trajectory(path)


def test_missing_sensor_and_xy_only_are_preserved(test_tmp_path):
    path = test_tmp_path / "missing.csv"
    frame = pd.DataFrame(
        {
            "experiment_id": ["missing"] * 3,
            "time_s": [0.0, 1.0, 2.0],
            "stage_temperature_C": [30.0, 31.0, 32.0],
            "sensor_1_C": [30.0, 31.0, 32.0],
            "sensor_3_C": [30.5, 31.5, 32.5],
            "drift_x_nm": [0.0, 1.0, 2.0],
            "drift_y_nm": [0.0, -1.0, -2.0],
        }
    )
    frame.to_csv(path, index=False)
    trajectory = load_experimental_trajectory(path)
    assert trajectory.sensor_available == (True, False, True, False)
    assert trajectory.drift_available == (True, True, False)
    assert np.isnan(trajectory.sensor_temperatures_C[:, 1]).all()
    assert np.isnan(trajectory.drift_nm[:, 2]).all()
    stats = drift_only_statistics(trajectory)
    assert stats["mode"] == DataAvailabilityMode.DRIFT_ONLY.value
    assert "cannot uniquely identify" in stats["identifiability_claim"]


def test_alignment_different_sampling_frequencies_and_gap_masking(test_tmp_path):
    path = test_tmp_path / "alignment.csv"
    frame = pd.DataFrame(
        {
            "experiment_id": ["align"] * 5,
            "time_s": [0.0, 1.0, 2.0, 3.0, 4.0],
            "stage_temperature_C": [25.0, 26.0, 27.0, 28.0, 29.0],
            "sensor_1_C": [25.0, 26.0, np.nan, 28.0, 29.0],
            "sensor_2_C": [25.0, np.nan, 27.0, np.nan, 29.0],
            "drift_x_nm": [0.0, 1.0, 2.0, 3.0, 4.0],
            "drift_y_nm": [0.0, 0.5, 1.0, 1.5, 2.0],
        }
    )
    frame.to_csv(path, index=False)
    trajectory = load_experimental_trajectory(path)
    aligned = align_experimental_trajectory(
        trajectory,
        np.array([0.5, 1.0, 1.5, 2.0, 3.5]),
        max_gap_s=0.8,
    )
    assert aligned.sensor_mask.shape == (5, 4)
    assert aligned.drift_mask.shape == (5, 3)
    # A point in the middle of a two-second gap on sensor 1 is masked.
    assert not aligned.sensor_mask[2, 0]
    # Exact observed timestamps remain valid.
    assert aligned.sensor_mask[1, 0]
    assert aligned.sensor_mask[3, 1]
    assert np.isfinite(aligned.drift_nm[2, 0])


def test_npz_ingestion(test_tmp_path):
    path = test_tmp_path / "trajectory.npz"
    np.savez(
        path,
        experiment_id=np.array("npz_run"),
        time_s=np.array([0.0, 1.0, 2.0]),
        stage_temperature_C=np.array([25.0, 25.0, 25.0]),
        sensor_1_C=np.array([25.0, 25.1, 25.2]),
        sensor_2_C=np.array([25.0, 25.1, 25.2]),
        sensor_3_C=np.array([25.0, 25.1, 25.2]),
        sensor_4_C=np.array([25.0, 25.1, 25.2]),
        drift_x_nm=np.array([0.0, 1.0, 2.0]),
        drift_y_nm=np.array([0.0, 0.5, 1.0]),
        drift_z_nm=np.array([0.0, 0.1, 0.2]),
    )
    trajectory = load_experimental_trajectory(path)
    assert trajectory.experiment_id == "npz_run"
    assert trajectory.drift_available == (True, True, True)
    assert trajectory.time_s.tolist() == [0.0, 1.0, 2.0]


def test_known_translation_sign_convention_and_coordinate_transform():
    convention = SignConvention(source="image_registration")
    image_shift = np.array([[1.0, 2.0, -3.0]])
    sampling = convention.to_sampling(image_shift)
    assert np.allclose(sampling, [[-1.0, -2.0, -3.0]])
    sampling_declared = SignConvention(source="sampling_coordinate")
    assert np.allclose(sampling_declared.to_image_registration(sampling), image_shift)
    transform = CoordinateTransformConfig(
        rotation_deg=90.0, axis_permutation=(0, 1, 2), scale=(1.0, 2.0, 1.0)
    )
    from src.experimental_data import apply_drift_transform

    rotated = apply_drift_transform(np.array([[1.0, 0.0, 0.0]]), transform)
    assert np.allclose(rotated, [[0.0, 2.0, 0.0]])


def test_frame_average_operator_matches_time_average():
    times = np.linspace(0.0, 10.0, 101)
    values = np.column_stack([times, 2.0 * times, np.ones_like(times)])
    starts = np.array([0.0, 2.5, 5.0])
    ends = np.array([2.0, 4.0, 8.0])
    operator = frame_averaged_operator(times, starts, ends)
    direct = frame_average_timeseries(times, values, starts, ends)
    assert np.allclose(operator @ values, direct, atol=1.0e-8)
    assert direct[0, 0] == pytest.approx(1.0)
    assert direct[1, 0] == pytest.approx(3.25)


def test_drift_only_statistics_are_descriptive_only():
    times = np.arange(0.0, 11.0)
    drift = np.column_stack(
        [np.cumsum(np.sin(times / 3.0)), -0.5 * times, 0.01 * times**2]
    )
    stats = simulated_statistics_from_arrays(times, drift)
    assert stats["mode"] == "C"
    assert stats["n_samples"] == 11
    assert "cannot uniquely identify" in stats["identifiability_claim"]
