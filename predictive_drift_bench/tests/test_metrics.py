import numpy as np

from predictive_drift_bench.metrics import (
    causal_prediction_rows,
    compare_prediction_rows,
    pairwise_summary,
    prediction_summary,
    prefix_prediction_rows,
    trajectory_summary,
)


def test_trajectory_summary_is_2d_vector_rmse():
    estimated = np.asarray([[1.0, 0.0], [0.0, 2.0]])
    truth = np.zeros_like(estimated)
    summary = trajectory_summary(estimated, truth)
    assert summary["rmse_nm"] == np.sqrt(2.5)
    assert summary["max_nm"] == 2.0


def test_pairwise_summary():
    truth = np.asarray([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])
    measurements = {(0, 1): np.asarray([1.1, 2.0]), (1, 2): np.asarray([2.0, -2.0])}
    summary = pairwise_summary(measurements, truth)
    assert summary["count"] == 2
    assert summary["mean_nm"] > 0
    assert summary["max_nm"] >= summary["mean_nm"]


def test_linear_prediction_is_exact():
    truth = np.asarray([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    midpoints = np.arange(4, dtype=float) * 30.0
    positions = truth.copy()
    rows = causal_prediction_rows(
        positions, truth, midpoints, window="sliding_3", degree=1, min_target_index=3
    )
    assert len(rows) == 1
    assert rows[0]["target_index"] == 3
    assert rows[0]["error_nm"] < 1.0e-12


def test_prefix_prediction_uses_only_prefix_frames():
    truth = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    )
    midpoints = np.arange(5, dtype=float) * 30.0
    prefix = {
        3: truth[:3],
        4: truth[:4],
    }
    rows = prefix_prediction_rows(
        prefix,
        truth,
        midpoints,
        window="sliding_3",
        degree=2,
        min_target_index=3,
    )
    assert [row["target_index"] for row in rows] == [3, 4]
    assert all(row["error_nm"] < 1.0e-12 for row in rows)


def test_clean_noisy_prediction_decomposition():
    truth = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    midpoints = np.arange(4, dtype=float) * 30.0
    prefix_clean = {3: truth[:3]}
    prefix_noisy = {3: truth[:3] + np.asarray([0.1, 0.0])}
    clean = prefix_prediction_rows(
        prefix_clean, truth, midpoints, window="sliding_3", degree=2, min_target_index=3
    )
    noisy = prefix_prediction_rows(
        prefix_noisy, truth, midpoints, window="sliding_3", degree=2, min_target_index=3
    )
    comparison = compare_prediction_rows(clean, noisy, truth)
    assert comparison["bias"]["rmse_nm"] < 1.0e-12
    assert comparison["noise"]["rmse_nm"] > 0.0
    assert prediction_summary(noisy)["n_targets"] == 1
