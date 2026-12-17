"""Trajectory, pairwise, and causal-prediction metrics."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def trajectory_summary(estimated: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    estimated = np.asarray(estimated, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if estimated.shape != truth.shape:
        raise ValueError("estimated and truth must have the same shape")
    errors = estimated - truth
    norms = np.linalg.norm(errors, axis=1)
    return {
        "rmse_nm": float(np.sqrt(np.mean(norms**2))),
        "mean_nm": float(np.mean(norms)),
        "max_nm": float(np.max(norms)),
    }


def trajectory_errors(estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    estimated = np.asarray(estimated, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if estimated.shape != truth.shape:
        raise ValueError("estimated and truth must have the same shape")
    return np.linalg.norm(estimated - truth, axis=1)


def pairwise_summary(
    measurements: Mapping[tuple[int, int], np.ndarray],
    truth: np.ndarray,
) -> dict[str, float]:
    truth = np.asarray(truth, dtype=float)
    errors = []
    for (i, j), value in measurements.items():
        expected = truth[j] - truth[i]
        errors.append(float(np.linalg.norm(np.asarray(value, dtype=float) - expected)))
    if not errors:
        raise ValueError("No pairwise measurements supplied")
    array = np.asarray(errors, dtype=float)
    return {
        "count": int(array.size),
        "mean_nm": float(np.mean(array)),
        "median_nm": float(np.median(array)),
        "p95_nm": float(np.percentile(array, 95.0)),
        "max_nm": float(np.max(array)),
    }


def _fit_indices(
    target_index: int, window: str, n_frames: int
) -> np.ndarray:
    if target_index <= 0 or target_index >= n_frames:
        raise ValueError("target_index must be inside the frame sequence and after frame 0")
    if window == "growing":
        return np.arange(0, target_index, dtype=int)
    if window.startswith("sliding_"):
        width = int(window.split("_", 1)[1])
        if width < 2:
            raise ValueError("sliding window must contain at least 2 frames")
        start = max(0, target_index - width)
        return np.arange(start, target_index, dtype=int)
    raise ValueError(f"Unknown prediction window: {window}")


def causal_prediction_rows(
    positions: np.ndarray,
    truth: np.ndarray,
    frame_midpoints_s: np.ndarray,
    *,
    window: str,
    degree: int,
    min_target_index: int,
) -> list[dict[str, float]]:
    """Predict each next frame using only strictly earlier frames.

    Uniform frame spacing is used, so the independent variable is the frame
    index.  A centred/scaled time axis would give the same polynomial for a
    uniform grid.  The truth array is the reference used for scoring.
    """
    positions = np.asarray(positions, dtype=float)
    truth = np.asarray(truth, dtype=float)
    frame_midpoints_s = np.asarray(frame_midpoints_s, dtype=float)
    n_frames = positions.shape[0]
    if truth.shape != positions.shape:
        raise ValueError("positions and truth must have the same shape")
    if frame_midpoints_s.shape != (n_frames,):
        raise ValueError("frame_midpoints_s must have one entry per frame")
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")

    rows: list[dict[str, float]] = []
    for target in range(max(min_target_index, degree + 1), n_frames):
        fit = _fit_indices(target, window, n_frames)
        if fit.size <= degree:
            raise ValueError(
                f"window {window!r} has only {fit.size} points for degree {degree}"
            )
        x_fit = fit.astype(float)
        predicted = np.empty(2, dtype=float)
        for axis in range(2):
            coefficients = np.polyfit(x_fit, positions[fit, axis], degree)
            predicted[axis] = float(np.polyval(coefficients, float(target)))
        error = predicted - truth[target]
        rows.append(
            {
                "target_index": int(target),
                "target_time_s": float(frame_midpoints_s[target]),
                "pred_x_nm": float(predicted[0]),
                "pred_y_nm": float(predicted[1]),
                "true_x_nm": float(truth[target, 0]),
                "true_y_nm": float(truth[target, 1]),
                "error_nm": float(np.linalg.norm(error)),
            }
        )
    return rows


def prefix_prediction_rows(
    prefix_positions: Mapping[int, np.ndarray],
    truth: np.ndarray,
    frame_midpoints_s: np.ndarray,
    *,
    window: str,
    degree: int,
    min_target_index: int,
) -> list[dict[str, float]]:
    """Causal next-frame prediction from prefix-only frame positions.

    ``prefix_positions[k]`` must contain positions for frames ``0..k-1`` only.
    The target frame ``k`` is excluded from the fit and used only for scoring.
    """
    truth = np.asarray(truth, dtype=float)
    frame_midpoints_s = np.asarray(frame_midpoints_s, dtype=float)
    rows: list[dict[str, float]] = []
    for target in sorted(prefix_positions):
        if target != int(target) or target < min_target_index:
            continue
        target = int(target)
        positions = np.asarray(prefix_positions[target], dtype=float)
        if positions.shape != (target, 2):
            raise ValueError(
                f"prefix_positions[{target}] must have shape ({target}, 2); got {positions.shape}"
            )
        fit = _fit_indices(target, window, target + 1)
        if fit.size <= degree:
            raise ValueError(
                f"window {window!r} has only {fit.size} points for degree {degree} at target {target}"
            )
        predicted = np.empty(2, dtype=float)
        for axis in range(2):
            coefficients = np.polyfit(fit.astype(float), positions[fit, axis], degree)
            predicted[axis] = float(np.polyval(coefficients, float(target)))
        error = predicted - truth[target]
        rows.append(
            {
                "target_index": target,
                "target_time_s": float(frame_midpoints_s[target]),
                "pred_x_nm": float(predicted[0]),
                "pred_y_nm": float(predicted[1]),
                "true_x_nm": float(truth[target, 0]),
                "true_y_nm": float(truth[target, 1]),
                "error_nm": float(np.linalg.norm(error)),
            }
        )
    return rows


def prediction_summary(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("No prediction rows supplied")
    errors = np.asarray([float(row["error_nm"]) for row in rows], dtype=float)
    return {
        "n_targets": int(errors.size),
        "rmse_nm": float(np.sqrt(np.mean(errors**2))),
        "mean_nm": float(np.mean(errors)),
        "max_nm": float(np.max(errors)),
    }


def compare_prediction_rows(
    clean_rows: Sequence[Mapping[str, float]],
    noisy_rows: Sequence[Mapping[str, float]],
    truth: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Split prediction error into clean-model bias and noise-induced change."""
    truth = np.asarray(truth, dtype=float)
    if len(clean_rows) != len(noisy_rows):
        raise ValueError("clean and noisy rows must have the same number of targets")
    bias_errors = []
    noise_errors = []
    for clean, noisy in zip(clean_rows, noisy_rows):
        if int(clean["target_index"]) != int(noisy["target_index"]):
            raise ValueError("clean and noisy rows target different frames")
        clean_pred = np.asarray([clean["pred_x_nm"], clean["pred_y_nm"]], dtype=float)
        noisy_pred = np.asarray([noisy["pred_x_nm"], noisy["pred_y_nm"]], dtype=float)
        target = int(clean["target_index"])
        bias_errors.append(float(np.linalg.norm(clean_pred - truth[target])))
        noise_errors.append(float(np.linalg.norm(noisy_pred - clean_pred)))
    bias = np.asarray(bias_errors, dtype=float)
    noise = np.asarray(noise_errors, dtype=float)
    return {
        "bias": {
            "n_targets": int(bias.size),
            "rmse_nm": float(np.sqrt(np.mean(bias**2))),
            "mean_nm": float(np.mean(bias)),
            "max_nm": float(np.max(bias)),
        },
        "noise": {
            "n_targets": int(noise.size),
            "rmse_nm": float(np.sqrt(np.mean(noise**2))),
            "mean_nm": float(np.mean(noise)),
            "max_nm": float(np.max(noise)),
        },
    }
