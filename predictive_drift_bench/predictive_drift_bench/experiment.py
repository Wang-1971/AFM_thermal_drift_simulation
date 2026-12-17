"""Run the offline multi-frame XY drift-estimator benchmark."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy

from . import __version__
from .configuration import BenchmarkConfig
from .correlation import estimate_pair_shift
from .estimators import (
    adjacent_accumulation,
    global_least_squares,
    subset_measurements,
)
from .metrics import (
    compare_prediction_rows,
    pairwise_summary,
    prediction_summary,
    prefix_prediction_rows,
    trajectory_summary,
)
from .simulation import (
    build_clean_frame_set,
    frame_count_for,
    load_protocol_context,
    with_noise,
)

METHODS = (
    "adjacent",
    "global_all",
    "global_local",
    "global_all_robust",
    "oracle",
)
MODES = ("rigid", "raster")
_MODE_CHANNELS = {"rigid": "xy", "raster": "xyz"}


@dataclass
class PairwiseResult:
    measurements: dict[tuple[int, int], np.ndarray]
    peaks: np.ndarray
    boundaries: np.ndarray


def _seed_for(base_seed: int, *indices: int) -> int:
    state = np.random.SeedSequence([int(base_seed), *[int(value) for value in indices]])
    return int(state.generate_state(1)[0])


def _estimate_positions(
    method: str,
    measurements: dict[tuple[int, int], np.ndarray],
    truth: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2")
    if method == "oracle":
        return np.asarray(truth[:n_frames], dtype=float).copy()
    prefix = subset_measurements(measurements, n_frames)
    if method == "adjacent":
        return adjacent_accumulation(prefix, n_frames)
    if method == "global_all":
        return global_least_squares(prefix, n_frames)
    if method == "global_local":
        return global_least_squares(prefix, n_frames, edge_radius=2)
    if method == "global_all_robust":
        return global_least_squares(prefix, n_frames, robust=True)
    raise ValueError(f"Unknown method: {method}")


def _prefix_positions(
    method: str,
    measurements: dict[tuple[int, int], np.ndarray],
    truth: np.ndarray,
    n_frames: int,
    min_target: int,
) -> dict[int, np.ndarray]:
    return {
        target: _estimate_positions(method, measurements, truth, target)
        for target in range(min_target, n_frames)
    }


def _pairwise_measurements(
    frames: np.ndarray,
    *,
    sigma_px: float,
    max_shift_fraction: float,
    pixel_x_nm: float,
    pixel_y_nm: float,
) -> PairwiseResult:
    n_frames = int(frames.shape[0])
    measurements: dict[tuple[int, int], np.ndarray] = {}
    peaks: list[float] = []
    boundaries: list[bool] = []
    for i in range(n_frames):
        for j in range(i + 1, n_frames):
            shift = estimate_pair_shift(
                frames[i],
                frames[j],
                sigma_px=sigma_px,
                max_shift_fraction=max_shift_fraction,
            )
            measurements[(i, j)] = np.asarray(
                [shift.dx_px * pixel_x_nm, shift.dy_px * pixel_y_nm], dtype=float
            )
            peaks.append(shift.peak)
            boundaries.append(shift.at_search_boundary)
    return PairwiseResult(
        measurements=measurements,
        peaks=np.asarray(peaks, dtype=float),
        boundaries=np.asarray(boundaries, dtype=bool),
    )


def _trajectory_row(
    *,
    protocol_name: str,
    label: str,
    mode: str,
    frame_time_s: float,
    n_frames: int,
    noise_sigma_nm: float,
    reference: str,
    channel: str,
    method: str,
    total: dict[str, float],
    bias: dict[str, float],
    noise: dict[str, float],
) -> dict[str, Any]:
    return {
        "protocol": protocol_name,
        "label": label,
        "mode": mode,
        "frame_time_s": frame_time_s,
        "n_frames": n_frames,
        "noise_sigma_nm": noise_sigma_nm,
        "reference": reference,
        "channel": channel,
        "method": method,
        "trajectory_rmse_nm": total["rmse_nm"],
        "trajectory_mean_nm": total["mean_nm"],
        "trajectory_max_nm": total["max_nm"],
        "bias_rmse_nm": bias["rmse_nm"],
        "bias_mean_nm": bias["mean_nm"],
        "bias_max_nm": bias["max_nm"],
        "noise_rmse_nm": noise["rmse_nm"],
        "noise_mean_nm": noise["mean_nm"],
        "noise_max_nm": noise["max_nm"],
    }


def _prediction_row(
    *,
    protocol_name: str,
    label: str,
    mode: str,
    frame_time_s: float,
    n_frames: int,
    noise_sigma_nm: float,
    reference: str,
    channel: str,
    method: str,
    window: str,
    degree: int,
    total: dict[str, float],
    bias: dict[str, float],
    noise: dict[str, float],
) -> dict[str, Any]:
    return {
        "protocol": protocol_name,
        "label": label,
        "mode": mode,
        "frame_time_s": frame_time_s,
        "n_frames": n_frames,
        "noise_sigma_nm": noise_sigma_nm,
        "reference": reference,
        "channel": channel,
        "method": method,
        "window": window,
        "degree": degree,
        "n_targets": total["n_targets"],
        "prediction_rmse_nm": total["rmse_nm"],
        "prediction_mean_nm": total["mean_nm"],
        "prediction_max_nm": total["max_nm"],
        "bias_rmse_nm": bias["rmse_nm"],
        "bias_mean_nm": bias["mean_nm"],
        "bias_max_nm": bias["max_nm"],
        "noise_rmse_nm": noise["rmse_nm"],
        "noise_mean_nm": noise["mean_nm"],
        "noise_max_nm": noise["max_nm"],
    }


def _pairwise_row(
    *,
    protocol_name: str,
    label: str,
    mode: str,
    frame_time_s: float,
    n_frames: int,
    noise_sigma_nm: float,
    reference: str,
    channel: str,
    result: PairwiseResult,
    truth: np.ndarray,
) -> dict[str, Any]:
    stats = pairwise_summary(result.measurements, truth)
    return {
        "protocol": protocol_name,
        "label": label,
        "mode": mode,
        "frame_time_s": frame_time_s,
        "n_frames": n_frames,
        "noise_sigma_nm": noise_sigma_nm,
        "reference": reference,
        "channel": channel,
        "pair_count": stats["count"],
        "pairwise_mean_nm": stats["mean_nm"],
        "pairwise_median_nm": stats["median_nm"],
        "pairwise_p95_nm": stats["p95_nm"],
        "pairwise_max_nm": stats["max_nm"],
        "peak_mean": float(np.mean(result.peaks)),
        "peak_min": float(np.min(result.peaks)),
        "boundary_count": int(np.count_nonzero(result.boundaries)),
    }


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        pd.DataFrame().to_csv(path, index=False)


def run_benchmark(
    config: BenchmarkConfig, output_dir: str | Path = "outputs"
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectory_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    reference_truth_rows: list[dict[str, Any]] = []
    z_channel_rows: list[dict[str, Any]] = []
    started = datetime.now(timezone.utc).isoformat()

    for protocol_index, spec in enumerate(config.protocols):
        context = load_protocol_context(
            presentation_root=config.presentation_root,
            spec=spec,
            scan=config.scan,
            base_frame_time_s=min(config.frame_durations_s),
        )
        reference_surface = context.instrument.reference_surface
        pixel_x_nm = float(reference_surface.fov_width_nm) / config.scan.n_x
        pixel_y_nm = float(reference_surface.fov_height_nm) / config.scan.n_y

        for mode_index, mode in enumerate(MODES):
            channel = _MODE_CHANNELS[mode]
            reference = "zero" if mode == "rigid" else config.scan.drift_reference
            for frame_time_index, frame_time_s in enumerate(config.frame_durations_s):
                n_frames = frame_count_for(frame_time_s, context.hold_duration_s)
                clean_frames = build_clean_frame_set(
                    context=context,
                    mode=mode,
                    frame_time_s=frame_time_s,
                    reference=reference,
                    channel=channel,
                    scan=config.scan,
                )
                truth = clean_frames.visible_truth_nm
                clean_pairs = _pairwise_measurements(
                    clean_frames.images_nm,
                    sigma_px=config.correlation.sigma_px,
                    max_shift_fraction=config.correlation.max_shift_fraction,
                    pixel_x_nm=pixel_x_nm,
                    pixel_y_nm=pixel_y_nm,
                )
                clean_positions = {
                    method: _estimate_positions(
                        method, clean_pairs.measurements, truth, n_frames
                    )
                    for method in METHODS
                }
                clean_bias = {
                    method: trajectory_summary(clean_positions[method], truth)
                    for method in METHODS
                }
                min_target = config.prediction.min_target_index
                clean_prefix = {
                    method: _prefix_positions(
                        method, clean_pairs.measurements, truth, n_frames, min_target
                    )
                    for method in METHODS
                }
                clean_prediction_rows = {
                    (method, window, degree): prefix_prediction_rows(
                        clean_prefix[method],
                        truth,
                        clean_frames.frame_midpoints_s,
                        window=window,
                        degree=degree,
                        min_target_index=min_target,
                    )
                    for method in METHODS
                    for window in config.prediction.windows
                    for degree in config.prediction.degrees
                }

                for noise_index, sigma_nm in enumerate(config.noise_sigma_nm):
                    if sigma_nm == 0.0:
                        frames = clean_frames
                        pairs = clean_pairs
                        positions = clean_positions
                        prefix_positions = clean_prefix
                        prediction_rows_by_key = clean_prediction_rows
                    else:
                        noise_seed = _seed_for(
                            config.seed,
                            protocol_index,
                            mode_index,
                            frame_time_index,
                            noise_index,
                        )
                        frames = with_noise(
                            clean_frames, sigma_nm=sigma_nm, seed=noise_seed
                        )
                        pairs = _pairwise_measurements(
                            frames.images_nm,
                            sigma_px=config.correlation.sigma_px,
                            max_shift_fraction=config.correlation.max_shift_fraction,
                            pixel_x_nm=pixel_x_nm,
                            pixel_y_nm=pixel_y_nm,
                        )
                        positions = {
                            method: _estimate_positions(
                                method, pairs.measurements, truth, n_frames
                            )
                            for method in METHODS
                        }
                        prefix_positions = {
                            method: _prefix_positions(
                                method,
                                pairs.measurements,
                                truth,
                                n_frames,
                                min_target,
                            )
                            for method in METHODS
                        }
                        prediction_rows_by_key = {
                            (method, window, degree): prefix_prediction_rows(
                                prefix_positions[method],
                                truth,
                                frames.frame_midpoints_s,
                                window=window,
                                degree=degree,
                                min_target_index=min_target,
                            )
                            for method in METHODS
                            for window in config.prediction.windows
                            for degree in config.prediction.degrees
                        }

                    pairwise_rows.append(
                        _pairwise_row(
                            protocol_name=spec.name,
                            label=spec.label,
                            mode=mode,
                            frame_time_s=frame_time_s,
                            n_frames=n_frames,
                            noise_sigma_nm=sigma_nm,
                            reference=reference,
                            channel=channel,
                            result=pairs,
                            truth=truth,
                        )
                    )

                    for method in METHODS:
                        total = trajectory_summary(positions[method], truth)
                        noise = trajectory_summary(
                            positions[method], clean_positions[method]
                        )
                        trajectory_rows.append(
                            _trajectory_row(
                                protocol_name=spec.name,
                                label=spec.label,
                                mode=mode,
                                frame_time_s=frame_time_s,
                                n_frames=n_frames,
                                noise_sigma_nm=sigma_nm,
                                reference=reference,
                                channel=channel,
                                method=method,
                                total=total,
                                bias=clean_bias[method],
                                noise=noise,
                            )
                        )
                        for window in config.prediction.windows:
                            for degree in config.prediction.degrees:
                                total_prediction = prediction_summary(
                                    prediction_rows_by_key[(method, window, degree)]
                                )
                                comparison = compare_prediction_rows(
                                    clean_prediction_rows[(method, window, degree)],
                                    prediction_rows_by_key[(method, window, degree)],
                                    truth,
                                )
                                prediction_rows.append(
                                    _prediction_row(
                                        protocol_name=spec.name,
                                        label=spec.label,
                                        mode=mode,
                                        frame_time_s=frame_time_s,
                                        n_frames=n_frames,
                                        noise_sigma_nm=sigma_nm,
                                        reference=reference,
                                        channel=channel,
                                        method=method,
                                        window=window,
                                        degree=degree,
                                        total=total_prediction,
                                        bias=comparison["bias"],
                                        noise=comparison["noise"],
                                    )
                                )

        # Reference-convention diagnostic: per-frame scan-start baseline versus
        # the absolute-drift reference used by a multi-frame acquisition.
        if spec.name in config.reference_diagnostic_protocols:
            for frame_time_s in config.reference_diagnostic_frame_times_s:
                n_frames = frame_count_for(frame_time_s, context.hold_duration_s)
                for reference in ("zero", "scan_start"):
                    frames = build_clean_frame_set(
                        context=context,
                        mode="raster",
                        frame_time_s=frame_time_s,
                        reference=reference,
                        channel="xyz",
                        scan=config.scan,
                    )
                    pairs = _pairwise_measurements(
                        frames.images_nm,
                        sigma_px=config.correlation.sigma_px,
                        max_shift_fraction=config.correlation.max_shift_fraction,
                        pixel_x_nm=pixel_x_nm,
                        pixel_y_nm=pixel_y_nm,
                    )
                    visible_truth = frames.visible_truth_nm
                    absolute_truth = frames.absolute_truth_nm
                    visible_max = float(np.max(np.linalg.norm(visible_truth, axis=1)))
                    absolute_max = float(np.max(np.linalg.norm(absolute_truth, axis=1)))
                    for k in range(n_frames):
                        reference_truth_rows.append(
                            {
                                "protocol": spec.name,
                                "label": spec.label,
                                "frame_time_s": frame_time_s,
                                "frame_index": k,
                                "midpoint_time_s": float(frames.frame_midpoints_s[k]),
                                "reference": reference,
                                "absolute_x_nm": float(absolute_truth[k, 0]),
                                "absolute_y_nm": float(absolute_truth[k, 1]),
                                "visible_x_nm": float(visible_truth[k, 0]),
                                "visible_y_nm": float(visible_truth[k, 1]),
                            }
                        )
                    for method in METHODS:
                        estimated = _estimate_positions(
                            method, pairs.measurements, visible_truth, n_frames
                        )
                        visible_stats = trajectory_summary(estimated, visible_truth)
                        absolute_stats = trajectory_summary(estimated, absolute_truth)
                        reference_rows.append(
                            {
                                "protocol": spec.name,
                                "label": spec.label,
                                "mode": "raster",
                                "frame_time_s": frame_time_s,
                                "n_frames": n_frames,
                                "reference": reference,
                                "method": method,
                                "visible_truth_max_nm": visible_max,
                                "absolute_truth_max_nm": absolute_max,
                                "rmse_vs_visible_truth_nm": visible_stats["rmse_nm"],
                                "rmse_vs_absolute_truth_nm": absolute_stats["rmse_nm"],
                            }
                        )

        # XY-only versus full-height image comparison at one noise level.
        z_frame_time = config.z_channel_frame_time_s
        if z_frame_time in config.frame_durations_s:
            z_frame_time_index = list(config.frame_durations_s).index(z_frame_time)
        else:
            z_frame_time_index = 0
        z_noise_seed = _seed_for(
            config.seed, protocol_index, 1, z_frame_time_index, 0, 2
        )
        for channel in ("xyz", "xy"):
            clean_frames = build_clean_frame_set(
                context=context,
                mode="raster",
                frame_time_s=z_frame_time,
                reference=config.scan.drift_reference,
                channel=channel,
                scan=config.scan,
            )
            n_frames = clean_frames.n_frames
            frames = with_noise(
                clean_frames,
                sigma_nm=config.z_channel_noise_sigma_nm,
                seed=z_noise_seed,
            )
            pairs = _pairwise_measurements(
                frames.images_nm,
                sigma_px=config.correlation.sigma_px,
                max_shift_fraction=config.correlation.max_shift_fraction,
                pixel_x_nm=pixel_x_nm,
                pixel_y_nm=pixel_y_nm,
            )
            truth = frames.visible_truth_nm
            for method in METHODS:
                estimated = _estimate_positions(
                    method, pairs.measurements, truth, n_frames
                )
                stats = trajectory_summary(estimated, truth)
                z_channel_rows.append(
                    {
                        "protocol": spec.name,
                        "label": spec.label,
                        "mode": "raster",
                        "frame_time_s": z_frame_time,
                        "n_frames": n_frames,
                        "noise_sigma_nm": config.z_channel_noise_sigma_nm,
                        "channel": channel,
                        "method": method,
                        "trajectory_rmse_nm": stats["rmse_nm"],
                        "trajectory_mean_nm": stats["mean_nm"],
                        "trajectory_max_nm": stats["max_nm"],
                    }
                )

    _save_csv(trajectory_rows, output_dir / "trajectory_results.csv")
    _save_csv(prediction_rows, output_dir / "prediction_results.csv")
    _save_csv(pairwise_rows, output_dir / "pairwise_results.csv")
    _save_csv(reference_rows, output_dir / "reference_convention_results.csv")
    _save_csv(reference_truth_rows, output_dir / "reference_truth.csv")
    _save_csv(z_channel_rows, output_dir / "z_channel_results.csv")

    summary = {
        "benchmark": "predictive_drift_bench",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started,
        "presentation_root": str(config.presentation_root),
        "config": asdict(config),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "counts": {
            "trajectory_rows": len(trajectory_rows),
            "prediction_rows": len(prediction_rows),
            "pairwise_rows": len(pairwise_rows),
            "reference_rows": len(reference_rows),
            "reference_truth_rows": len(reference_truth_rows),
            "z_channel_rows": len(z_channel_rows),
        },
        "conventions": {
            "pairwise_sign": "estimate_pair_shift returns r_j - r_i in pixels (drift difference, not visual feature movement).",
            "frame_time": "Each frame is assigned the drift at its acquisition midpoint; frames tile the 480 s hold.",
            "multi_frame_reference": "The main benchmark uses drift_reference='zero', so the scan origin is fixed and the inter-frame drift is visible.",
            "baseline_diagnostic": "drift_reference='scan_start' removes each frame's starting drift; it is included only as a reference-convention diagnostic.",
            "prediction": "Causal: target frame k is predicted from frames 0..k-1 only; growing and sliding windows are both evaluated.",
            "noise": "Gaussian height noise in nm, added independently per frame with deterministic seed per condition.",
            "oracle": "Oracle positions are the known synthetic drift at frame midpoints; oracle prediction still uses the same polynomial predictor.",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
