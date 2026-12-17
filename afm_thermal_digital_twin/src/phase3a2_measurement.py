"""Explicit causal observation-availability model for Phase 3A.2.

The module separates acquisition start/end, the effective sample timestamp,
registration completion, release time, and the forecast origin.  A measurement
is used only when its release time is no later than the forecast origin and its
effective timestamp lies inside the declared history window.

Point observations are instantaneous synthetic drift observations.  Frame
observations use the validated frame-mean operator and are never treated as
instantaneous registration displacement.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .phase3_simulation import (
    XYHistory,
    dense_xy_history,
    sparse_frame_xy_history,
)
from .phase3a1_simulation import A1History
from .phase3a2_config import MeasurementConfig


@dataclass
class MeasurementHistory:
    """A filtered causal history plus its explicit availability table."""

    config: MeasurementConfig
    a1_history: A1History
    records: pd.DataFrame
    summary: dict[str, Any]


def _reference_noise(reference_seed: int, sigma_nm: float) -> np.ndarray:
    if sigma_nm <= 0.0:
        return np.zeros(2, dtype=float)
    rng = np.random.default_rng(int(reference_seed))
    return rng.normal(0.0, float(sigma_nm), size=2)


def _records_from_xy_history(
    history: XYHistory,
    config: MeasurementConfig,
    *,
    t0_s: float,
    reference_noise: np.ndarray,
) -> pd.DataFrame:
    n = history.values_nm.shape[0]
    times = np.asarray(history.time_s, dtype=float)
    availability = np.asarray(history.availability_time_s, dtype=float)
    rows: list[dict[str, Any]] = []
    if config.mode == "point":
        for i in range(n):
            rows.append(
                {
                    "observation_index": i + 1,
                    "mode": "point",
                    "acquisition_start_s": float(times[i]),
                    "acquisition_end_s": float(times[i]),
                    "effective_time_s": float(times[i]),
                    "registration_completion_s": float(availability[i]),
                    "release_time_s": float(availability[i]),
                    "forecast_origin_s": float(t0_s),
                    "available_by_origin": bool(availability[i] <= t0_s + 1.0e-12),
                    "within_history_window": bool(
                        times[i] >= t0_s - config.window_s - 1.0e-12
                    ),
                    "used": bool(
                        availability[i] <= t0_s + 1.0e-12
                        and times[i] >= t0_s - config.window_s - 1.0e-12
                    ),
                    "is_reference": False,
                    "used_as_reference": False,
                    "reference_is_noisy": False,
                    "reference_noise_x_nm": float(reference_noise[0]),
                    "reference_noise_y_nm": float(reference_noise[1]),
                    "value_x_nm": float(history.values_nm[i, 0]),
                    "value_y_nm": float(history.values_nm[i, 1]),
                    "sigma_x_nm": float(history.sigma_nm[i, 0]),
                    "sigma_y_nm": float(history.sigma_nm[i, 1]),
                }
            )
        rows.append(
            {
                "observation_index": 0,
                "mode": "point",
                "acquisition_start_s": 0.0,
                "acquisition_end_s": 0.0,
                "effective_time_s": 0.0,
                "registration_completion_s": 0.0,
                "release_time_s": 0.0,
                "forecast_origin_s": float(t0_s),
                "available_by_origin": True,
                "within_history_window": bool(0.0 >= t0_s - config.window_s - 1.0e-12),
                "used": False,
                "is_reference": True,
                "used_as_reference": True,
                "reference_is_noisy": False,
                "reference_noise_x_nm": 0.0,
                "reference_noise_y_nm": 0.0,
                "value_x_nm": 0.0,
                "value_y_nm": 0.0,
                "sigma_x_nm": 0.0,
                "sigma_y_nm": 0.0,
            }
        )
    elif config.mode == "frame":
        start = np.asarray(history.frame_start_s, dtype=float)
        end = np.asarray(history.frame_end_s, dtype=float)
        for i in range(n):
            rows.append(
                {
                    "observation_index": i + 1,
                    "mode": "frame",
                    "acquisition_start_s": float(start[i]),
                    "acquisition_end_s": float(end[i]),
                    "effective_time_s": float(times[i]),
                    "registration_completion_s": float(availability[i]),
                    "release_time_s": float(availability[i]),
                    "forecast_origin_s": float(t0_s),
                    "available_by_origin": bool(availability[i] <= t0_s + 1.0e-12),
                    "within_history_window": bool(
                        times[i] >= t0_s - config.window_s - 1.0e-12
                    ),
                    "used": bool(
                        availability[i] <= t0_s + 1.0e-12
                        and times[i] >= t0_s - config.window_s - 1.0e-12
                    ),
                    "is_reference": False,
                    "used_as_reference": False,
                    "reference_is_noisy": bool(config.reference_noise_std_nm > 0.0),
                    "reference_noise_x_nm": float(reference_noise[0]),
                    "reference_noise_y_nm": float(reference_noise[1]),
                    "value_x_nm": float(history.values_nm[i, 0]),
                    "value_y_nm": float(history.values_nm[i, 1]),
                    "sigma_x_nm": float(history.sigma_nm[i, 0]),
                    "sigma_y_nm": float(history.sigma_nm[i, 1]),
                }
            )
        ref_start = float(history.reference_frame_start_s or 0.0)
        ref_end = float(history.reference_frame_end_s or 0.0)
        # The frame reference is released at the reference frame end plus the
        # declared latency.  It is a reference measurement, not a current
        # observation, and is retained even when it sits outside the current
        # observation window.
        ref_release = ref_end + float(config.latency_s)
        rows.append(
            {
                "observation_index": 0,
                "mode": "frame",
                "acquisition_start_s": ref_start,
                "acquisition_end_s": ref_end,
                "effective_time_s": float(history.reference_time_s),
                "registration_completion_s": ref_release,
                "release_time_s": ref_release,
                "forecast_origin_s": float(t0_s),
                "available_by_origin": bool(ref_release <= t0_s + 1.0e-12),
                "within_history_window": bool(
                    history.reference_time_s >= t0_s - config.window_s - 1.0e-12
                ),
                "used": False,
                "is_reference": True,
                "used_as_reference": True,
                "reference_is_noisy": bool(config.reference_noise_std_nm > 0.0),
                "reference_noise_x_nm": float(reference_noise[0]),
                "reference_noise_y_nm": float(reference_noise[1]),
                "value_x_nm": 0.0,
                "value_y_nm": 0.0,
                "sigma_x_nm": 0.0,
                "sigma_y_nm": 0.0,
            }
        )
    else:  # pragma: no cover - guarded by MeasurementConfig
        raise ValueError("Unsupported measurement mode")
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["used"] = frame["used"].astype(bool)
    return frame


def _summary(
    records: pd.DataFrame,
    config: MeasurementConfig,
    *,
    t0_s: float,
) -> dict[str, Any]:
    current = records[(~records["is_reference"]) & (records["used"])]
    n = int(len(current))
    if n:
        latest = current.sort_values("effective_time_s").iloc[-1]
        earliest = current.sort_values("effective_time_s").iloc[0]
        latest_effective = float(latest["effective_time_s"])
        latest_release = float(latest["release_time_s"])
        earliest_effective = float(earliest["effective_time_s"])
        effective_history = float(t0_s - earliest_effective)
        age_effective = float(t0_s - latest_effective)
        age_release = float(t0_s - latest_release)
    else:
        latest_effective = float("nan")
        latest_release = float("nan")
        earliest_effective = float("nan")
        effective_history = 0.0
        age_effective = float("nan")
        age_release = float("nan")
    reference_rows = records[records["is_reference"]]
    reference_release = (
        float(reference_rows["release_time_s"].iloc[0])
        if not reference_rows.empty
        else float("nan")
    )
    return {
        "measurement_name": config.name,
        "mode": config.mode,
        "auxiliary": bool(config.auxiliary),
        "interval_s": float(config.interval_s),
        "window_s": float(config.window_s),
        "latency_s": float(config.latency_s),
        "n_released_observations": n,
        "n_independent_contrasts": int(max(0, n - 1)) if config.mode == "frame" else n,
        "latest_effective_time_s": latest_effective,
        "latest_release_time_s": latest_release,
        "latest_effective_age_s": age_effective,
        "latest_release_age_s": age_release,
        "earliest_effective_time_s": earliest_effective,
        "effective_history_duration_s": effective_history,
        "reference_effective_time_s": (
            float(reference_rows["effective_time_s"].iloc[0])
            if not reference_rows.empty
            else float("nan")
        ),
        "reference_release_time_s": reference_release,
        "reference_release_age_s": (
            float(t0_s - reference_release) if np.isfinite(reference_release) else float("nan")
        ),
        "reference_is_noisy": bool(config.reference_noise_std_nm > 0.0),
        "shared_reference_noise_std_nm": float(config.reference_noise_std_nm),
    }


def make_measurement_history(
    truth: Any,
    config: MeasurementConfig,
    *,
    t0_s: float,
    sample_seed: int,
    reference_seed: int,
    noise_scale: float = 1.0,
) -> MeasurementHistory:
    """Generate a causal point or frame history and its availability table."""

    sample_noise = tuple(
        float(v) * float(noise_scale) for v in config.sample_noise_std_nm
    )
    reference_noise_value = float(config.reference_noise_std_nm) * float(noise_scale)
    if config.mode == "point":
        raw = dense_xy_history(
            truth,
            end_time_s=float(t0_s),
            latency_s=float(config.latency_s),
            sigma_nm=sample_noise,
            random_seed=int(sample_seed),
            noise_scale=1.0,
            sampling_interval_s=float(config.interval_s),
        )
        ref_noise = np.zeros(2, dtype=float)
    elif config.mode == "frame":
        raw = sparse_frame_xy_history(
            truth,
            end_time_s=float(t0_s),
            frame_time_s=float(config.interval_s),
            latency_s=float(config.latency_s),
            sigma_nm=sample_noise,
            random_seed=int(sample_seed),
            noise_scale=1.0,
        )
        ref_noise = _reference_noise(reference_seed, reference_noise_value)
        if raw.values_nm.shape[0]:
            raw = XYHistory(
                time_s=raw.time_s,
                availability_time_s=raw.availability_time_s,
                values_nm=raw.values_nm + ref_noise[None, :],
                sigma_nm=raw.sigma_nm,
                mask=raw.mask,
                axes=raw.axes,
                cadence=raw.cadence,
                mode=raw.mode,
                reference_time_s=raw.reference_time_s,
                reference_is_frame_mean=raw.reference_is_frame_mean,
                frame_start_s=raw.frame_start_s,
                frame_end_s=raw.frame_end_s,
                reference_frame_start_s=raw.reference_frame_start_s,
                reference_frame_end_s=raw.reference_frame_end_s,
                reference_policy=raw.reference_policy,
                metadata={
                    **dict(raw.metadata),
                    "reference_noise_std_nm": float(reference_noise_value),
                    "reference_is_noisy": bool(reference_noise_value > 0.0),
                },
            )
    else:  # pragma: no cover
        raise ValueError("Unsupported measurement mode")

    records = _records_from_xy_history(
        raw,
        config,
        t0_s=float(t0_s),
        reference_noise=ref_noise,
    )
    if raw.values_nm.shape[0]:
        time_keep = np.asarray(raw.time_s, dtype=float) >= (
            float(t0_s) - float(config.window_s) - 1.0e-12
        )
        availability_keep = np.asarray(raw.availability_time_s, dtype=float) <= (
            float(t0_s) + 1.0e-12
        )
        keep = np.flatnonzero(time_keep & availability_keep)
        history = raw.subset(keep)
    else:
        history = raw
    n = history.values_nm.shape[0]
    if config.mode == "frame":
        covariance_x = np.diag(
            np.full(n, sample_noise[0] ** 2, dtype=float)
        ) + (reference_noise_value**2) * np.ones((n, n), dtype=float)
        covariance_y = np.diag(
            np.full(n, sample_noise[1] ** 2, dtype=float)
        ) + (reference_noise_value**2) * np.ones((n, n), dtype=float)
        z = np.ones((n, 1), dtype=float) if n else np.zeros((0, 1), dtype=float)
        independent = int(max(0, n - (1 if n else 0)))
    else:
        covariance_x = np.diag(np.full(n, sample_noise[0] ** 2, dtype=float))
        covariance_y = np.diag(np.full(n, sample_noise[1] ** 2, dtype=float))
        z = None
        independent = int(n)
    a1_history = A1History(
        name=config.name,
        history=history,
        covariance_x_nm2=covariance_x,
        covariance_y_nm2=covariance_y,
        z_axis_nuisance=z,
        independent_contrasts_per_axis=independent,
        reference_noise_std_nm=float(reference_noise_value),
        frame_noise_std_nm=tuple(float(v) for v in sample_noise),
        metadata={
            "measurement_name": config.name,
            "measurement_mode": config.mode,
            "interval_s": float(config.interval_s),
            "window_s": float(config.window_s),
            "latency_s": float(config.latency_s),
            "auxiliary": bool(config.auxiliary),
            "forecast_origin_s": float(t0_s),
            "n_released_observations": int(n),
            "reference_is_noisy": bool(reference_noise_value > 0.0),
        },
    )
    summary = _summary(records, config, t0_s=float(t0_s))
    return MeasurementHistory(
        config=config,
        a1_history=a1_history,
        records=records,
        summary=summary,
    )


def schedule_hash(records: pd.DataFrame) -> str:
    """Content hash of the used schedule, used by history-aware caches."""

    used = records[records["used"]].sort_values("effective_time_s")
    payload = used[
        [
            "mode",
            "acquisition_start_s",
            "acquisition_end_s",
            "effective_time_s",
            "release_time_s",
            "value_x_nm",
            "value_y_nm",
        ]
    ].to_numpy(dtype=float, copy=False)
    return hashlib.sha256(np.asarray(payload, dtype=np.float64).tobytes()).hexdigest()
