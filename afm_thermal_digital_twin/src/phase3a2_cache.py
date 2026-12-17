"""History-aware caches for Phase 3A.2.

The preserved Phase 3A temperature-context cache key omitted the observation
history.  Phase 3A.2 uses content-addressed keys so two different temperature
or XY histories cannot share a context or a measurement history.  The cache can
also be disabled for cached-versus-uncached verification.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .phase3_forecast import (
    condition_holders_with_kalman_filter,
    theta_with_conditioned_holders,
)
from .phase3_pipeline import _holder_feature_correction
from .phase3a2_measurement import MeasurementHistory, make_measurement_history


def _array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        digest.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        digest.update(a.tobytes())
    return digest.hexdigest()


def temperature_history_hash(temperature: Any) -> str:
    observation = temperature.observation
    return _array_hash(
        observation.time_s,
        observation.values_C,
        temperature.availability_time_s,
        np.asarray(observation.mask, dtype=float),
    )


def truth_history_hash(truth: Any, t0_s: float) -> str:
    times = np.asarray(truth.time_s, dtype=float)
    keep = times <= float(t0_s) + 1.0e-9
    return _array_hash(times[keep], np.asarray(truth.drift_nm, dtype=float)[keep])


class HistoryAwareTemperatureCache:
    """Temperature-conditioned context cache keyed by actual history content."""

    def __init__(self, service: Any, *, enabled: bool = True) -> None:
        self.service = service
        self.enabled = bool(enabled)
        self._cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    def _key(self, protocol_name: str, thermal_config: Any, temperature: Any) -> tuple[Any, ...]:
        return (
            str(protocol_name),
            repr(thermal_config),
            float(self.service.config.t0_s),
            float(self.service.config.frame_time_s),
            temperature_history_hash(temperature),
        )

    def get(self, protocol_name: str, thermal_config: Any, temperature: Any) -> dict[str, Any]:
        key = self._key(protocol_name, thermal_config, temperature)
        if self.enabled and key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        payload = self._compute(protocol_name, thermal_config, temperature)
        if self.enabled:
            self._cache[key] = payload
        return payload

    def _compute(self, protocol_name: str, thermal_config: Any, temperature: Any) -> dict[str, Any]:
        service = self.service
        config = service.config
        base = service._u_context(protocol_name, thermal_config)
        result = base["result"]
        holder_filter = condition_holders_with_kalman_filter(
            result,
            temperature_history=temperature,
            decision_time_s=config.t0_s,
            prior_std_C=config.holder_kf_prior_std_C,
            process_noise_std_C=config.holder_kf_process_noise_C,
            temperature_latency_s=config.temperature_latency_s,
        )
        theta_t_grid = theta_with_conditioned_holders(
            result, holder_filter, decision_time_s=config.t0_s
        )
        past_mask = np.asarray(result.time_s, dtype=float) <= config.t0_s + 1.0e-9
        past_time = np.asarray(result.time_s, dtype=float)[past_mask]
        theta_t_past = theta_t_grid[past_mask]
        if holder_filter.fallback:
            delta0 = np.zeros(4, dtype=float)
        else:
            delta0 = holder_filter.holder_excursion_C[-1] - base["base_holder_t0"]
        taus = np.asarray(thermal_config.tau_holder_s, dtype=float)
        pixel_times = service._pixel_times()
        correction_pixel = _holder_feature_correction(
            delta0, taus, pixel_times, config.t0_s
        )
        correction_horizon = _holder_feature_correction(
            delta0, taus, service.horizon_times_s, config.t0_s
        )
        correction_t0 = _holder_feature_correction(
            delta0, taus, np.asarray([config.t0_s], dtype=float), config.t0_s
        )
        return {
            **base,
            "filter_result": holder_filter,
            "theta_t_grid": theta_t_grid,
            "past_time_s": past_time,
            "theta_t_past": theta_t_past,
            "theta_t_pixel": base["theta_pixel"] + correction_pixel,
            "theta_t_horizon": base["theta_horizon"] + correction_horizon,
            "theta_t_t0": base["theta_t0"] + correction_t0[0],
            "cache_history_hash": temperature_history_hash(temperature),
        }


class MeasurementHistoryCache:
    """Measurement-history cache keyed by the causal truth history and config."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._cache: dict[tuple[Any, ...], MeasurementHistory] = {}
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    def get(
        self,
        truth: Any,
        config: Any,
        *,
        t0_s: float,
        sample_seed: int,
        reference_seed: int,
        noise_scale: float = 1.0,
    ) -> MeasurementHistory:
        key = (
            config.name,
            config.mode,
            float(config.interval_s),
            float(config.window_s),
            float(config.latency_s),
            tuple(float(v) for v in config.sample_noise_std_nm),
            float(config.reference_noise_std_nm),
            int(sample_seed),
            int(reference_seed),
            float(noise_scale),
            truth_history_hash(truth, t0_s),
        )
        if self.enabled and key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        value = make_measurement_history(
            truth,
            config,
            t0_s=float(t0_s),
            sample_seed=int(sample_seed),
            reference_seed=int(reference_seed),
            noise_scale=float(noise_scale),
        )
        if self.enabled:
            self._cache[key] = value
        return value
