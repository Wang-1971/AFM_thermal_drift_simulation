"""Phase 2 uncertainty-propagation component tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.identifiability import build_practical_parameterization
from src.uncertainty import (
    UncertaintyConfig,
    _intervals_from_samples,
    moving_block_indices,
    resample_block_residuals,
    sample_parameter_draws,
)


def test_moving_block_indices_are_contiguous_blocks():
    rng = np.random.default_rng(3)
    indices = moving_block_indices(10, 3, rng)
    assert indices.size == 10
    assert (indices[1] - indices[0]) % 10 == 1
    assert (indices[2] - indices[1]) % 10 == 1


def test_block_resampling_preserves_short_range_temporal_correlation():
    rng = np.random.default_rng(2026)
    n = 4000
    innovations = rng.normal(size=n)
    series = np.empty(n)
    series[0] = innovations[0]
    for i in range(1, n):
        series[i] = 0.90 * series[i - 1] + np.sqrt(1.0 - 0.90**2) * innovations[i]
    samples = resample_block_residuals(series.reshape(-1, 1), block_length=50, rng=rng).reshape(-1)
    original_corr = np.corrcoef(series[:-1], series[1:])[0, 1]
    resampled_corr = np.corrcoef(samples[:-1], samples[1:])[0, 1]
    assert original_corr > 0.8
    assert resampled_corr > 0.6


def test_interval_calculations_are_consistent_with_percentiles():
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(500, 3))
    calculated = _intervals_from_samples(samples, 0.95)
    assert calculated["median"].shape == (3,)
    assert calculated["lower"].shape == (3,)
    assert np.allclose(calculated["median"], np.median(samples, axis=0))
    assert np.allclose(calculated["lower"], np.percentile(samples, 2.5, axis=0))
    assert np.allclose(calculated["upper"], np.percentile(samples, 97.5, axis=0))
    assert np.all(calculated["lower"] <= calculated["median"])
    assert np.all(calculated["median"] <= calculated["upper"])


def test_parameter_sampling_stays_in_admissible_bounds(instrument):
    parameterization = build_practical_parameterization(
        instrument.thermal, instrument.thermo_mechanical.matrix
    )
    covariance = np.eye(parameterization.n_parameters) * 1.0e-4
    rng = np.random.default_rng(5)
    draws, clipped_fraction = sample_parameter_draws(
        parameterization, covariance, 8, rng
    )
    assert draws.shape == (8, parameterization.n_parameters)
    assert 0.0 <= clipped_fraction <= 1.0
    for draw in draws:
        thermal, coupling, _ = parameterization.physical(draw)
        assert all(value > 0.0 for value in thermal.tau_holder_s)
        assert coupling.shape == (3, 5)


def test_parameter_sampling_rejects_non_psd_covariance(instrument):
    parameterization = build_practical_parameterization(
        instrument.thermal, instrument.thermo_mechanical.matrix
    )
    covariance = np.diag([1.0] * parameterization.n_parameters)
    covariance[0, 0] = -1.0
    with pytest.raises(ValueError, match="not positive semidefinite"):
        sample_parameter_draws(parameterization, covariance, 2, np.random.default_rng(1))


def test_lightweight_and_research_uq_modes_are_configurable():
    lightweight = UncertaintyConfig.lightweight()
    research = UncertaintyConfig.research()
    assert lightweight.n_parameter_realizations < research.n_parameter_realizations
    assert lightweight.n_bootstrap < research.n_bootstrap
    assert lightweight.n_coverage_replicates < research.n_coverage_replicates
