"""Phase 2 observability and hidden-state analysis tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.observability import (
    ObservabilityConfig,
    analyze_all_sensor_subsets,
    analyze_bidirectional_network_observability,
    analyze_named_configurations,
    finite_horizon_observability_gramian,
    holder_only_unobservability_report,
    observability_matrix,
)


def test_known_analytical_test_systems():
    observable_a = np.array([[0.0, 1.0], [0.0, 0.0]])
    c = np.array([[1.0, 0.0]])
    assert np.linalg.matrix_rank(observability_matrix(observable_a, c)) == 2

    unobservable_a = np.array([[-1.0, 0.0], [1.0, -2.0]])
    assert np.linalg.matrix_rank(observability_matrix(unobservable_a, c)) == 1


def test_finite_horizon_gramian_scalar_analytic_value():
    a = np.array([[-1.0]])
    c = np.array([[2.0]])
    horizon = 3.0
    gramian = finite_horizon_observability_gramian(a, c, horizon, max_step_s=0.001)
    expected = 4.0 * (1.0 - np.exp(-6.0)) / 2.0
    assert gramian[0, 0] == pytest.approx(expected, rel=1.0e-4)


def test_named_configuration_ranks(instrument, fast_program):
    results = analyze_named_configurations(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        config=ObservabilityConfig(horizon_s=300.0),
    )
    assert results["1_holder_sensor"].rank == 1
    assert results["2_holder_sensors"].rank == 2
    assert results["3_holder_sensors"].rank == 3
    assert results["4_holder_sensors"].rank == 4
    assert results["4_holder_sensors_plus_XY"].rank == 6
    assert results["4_holder_sensors_plus_XYZ"].rank == 6


def test_holder_only_hidden_states_are_structurally_unobservable(instrument, fast_program):
    report = holder_only_unobservability_report(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        config=ObservabilityConfig(horizon_s=300.0),
    )
    assert report["not_resolved_by_more_holder_sensors"] is True
    assert report["all_holder_subset_hidden_column_norm"] <= 1.0e-12
    for row in report["subsets"]:
        assert row["rank"] == row["expected_rank_from_observed_holders"]
        assert row["hidden_column_norm"] <= 1.0e-12
        assert row["all_four_hidden_columns_zero"]


def test_all_fifteen_subsets_are_enumerated_and_rank_is_consistent(instrument, fast_program):
    results = analyze_all_sensor_subsets(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        config=ObservabilityConfig(horizon_s=200.0),
    )
    assert len(results) == 45
    temperature_only = [r for r in results if r.drift_axes == ()]
    assert len(temperature_only) == 15
    assert sorted(r.rank for r in temperature_only) == sorted(
        [1] * 4 + [2] * 6 + [3] * 4 + [4]
    )
    assert all(
        result.rank == len(result.sensor_indices)
        for result in temperature_only
    )


def test_reciprocal_network_rank_and_positive_gramian(instrument, fast_program):
    comparison = analyze_bidirectional_network_observability(
        fast_program,
        instrument.thermal,
        instrument.thermo_mechanical.matrix,
        config=ObservabilityConfig(horizon_s=300.0),
    )
    assert comparison["baseline"]["4_holder_sensors"]["rank"] == 4
    assert comparison["bidirectional"]["bidirectional_4_sensors"]["rank"] == 6
    for result in comparison["bidirectional"].values():
        eigenvalues = np.asarray(result["gramian_eigenvalues"], dtype=float)
        assert np.all(eigenvalues >= -1.0e-8)
