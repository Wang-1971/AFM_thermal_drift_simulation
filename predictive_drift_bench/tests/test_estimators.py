import numpy as np

from predictive_drift_bench.estimators import (
    adjacent_accumulation,
    global_least_squares,
    subset_measurements,
)


def make_measurements(truth, *, outliers=None):
    n = truth.shape[0]
    data = {
        (i, j): truth[j] - truth[i]
        for i in range(n)
        for j in range(i + 1, n)
    }
    if outliers:
        for (i, j), delta in outliers.items():
            data[(i, j)] = data[(i, j)] + np.asarray(delta, dtype=float)
    return data


def test_adjacent_and_global_recover_truth():
    truth = np.asarray(
        [[0.0, 0.0], [1.0, -0.3], [2.2, -0.7], [3.1, -0.5], [3.8, 0.2]],
        dtype=float,
    )
    measurements = make_measurements(truth)
    np.testing.assert_allclose(adjacent_accumulation(measurements, 5), truth, atol=1e-12)
    np.testing.assert_allclose(global_least_squares(measurements, 5), truth, atol=1e-12)
    np.testing.assert_allclose(
        global_least_squares(measurements, 5, edge_radius=2), truth, atol=1e-12
    )


def test_graph_gauge_and_subset():
    truth = np.asarray([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [4.0, 3.0]])
    measurements = make_measurements(truth)
    subset = subset_measurements(measurements, 3)
    assert (0, 2) in subset and (0, 3) not in subset
    estimate = global_least_squares(subset, 3)
    np.testing.assert_allclose(estimate, truth[:3], atol=1e-12)


def test_robust_fit_downs_an_outlier():
    truth = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0]],
        dtype=float,
    )
    measurements = make_measurements(truth, outliers={(1, 4): [4.0, 0.0]})
    ordinary = global_least_squares(measurements, 6)
    robust = global_least_squares(measurements, 6, robust=True)
    ordinary_error = np.sqrt(np.mean(np.sum((ordinary - truth) ** 2, axis=1)))
    robust_error = np.sqrt(np.mean(np.sum((robust - truth) ** 2, axis=1)))
    assert robust_error < ordinary_error


def test_invalid_graph_and_inputs():
    truth = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    measurements = make_measurements(truth)
    # Two components with enough total edges to bypass the edge-count check.
    disconnected = {
        (0, 1): measurements[(0, 1)],
        (1, 2): measurements[(1, 2)],
        (0, 2): measurements[(0, 2)],
        (3, 4): measurements[(3, 4)],
    }
    try:
        global_least_squares(disconnected, 5)
    except ValueError as exc:
        assert "connected" in str(exc)
    else:
        raise AssertionError("disconnected graph should raise")
    try:
        adjacent_accumulation({(0, 1): measurements[(0, 1)]}, 3)
    except KeyError:
        pass
    else:
        raise AssertionError("missing adjacent edge should raise")
