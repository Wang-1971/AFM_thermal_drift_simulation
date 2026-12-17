"""Frame-position estimators for relative drift measurements."""

from __future__ import annotations

from typing import Mapping

import numpy as np

MeasurementMap = Mapping[tuple[int, int], np.ndarray]


def _validate_measurement(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (2,):
        raise ValueError("each measurement must be a 2-vector (dx, dy) in nm")
    if not np.all(np.isfinite(array)):
        raise ValueError("measurements must be finite")
    return array


def subset_measurements(
    measurements: MeasurementMap, n_frames: int
) -> dict[tuple[int, int], np.ndarray]:
    """Keep only relative measurements whose two frames are in ``0..n_frames-1``."""
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2")
    return {
        (int(i), int(j)): _validate_measurement(value)
        for (i, j), value in measurements.items()
        if 0 <= i < j < n_frames
    }


def adjacent_accumulation(
    measurements: MeasurementMap, n_frames: int
) -> np.ndarray:
    """Cumulative sum of consecutive relative measurements, frame 0 fixed at zero."""
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2")
    positions = np.zeros((n_frames, 2), dtype=float)
    for k in range(1, n_frames):
        key = (k - 1, k)
        if key not in measurements:
            raise KeyError(f"Missing adjacent measurement {key}")
        positions[k] = positions[k - 1] + _validate_measurement(measurements[key])
    return positions


def _check_connected(edges: list[tuple[int, int]], n_frames: int) -> None:
    adjacency: list[list[int]] = [[] for _ in range(n_frames)]
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for neighbour in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    if len(seen) != n_frames:
        raise ValueError("The displacement graph is not connected; frame 0 gauge is insufficient")


def _solve_weighted(
    design: np.ndarray, rhs: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    root = np.sqrt(np.asarray(weights, dtype=float))
    weighted_design = design * root[:, None]
    weighted_rhs = rhs * root[:, None]
    solution, *_ = np.linalg.lstsq(weighted_design, weighted_rhs, rcond=None)
    return solution


def global_least_squares(
    measurements: MeasurementMap,
    n_frames: int,
    *,
    edge_radius: int | None = None,
    robust: bool = False,
    weights: np.ndarray | None = None,
    huber_delta: float = 1.345,
    max_iter: int = 30,
) -> np.ndarray:
    """Global least-squares frame positions with frame 0 fixed at the origin.

    Each relative measurement is ``r_j - r_i = d_ij``.  ``edge_radius`` keeps
    only edges with ``|i - j| <= edge_radius``; ``None`` uses every supplied
    pair.  With ``robust=True``, Huber IRLS down-weights inconsistent edges.
    """
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2")
    if edge_radius is not None and edge_radius < 1:
        raise ValueError("edge_radius must be at least 1")

    edges: list[tuple[int, int]] = []
    values: list[np.ndarray] = []
    for (i, j), value in sorted(measurements.items()):
        if not (0 <= i < j < n_frames):
            raise ValueError(f"Measurement {(i, j)} is outside 0..{n_frames - 1}")
        if edge_radius is not None and abs(j - i) > edge_radius:
            continue
        edges.append((i, j))
        values.append(_validate_measurement(value))
    if len(edges) < n_frames - 1:
        raise ValueError("The displacement graph has too few edges")
    _check_connected(edges, n_frames)

    design = np.zeros((len(edges), n_frames - 1), dtype=float)
    rhs = np.zeros((len(edges), 2), dtype=float)
    for row, ((i, j), value) in enumerate(zip(edges, values)):
        if j > 0:
            design[row, j - 1] += 1.0
        if i > 0:
            design[row, i - 1] -= 1.0
        rhs[row] = value

    if weights is None:
        edge_weights = np.ones(len(edges), dtype=float)
    else:
        edge_weights = np.asarray(weights, dtype=float)
        if edge_weights.shape != (len(edges),):
            raise ValueError("weights must have one entry per retained edge")
        if np.any(edge_weights < 0) or not np.all(np.isfinite(edge_weights)):
            raise ValueError("weights must be finite and non-negative")

    solution = _solve_weighted(design, rhs, edge_weights)
    if robust:
        prior_weights = edge_weights.copy()
        for _ in range(max_iter):
            residuals = rhs - design @ solution
            norms = np.linalg.norm(residuals, axis=1)
            scale = 1.4826 * float(np.median(norms))
            if scale <= 1.0e-12:
                break
            threshold = max(huber_delta * scale, 1.0e-12)
            edge_weights = prior_weights * np.where(
                norms <= threshold, 1.0, threshold / np.maximum(norms, threshold)
            )
            updated = _solve_weighted(design, rhs, edge_weights)
            if float(np.max(np.abs(updated - solution))) <= 1.0e-10:
                solution = updated
                break
            solution = updated

    positions = np.zeros((n_frames, 2), dtype=float)
    positions[1:] = solution
    return positions


def oracle_positions(
    measurements: MeasurementMap, n_frames: int
) -> np.ndarray:
    """Placeholder for comparisons that do not need image-derived positions."""
    raise NotImplementedError("Oracle positions are supplied by the caller")
