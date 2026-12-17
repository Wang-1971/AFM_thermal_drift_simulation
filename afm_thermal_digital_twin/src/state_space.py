"""Formal state-space representation of the Phase 1 six-state thermal model.

The Phase 1 implementation integrates absolute temperatures with ``solve_ivp``.
Here the same model is written in input-affine state-space form for the
temperature excursion ``x = T - T_ambient``::

    dx/dt = A x + G u,       u(t) = T_stage(t) - T_ambient
    y_T   = T_ambient + C_T x + b_T + eps_T
    d     = B M x
    y_d   = S_d B M x + b_d + eps_d

The explicit ``T_ambient`` term preserves the Phase 1 sensor convention that
sensors measure absolute temperature.  Equivalently it can be absorbed into
an affine bias; it is kept explicit here for unit clarity.  The formal
state-space equation in the brief omits this known offset; this is documented
as a convention difference rather than a change to the physics.

``M`` maps the six thermal states to the five thermal features used by the
Phase 1 drift model.  The equations are identical to the baseline; this module
only exposes the linear operators and provides an independent exact
piecewise-linear propagator used for inverse modelling.  The original Phase 1
ODE solver remains untouched.

The hidden frame and scanner states are driven by the holder mean and do not
feed back into the holder states.  Consequently ``A`` is block lower triangular
and the hidden states are not observable from holder temperature measurements
alone.  That limitation is structural and is analysed in :mod:`observability`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.linalg import expm

from .drift_model import DriftModelConfig
from .temperature_program import TemperatureProgramConfig
from .thermal_model import (
    THERMAL_STATE_NAMES,
    ThermalConfig,
    ThermalResult,
    compute_thermal_diagnostics,
)

FEATURE_NAMES: tuple[str, ...] = (
    "holder_mean",
    "east_west_difference",
    "north_south_difference",
    "frame",
    "scanner",
)
SENSOR_INDEX_NAMES: tuple[str, ...] = ("sensor_1", "sensor_2", "sensor_3", "sensor_4")
AXIS_NAMES: tuple[str, ...] = ("x", "y", "z")


# ---------------------------------------------------------------------------
# Linear operators
# ---------------------------------------------------------------------------
def thermal_state_space_matrices(
    config: ThermalConfig,
    *,
    x_delta_T: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, G)`` for the six-state thermal model.

    Parameters
    ----------
    config:
        Thermal parameters.
    x_delta_T:
        If True (default), the state is ``x = T - T_ambient`` and the input is
        ``u = T_stage - T_ambient``.  If False, the state is absolute
        temperature in degrees Celsius and the input is the stage temperature;
        in that case ``G`` still multiplies the input and no separate ambient
        term is included because the hidden-state equations in the Phase 1
        baseline are already expressed relative to ambient.  The default
        relative formulation is the formally documented one.
    """
    n = 6
    a = np.zeros((n, n), dtype=float)
    g = np.zeros(n, dtype=float)
    taus_h = np.asarray(config.tau_holder_s, dtype=float)
    for i in range(4):
        a[i, i] = -1.0 / taus_h[i]
        g[i] = 1.0 / taus_h[i]
    a[4, :4] = config.frame_gain / (4.0 * config.tau_frame_s)
    a[4, 4] = -1.0 / config.tau_frame_s
    a[5, :4] = config.scanner_gain / (4.0 * config.tau_scanner_s)
    a[5, 5] = -1.0 / config.tau_scanner_s
    if not x_delta_T:
        # For absolute temperatures the holder derivatives would also contain
        # (T_ambient - ...)/tau if x were absolute.  The hidden equations are
        # not translation invariant in that representation.  We therefore
        # reject it rather than silently returning an inconsistent matrix.
        raise ValueError(
            "The documented state-space form uses temperature excursions x=T-T_ambient; "
            "set x_delta_T=True"
        )
    return a, g


def feature_matrix() -> np.ndarray:
    """Return the 5x6 matrix ``M`` mapping thermal states to five features.

    The row order matches :func:`drift_model.thermal_features`:
    holder mean, east-west difference, north-south difference, frame, scanner.
    """
    m = np.zeros((5, 6), dtype=float)
    m[0, :4] = 0.25
    m[1, :4] = (-0.5, 0.5, -0.5, 0.5)
    m[2, :4] = (0.5, 0.5, -0.5, -0.5)
    m[3, 4] = 1.0
    m[4, 5] = 1.0
    return m


def temperature_observation_matrix(
    sensor_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Return ``C_T`` selecting the requested holder sensors.

    Default is all four holder sensors.  The rows are ordered as the requested
    indices.  Frame and scanner are never selected by a holder sensor.
    """
    if sensor_indices is None:
        sensor_indices = (0, 1, 2, 3)
    indices = tuple(int(i) for i in sensor_indices)
    if len(indices) == 0:
        raise ValueError("At least one temperature sensor must be selected")
    if len(set(indices)) != len(indices):
        raise ValueError("Sensor indices must be unique")
    if any(i < 0 or i > 3 for i in indices):
        raise ValueError("Holder sensor indices must lie in 0..3")
    c = np.zeros((len(indices), 6), dtype=float)
    for row, idx in enumerate(indices):
        c[row, idx] = 1.0
    return c


def drift_observation_matrix(
    coupling_matrix: np.ndarray,
    axes: Sequence[str] | None = None,
    *,
    features: np.ndarray | None = None,
) -> np.ndarray:
    """Return the observed-drift operator ``S_d B M``.

    ``coupling_matrix`` has shape ``(3, 5)``.  ``axes`` selects rows of the
    three-axis displacement vector, for example ``("x", "y")`` for X/Y-only
    observations.  Coefficients for unobserved axes are never exposed.
    """
    b = np.asarray(coupling_matrix, dtype=float)
    if b.shape != (3, 5):
        raise ValueError("coupling_matrix must have shape (3, 5)")
    if axes is None:
        axes = AXIS_NAMES
    axes = tuple(str(a).lower() for a in axes)
    if len(axes) == 0:
        raise ValueError("At least one displacement axis must be selected")
    if len(set(axes)) != len(axes):
        raise ValueError("Drift axes must be unique")
    axis_to_row = {name: i for i, name in enumerate(AXIS_NAMES)}
    try:
        rows = [axis_to_row[a] for a in axes]
    except KeyError as exc:
        raise ValueError(f"Unknown displacement axis {exc.args[0]!r}") from exc
    m = feature_matrix() if features is None else np.asarray(features, dtype=float)
    if m.shape != (5, 6):
        raise ValueError("features must have shape (5, 6)")
    return b[rows, :] @ m


def thermo_mechanical_operator(coupling_matrix: np.ndarray) -> np.ndarray:
    """Return the 3x6 operator mapping thermal excursions to XYZ displacement."""
    return drift_observation_matrix(coupling_matrix, AXIS_NAMES)


def thermal_features_from_states(x: np.ndarray) -> np.ndarray:
    """Return ``theta = M x`` for one state or an array of states."""
    arr = np.asarray(x, dtype=float)
    if arr.shape[-1] != 6:
        raise ValueError("Thermal states must end with a dimension of length 6")
    return arr @ feature_matrix().T


# ---------------------------------------------------------------------------
# Exact propagation for piecewise-linear inputs
# ---------------------------------------------------------------------------
def _program_boundaries(program: Any) -> np.ndarray:
    if hasattr(program, "segment_boundaries_s"):
        boundaries = np.asarray(program.segment_boundaries_s, dtype=float)
    elif hasattr(program, "stage_boundaries_s"):
        boundaries = np.asarray(program.stage_boundaries_s, dtype=float)
    else:
        raise ValueError("Program does not expose stage or segment boundaries")
    if boundaries.ndim != 1 or boundaries.size < 2:
        raise ValueError("Program boundaries must be a 1D array of length >= 2")
    if np.any(np.diff(boundaries) <= 0.0):
        raise ValueError("Program boundaries must be strictly increasing")
    return boundaries


def _validate_times(times: np.ndarray, total: float) -> np.ndarray:
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(times)):
        raise ValueError("times must contain only finite values")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing")
    tol = 1.0e-9 * max(1.0, total)
    if times[0] < -tol or times[-1] > total + tol:
        raise ValueError(f"times must lie inside [0, {total:.12g}] s")
    return np.clip(times, 0.0, total)


def propagate_linear_system(
    a: np.ndarray,
    g: np.ndarray,
    program: Any,
    times_s: np.ndarray,
    *,
    ambient_temperature_C: float = 0.0,
    x0: np.ndarray | None = None,
    use_absolute_temperature: bool = False,
) -> np.ndarray:
    """Propagate ``dx/dt = A x + G u(t)`` exactly for linear ``u`` pieces.

    The stage temperature is piecewise linear.  Between two requested times
    that contain no program boundary, ``u(t)`` is exactly linear, so the
    augmented system

    ::

        d/dt [x; u; 1] = [[A, G, 0], [0, 0, m], [0, 0, 0]] [x; u; 1]

    has a constant matrix and is propagated with one matrix exponential.  The
    matrix exponential is cached by (slope, interval length), making repeated
    inverse-model evaluations inexpensive.

    Returns
    -------
    np.ndarray
        State trajectory at ``times_s``, shape ``(n_times, n_states)``.  If
        ``use_absolute_temperature`` is False the state is the excursion
        ``x``; otherwise the returned values are ``ambient + x``.
    """
    a = np.asarray(a, dtype=float)
    g = np.asarray(g, dtype=float).reshape(-1)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a square matrix")
    n = a.shape[0]
    if g.size != n:
        raise ValueError("G must have one entry per state")
    times = np.asarray(times_s, dtype=float)
    total = float(program.total_duration_s)
    times = _validate_times(times, total)
    boundaries = _program_boundaries(program)
    internal = np.unique(np.concatenate([times, boundaries]))
    internal = internal[(internal >= -1.0e-12) & (internal <= total + 1.0e-12)]
    internal = np.clip(internal, 0.0, total)
    if x0 is None:
        state = np.zeros(n, dtype=float)
    else:
        state = np.asarray(x0, dtype=float).reshape(-1).copy()
        if state.size != n:
            raise ValueError("x0 must have one entry per state")
        if np.any(~np.isfinite(state)):
            raise ValueError("x0 must contain only finite values")
    stage = np.asarray(program.temperature_at(internal), dtype=float)
    excursion = stage - float(ambient_temperature_C)
    n_internal = internal.size
    states = np.empty((n_internal, n), dtype=float)
    states[0] = state
    cache: dict[tuple[float, float], np.ndarray] = {}

    for k in range(n_internal - 1):
        dt = float(internal[k + 1] - internal[k])
        if dt <= 0.0:
            raise RuntimeError("Internal propagation times are not strictly increasing")
        u0 = float(excursion[k])
        u1 = float(excursion[k + 1])
        slope = (u1 - u0) / dt
        key = (round(slope, 12), round(dt, 12))
        transition = cache.get(key)
        if transition is None:
            f = np.zeros((n + 2, n + 2), dtype=float)
            f[:n, :n] = a
            f[:n, n] = g
            f[n, n + 1] = slope
            transition = expm(f * dt)
            cache[key] = transition
        augmented = np.empty(n + 2, dtype=float)
        augmented[:n] = state
        augmented[n] = u0
        augmented[n + 1] = 1.0
        next_augmented = transition @ augmented
        state = next_augmented[:n]
        states[k + 1] = state

    # Return only the requested times.
    index = np.searchsorted(internal, times)
    if np.any(index >= internal.size):
        raise RuntimeError("Requested propagation times were not retained")
    result = states[index].copy()
    if not use_absolute_temperature:
        return result
    return result + float(ambient_temperature_C)


def propagate_linear_system_multi(
    a: np.ndarray,
    g_matrix: np.ndarray,
    input_functions: Sequence[Any],
    program: Any,
    times_s: np.ndarray,
    *,
    ambient_temperature_C: float = 0.0,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Propagate a multi-input linear system with piecewise-linear inputs.

    ``g_matrix`` has shape ``(n_states, n_inputs)``.  Each input function must
    accept a 1D array of times and return one value per time.  This is used by
    the model-mismatch benchmark for an ambient-temperature fluctuation, whose
    contribution is an additional input to the hidden frame/scanner states.
    The stage input is normally one of the supplied functions.
    """
    a = np.asarray(a, dtype=float)
    g_matrix = np.asarray(g_matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a square matrix")
    n = a.shape[0]
    if g_matrix.ndim != 2 or g_matrix.shape[0] != n:
        raise ValueError("G must have shape (n_states, n_inputs)")
    p = g_matrix.shape[1]
    if len(input_functions) != p:
        raise ValueError("input_functions must match the number of G columns")
    times = np.asarray(times_s, dtype=float)
    total = float(program.total_duration_s)
    times = _validate_times(times, total)
    boundaries = _program_boundaries(program)
    internal = np.unique(np.concatenate([times, boundaries]))
    internal = internal[(internal >= -1.0e-12) & (internal <= total + 1.0e-12)]
    internal = np.clip(internal, 0.0, total)
    state = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).reshape(-1).copy()
    if state.size != n:
        raise ValueError("x0 must have one entry per state")
    if np.any(~np.isfinite(state)):
        raise ValueError("x0 must contain only finite values")
    input_values = np.column_stack(
        [np.asarray(function(internal), dtype=float) for function in input_functions]
    )
    if input_values.shape != (internal.size, p):
        raise ValueError("Input functions must return one value per time for each input")
    states = np.empty((internal.size, n), dtype=float)
    states[0] = state
    cache: dict[tuple[tuple[float, ...], float], np.ndarray] = {}
    for k in range(internal.size - 1):
        dt = float(internal[k + 1] - internal[k])
        if dt <= 0.0:
            raise RuntimeError("Internal propagation times are not strictly increasing")
        u0 = input_values[k]
        u1 = input_values[k + 1]
        slopes = (u1 - u0) / dt
        key = (tuple(np.round(slopes, 12).tolist()), round(dt, 12))
        transition = cache.get(key)
        if transition is None:
            f = np.zeros((n + p + 1, n + p + 1), dtype=float)
            f[:n, :n] = a
            f[:n, n : n + p] = g_matrix
            f[n : n + p, n + p] = slopes
            transition = expm(f * dt)
            cache[key] = transition
        augmented = np.empty(n + p + 1, dtype=float)
        augmented[:n] = state
        augmented[n : n + p] = u0
        augmented[n + p] = 1.0
        state = (transition @ augmented)[:n]
        states[k + 1] = state
    index = np.searchsorted(internal, times)
    if np.any(index >= internal.size):
        raise RuntimeError("Requested propagation times were not retained")
    return states[index].copy()


def simulate_holder_state_space(
    program: Any,
    thermal_config: ThermalConfig,
    output_times_s: Sequence[float] | None = None,
    *,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Simulate only the four holder excursions with the exact propagator.

    Used by the thermal identification module because holder regions are
    independent first-order states.  This is mathematically a restriction of
    the full six-state model, not a different physical model.
    """
    if output_times_s is None:
        times = np.asarray(program.time_grid(), dtype=float)
    else:
        times = np.asarray(output_times_s, dtype=float)
    taus = np.asarray(thermal_config.tau_holder_s, dtype=float)
    a = np.diag(-1.0 / taus)
    g = 1.0 / taus
    return propagate_linear_system(
        a,
        g,
        program,
        times,
        ambient_temperature_C=thermal_config.ambient_temperature_C,
        x0=x0,
    )


def simulate_thermal_state_space(
    program: Any,
    config: ThermalConfig,
    output_times_s: Sequence[float] | None = None,
    *,
    x0: np.ndarray | None = None,
    include_stage_boundaries: bool = False,
) -> ThermalResult:
    """Reproduce the Phase 1 thermal trajectory using the formal state-space model.

    The return type is the existing :class:`ThermalResult`, allowing the same
    drift and raster-scanner machinery to be reused.  The solver field is
    marked ``"exact_piecewise_linear"``.
    """
    if output_times_s is None:
        times = np.asarray(program.time_grid(), dtype=float)
    else:
        times = np.asarray(output_times_s, dtype=float)
    if include_stage_boundaries:
        boundaries = _program_boundaries(program)
        times = np.unique(np.concatenate([times, boundaries]))
        times = times[(times >= 0.0) & (times <= program.total_duration_s)]
    a, g = thermal_state_space_matrices(config)
    x = propagate_linear_system(
        a,
        g,
        program,
        times,
        ambient_temperature_C=config.ambient_temperature_C,
        x0=x0,
    )
    stage = np.asarray(program.temperature_at(times), dtype=float)
    u = stage - config.ambient_temperature_C
    rates = x @ a.T + u[:, None] * g[None, :]
    return ThermalResult(
        time_s=np.asarray(times, dtype=float),
        stage_temperature_C=stage,
        temperatures_C=x + config.ambient_temperature_C,
        rates_C_per_s=rates,
        phase=np.asarray(program.phase_at(times)),
        config=config,
        program=program,
        method="exact_piecewise_linear",
        rtol=0.0,
        atol=0.0,
        max_step_s=0.0,
    )


def state_space_model(
    thermal_config: ThermalConfig,
    drift_config: DriftModelConfig,
    *,
    sensor_indices: Sequence[int] | None = None,
    axes: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Return all linear operators of the complete observable model.

    The returned dictionary contains ``A``, ``G``, ``M``, ``C_T``, ``C_d``,
    ``b_T``, and ``b_d``.  Sensor biases and displacement offsets are zero in
    the nominal Phase 1 parameterization and can be supplied separately to an
    observation model.
    """
    a, g = thermal_state_space_matrices(thermal_config)
    m = feature_matrix()
    c_t = temperature_observation_matrix(sensor_indices)
    b = drift_config.matrix
    c_d = drift_observation_matrix(b, axes, features=m)
    return {
        "A": a,
        "G": g,
        "M": m,
        "C_T": c_t,
        "C_d": c_d,
        "b_T": np.zeros(c_t.shape[0], dtype=float),
        "b_d": np.zeros(c_d.shape[0], dtype=float),
    }


def equivalence_to_phase1(
    program: TemperatureProgramConfig,
    thermal_config: ThermalConfig,
    *,
    solver_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare state-space and Phase 1 ODE thermal trajectories.

    Returns maximum absolute temperature, feature, and rate discrepancies over
    the program export grid.  This is a numerical verification, not an
    experimental validation.
    """
    from .thermal_model import simulate_thermal

    kwargs = dict(solver_kwargs or {})
    baseline = simulate_thermal(
        program,
        thermal_config,
        output_times_s=program.time_grid(),
        **kwargs,
    )
    formal = simulate_thermal_state_space(
        program,
        thermal_config,
        output_times_s=program.time_grid(),
    )
    x_base = baseline.temperatures_C - thermal_config.ambient_temperature_C
    x_formal = formal.temperatures_C - thermal_config.ambient_temperature_C
    temp_diff = np.max(np.abs(baseline.temperatures_C - formal.temperatures_C))
    feature_diff = np.max(
        np.abs(thermal_features_from_states(x_base) - thermal_features_from_states(x_formal))
    )
    rate_diff = np.max(np.abs(baseline.rates_C_per_s - formal.rates_C_per_s))
    return {
        "n_samples": int(baseline.time_s.size),
        "max_abs_temperature_difference_C": float(temp_diff),
        "max_abs_feature_difference_K": float(feature_diff),
        "max_abs_rate_difference_C_per_s": float(rate_diff),
        "baseline_solver": "solve_ivp",
        "state_space_solver": formal.method,
        "absolute_tolerance_C": 1.0e-8,
        "rtol": float(kwargs.get("rtol", 1.0e-8)),
        "atol": float(kwargs.get("atol", 1.0e-10)),
    }


def feature_correlation(features: np.ndarray) -> dict[str, Any]:
    """Return singular values, rank, Gramian, and feature correlations."""
    matrix = np.asarray(features, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("features must be a 2D matrix")
    singular = np.linalg.svd(matrix, compute_uv=False)
    tol = np.finfo(float).eps * max(matrix.shape) * (singular[0] if singular.size else 0.0)
    rank = int(np.sum(singular > tol))
    covariance = matrix.T @ matrix
    scale = np.sqrt(np.maximum(np.diag(covariance), 1.0e-30))
    correlation = covariance / np.outer(scale, scale)
    return {
        "n_samples": int(matrix.shape[0]),
        "n_features": int(matrix.shape[1]),
        "rank": rank,
        "singular_values": singular.tolist(),
        "condition_number": float(singular[0] / singular[-1]) if singular[-1] > tol else None,
        "gramian": covariance.tolist(),
        "correlation": correlation.tolist(),
    }
