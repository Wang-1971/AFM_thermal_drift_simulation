"""Thermal state observability and sensor-subset analysis.

The baseline state-space model is

    dx/dt = A x + G u
    y     = C x

with six thermal states.  For holder-only temperature measurements, the frame
and scanner states do not feed back into the holders.  They are therefore
structurally unobservable: no number of holder sensors can distinguish them in
the linear state-space sense.  This module demonstrates that structural result
and separately quantifies the finite-horizon observability Gramian under
different measurement configurations and all 15 nonempty holder-sensor subsets.

Forward computation of hidden states with known parameters and initial
conditions is not state reconstruction from measured outputs.  No Kalman
filter or state observer is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm

from .drift_model import AXIS_NAMES
from .state_space import (
    drift_observation_matrix,
    temperature_observation_matrix,
    thermal_state_space_matrices,
)
from .thermal_model import ThermalConfig
from .thermal_network import (
    ThermalNetworkConfig,
    build_bidirectional_network,
    simulate_network,
)


@dataclass(frozen=True)
class ObservabilityConfig:
    """Scaling, horizon, and numerical-rank settings."""

    horizon_s: float = 2400.0
    gramian_max_step_s: float = 1.0
    temperature_noise_std_C: float = 0.035
    drift_noise_std_nm: tuple[float, float, float] = (0.75, 0.75, 0.20)
    rank_tolerance: float = 1.0e-9
    state_scale_floor: float = 1.0e-4

    def __post_init__(self) -> None:
        if self.horizon_s <= 0.0:
            raise ValueError("horizon_s must be positive")
        if self.gramian_max_step_s <= 0.0:
            raise ValueError("gramian_max_step_s must be positive")
        if self.temperature_noise_std_C <= 0.0:
            raise ValueError("temperature_noise_std_C must be positive")
        if len(self.drift_noise_std_nm) != 3 or any(v <= 0.0 for v in self.drift_noise_std_nm):
            raise ValueError("drift_noise_std_nm must contain three positive values")
        if self.rank_tolerance <= 0.0:
            raise ValueError("rank_tolerance must be positive")


@dataclass
class ObservabilityResult:
    """Observability metrics for one measurement configuration."""

    label: str
    kind: str
    sensor_indices: tuple[int, ...]
    drift_axes: tuple[str, ...]
    state_scales: np.ndarray
    output_names: tuple[str, ...]
    observability_matrix: np.ndarray
    rank: int
    singular_values: np.ndarray
    gramian: np.ndarray
    gramian_eigenvalues: np.ndarray
    condition_number: float | None
    effective_observable_dimension: int
    noise_amplification: float | None
    hidden_column_norm: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "kind": self.kind,
            "sensor_indices": list(self.sensor_indices),
            "drift_axes": list(self.drift_axes),
            "state_scales": self.state_scales.tolist(),
            "output_names": list(self.output_names),
            "rank": self.rank,
            "singular_values": self.singular_values.tolist(),
            "gramian": self.gramian.tolist(),
            "gramian_eigenvalues": self.gramian_eigenvalues.tolist(),
            "condition_number": self.condition_number,
            "effective_observable_dimension": self.effective_observable_dimension,
            "noise_amplification": self.noise_amplification,
            "hidden_column_norm": self.hidden_column_norm,
            "metadata": self.metadata,
        }


def _thermal_state_scales(
    program: Any,
    thermal_config: ThermalConfig,
    *,
    floor: float = 1.0e-4,
) -> np.ndarray:
    from .state_space import simulate_thermal_state_space

    result = simulate_thermal_state_space(program, thermal_config)
    x = result.temperatures_C - thermal_config.ambient_temperature_C
    scales = np.max(np.abs(x), axis=0)
    return np.maximum(scales, floor)


def _scaled_matrices(
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    sensor_indices: Sequence[int],
    drift_axes: Sequence[str],
    state_scales: np.ndarray,
    config: ObservabilityConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    a, _ = thermal_state_space_matrices(thermal_config)
    scale = np.asarray(state_scales, dtype=float)
    if scale.shape != (6,) or np.any(scale <= 0.0):
        raise ValueError("state_scales must contain six positive values")
    c_temp = temperature_observation_matrix(sensor_indices) / config.temperature_noise_std_C
    names: list[str] = [f"temperature_sensor_{int(i) + 1}" for i in sensor_indices]
    rows = [c_temp]
    if drift_axes:
        c_drift_raw = drift_observation_matrix(coupling_matrix, drift_axes)
        noise = np.asarray(
            [config.drift_noise_std_nm[AXIS_NAMES.index(axis)] for axis in drift_axes],
            dtype=float,
        )
        c_drift = c_drift_raw / noise[:, None]
        rows.append(c_drift)
        names.extend(f"drift_{axis}" for axis in drift_axes)
    c_raw = np.vstack(rows)
    s_inv = np.diag(1.0 / scale)
    s = np.diag(scale)
    a_scaled = s_inv @ a @ s
    c_scaled = c_raw @ s
    return a_scaled, c_scaled, s, tuple(names)


def observability_matrix(a: np.ndarray, c: np.ndarray, order: int | None = None) -> np.ndarray:
    """Return ``[C; CA; ...; CA^(n-1)]`` from directly exposed matrices."""
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    n = a.shape[0]
    if a.shape != (n, n):
        raise ValueError("A must be square")
    if c.ndim != 2 or c.shape[1] != n:
        raise ValueError("C must have shape (n_outputs, n_states)")
    if order is None:
        order = n
    blocks = []
    current = c.copy()
    for _ in range(order):
        blocks.append(current)
        current = current @ a
    return np.vstack(blocks)


def finite_horizon_observability_gramian(
    a: np.ndarray,
    c: np.ndarray,
    horizon_s: float,
    *,
    max_step_s: float = 1.0,
) -> np.ndarray:
    """Compute a finite-horizon observability Gramian stably.

    The integral ``W(T) = integral_0^T exp(A^T t) C^T C exp(A t) dt`` is
    evaluated with the trapezoidal rule on the exact sampled transition
    ``exp(A dt)``.  The Van Loan block-exponential form is elegant but loses
    numerical definiteness for long horizons and the very weak reciprocal-mode
    pathways in this model, so the recurrence form is used instead.
    """
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    if horizon_s <= 0.0:
        raise ValueError("horizon_s must be positive")
    if max_step_s <= 0.0:
        raise ValueError("max_step_s must be positive")
    steps = max(50, int(np.ceil(float(horizon_s) / float(max_step_s))))
    dt = float(horizon_s) / steps
    transition = expm(a * dt)
    gramian = np.zeros((a.shape[0], a.shape[0]), dtype=float)
    current = c.copy()
    for _ in range(steps):
        following = current @ transition
        gramian += 0.5 * (current.T @ current + following.T @ following) * dt
        current = following
    return 0.5 * (gramian + gramian.T)


def analyze_configuration(
    label: str,
    *,
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    sensor_indices: Sequence[int],
    drift_axes: Sequence[str] = (),
    config: ObservabilityConfig | None = None,
    state_scales: np.ndarray | None = None,
    kind: str = "phase1_baseline",
    state_space: tuple[np.ndarray, np.ndarray] | None = None,
) -> ObservabilityResult:
    """Compute observability diagnostics for one sensor/drift configuration."""
    cfg = config or ObservabilityConfig()
    sensors = tuple(int(i) for i in sensor_indices)
    axes = tuple(str(a).lower() for a in drift_axes)
    scales = (
        _thermal_state_scales(program, thermal_config, floor=cfg.state_scale_floor)
        if state_scales is None
        else np.asarray(state_scales, dtype=float)
    )
    if state_space is None:
        a_scaled, c_scaled, _, output_names = _scaled_matrices(
            thermal_config, coupling_matrix, sensors, axes, scales, cfg
        )
    else:
        # The caller supplies already physical A (6x6).  We still apply state
        # scaling and measurement weighting here for consistent comparison.
        a_raw = np.asarray(state_space[0], dtype=float)
        s = np.diag(scales)
        s_inv = np.diag(1.0 / scales)
        a_scaled = s_inv @ a_raw @ s
        c_temp = temperature_observation_matrix(sensors) / cfg.temperature_noise_std_C
        names = [f"temperature_sensor_{int(i) + 1}" for i in sensors]
        rows = [c_temp]
        if axes:
            c_drift_raw = drift_observation_matrix(coupling_matrix, axes)
            noise = np.array(
                [cfg.drift_noise_std_nm[AXIS_NAMES.index(axis)] for axis in axes],
                dtype=float,
            )
            rows.append(c_drift_raw / noise[:, None])
            names.extend(f"drift_{axis}" for axis in axes)
        c_scaled = np.vstack(rows) @ s
        output_names = tuple(names)
    obs = observability_matrix(a_scaled, c_scaled, order=6)
    singular = np.linalg.svd(obs, compute_uv=False)
    tolerance = cfg.rank_tolerance * max(obs.shape) * (singular[0] if singular.size else 0.0)
    rank = int(np.sum(singular > tolerance))
    gramian = finite_horizon_observability_gramian(
        a_scaled, c_scaled, cfg.horizon_s, max_step_s=cfg.gramian_max_step_s
    )
    eigvals = np.linalg.eigvalsh(gramian)[::-1]
    eig_floor = max(np.max(np.abs(eigvals)) * 1e-14, 1.0e-30) if eigvals.size else 1e-30
    effective = int(np.sum(eigvals > eig_floor))
    condition = None
    if singular.size and singular[-1] > tolerance:
        condition = float(singular[0] / singular[-1])
    noise_amp = None
    if rank > 0 and eigvals.size >= rank:
        smallest_observable = float(eigvals[rank - 1])
        if smallest_observable > 0.0:
            noise_amp = float(1.0 / np.sqrt(smallest_observable))
    hidden_cols = obs[:, [4, 5]] if obs.shape[1] == 6 else obs[:, []]
    hidden_norm = float(np.linalg.norm(hidden_cols)) if hidden_cols.size else 0.0
    return ObservabilityResult(
        label=label,
        kind=kind,
        sensor_indices=sensors,
        drift_axes=axes,
        state_scales=scales,
        output_names=output_names,
        observability_matrix=obs,
        rank=rank,
        singular_values=singular,
        gramian=gramian,
        gramian_eigenvalues=eigvals,
        condition_number=condition,
        effective_observable_dimension=effective,
        noise_amplification=noise_amp,
        hidden_column_norm=hidden_norm,
        metadata={
            "horizon_s": cfg.horizon_s,
            "temperature_noise_std_C": cfg.temperature_noise_std_C,
            "drift_noise_std_nm": list(cfg.drift_noise_std_nm),
            "state_scaling": "per-state maximum absolute excursion over the reference protocol",
            "output_scaling": "rows divided by nominal measurement standard deviation",
            "rank_tolerance": float(tolerance),
            "finite_horizon_gramian": (
                "trapezoidal integral of exp(A^T t) C^T C exp(A t) using exact "
                "discrete transition matrices; max step 1 s by default"
            ),
            "note": (
                "Rank and Gramian diagnostics are local/linear. Hidden states can be "
                "computed by a forward model with known parameters; that is not output-based "
                "state reconstruction."
            ),
        },
    )


def named_measurement_configurations() -> tuple[dict[str, Any], ...]:
    """The six configurations requested in Module I."""
    return (
        {"label": "1_holder_sensor", "sensors": (0,), "drift_axes": ()},
        {"label": "2_holder_sensors", "sensors": (0, 1), "drift_axes": ()},
        {"label": "3_holder_sensors", "sensors": (0, 1, 2), "drift_axes": ()},
        {"label": "4_holder_sensors", "sensors": (0, 1, 2, 3), "drift_axes": ()},
        {"label": "4_holder_sensors_plus_XY", "sensors": (0, 1, 2, 3), "drift_axes": ("x", "y")},
        {"label": "4_holder_sensors_plus_XYZ", "sensors": (0, 1, 2, 3), "drift_axes": ("x", "y", "z")},
    )


def analyze_named_configurations(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    config: ObservabilityConfig | None = None,
) -> dict[str, ObservabilityResult]:
    """Evaluate the six main measurement configurations."""
    cfg = config or ObservabilityConfig()
    scales = _thermal_state_scales(program, thermal_config, floor=cfg.state_scale_floor)
    results: dict[str, ObservabilityResult] = {}
    for entry in named_measurement_configurations():
        result = analyze_configuration(
            entry["label"],
            program=program,
            thermal_config=thermal_config,
            coupling_matrix=coupling_matrix,
            sensor_indices=entry["sensors"],
            drift_axes=entry["drift_axes"],
            config=cfg,
            state_scales=scales,
        )
        results[entry["label"]] = result
    return results


def analyze_all_sensor_subsets(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    config: ObservabilityConfig | None = None,
) -> list[ObservabilityResult]:
    """Evaluate all 15 nonempty subsets of holder sensors.

    For each subset, temperature-only, temperature+X/Y, and temperature+X/Y/Z
    configurations are returned.  The full five-way XYZ subset is the most
    informative configuration in the table.
    """
    cfg = config or ObservabilityConfig()
    scales = _thermal_state_scales(program, thermal_config, floor=cfg.state_scale_floor)
    results: list[ObservabilityResult] = []
    for mask in range(1, 16):
        sensors = tuple(i for i in range(4) if mask & (1 << i))
        for drift_label, axes in (
            ("temperature_only", ()),
            ("with_XY_drift", ("x", "y")),
            ("with_XYZ_drift", ("x", "y", "z")),
        ):
            label = f"sensors_{''.join(str(i + 1) for i in sensors)}_{drift_label}"
            results.append(
                analyze_configuration(
                    label,
                    program=program,
                    thermal_config=thermal_config,
                    coupling_matrix=coupling_matrix,
                    sensor_indices=sensors,
                    drift_axes=axes,
                    config=cfg,
                    state_scales=scales,
                )
            )
    return results


def holder_only_unobservability_report(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    config: ObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Demonstrate the structural unobservability of hidden states from holder temperatures."""
    cfg = config or ObservabilityConfig()
    scales = _thermal_state_scales(program, thermal_config, floor=cfg.state_scale_floor)
    rows: list[dict[str, Any]] = []
    for mask in range(1, 16):
        sensors = tuple(i for i in range(4) if mask & (1 << i))
        result = analyze_configuration(
            f"sensors_{''.join(str(i + 1) for i in sensors)}",
            program=program,
            thermal_config=thermal_config,
            coupling_matrix=coupling_matrix,
            sensor_indices=sensors,
            drift_axes=(),
            config=cfg,
            state_scales=scales,
        )
        rows.append(
            {
                "sensor_indices": list(sensors),
                "rank": result.rank,
                "expected_rank_from_observed_holders": len(sensors),
                "hidden_column_norm": result.hidden_column_norm,
                "all_four_hidden_columns_zero": result.hidden_column_norm <= 1.0e-12,
            }
        )
    a, _ = thermal_state_space_matrices(thermal_config)
    c = temperature_observation_matrix((0, 1, 2, 3))
    obs = observability_matrix(a, c, order=6)
    return {
        "subsets": rows,
        "all_holder_subset_hidden_column_norm": float(np.linalg.norm(obs[:, [4, 5]])),
        "mathematical_reason": (
            "In the Phase 1 topology A is block lower triangular, "
            "A = [[A_hh, 0], [A_fh, A_ff]], and C=[C_h, 0]. Therefore C A^k has "
            "zero columns for frame and scanner for every k. The hidden states "
            "never affect a holder-only output."
        ),
        "not_resolved_by_more_holder_sensors": True,
        "forward_vs_reconstruction": (
            "A forward simulation with known thermal parameters and known initial "
            "conditions computes hidden states internally. That is not reconstruction "
            "of unknown hidden states from measured holder temperatures."
        ),
    }


def analyze_bidirectional_network_observability(
    program: Any,
    thermal_config: ThermalConfig,
    coupling_matrix: np.ndarray,
    *,
    holder_neighbour_coupling_fraction: float = 0.02,
    config: ObservabilityConfig | None = None,
) -> dict[str, Any]:
    """Compare the baseline and reciprocal-network observability."""
    cfg = config or ObservabilityConfig()
    network = build_bidirectional_network(
        thermal_config,
        holder_neighbour_coupling_fraction=holder_neighbour_coupling_fraction,
    )
    a_net, _ = network.state_space_matrices()
    # Use the network's own state scales for a self-consistent spectrum.
    net_result = simulate_network(program, network)
    x_net = net_result.temperatures_C - network.ambient_temperature_C
    net_scales = np.maximum(np.max(np.abs(x_net), axis=0), cfg.state_scale_floor)
    network_config = [
        analyze_configuration(
            "bidirectional_4_sensors",
            program=program,
            thermal_config=thermal_config,
            coupling_matrix=coupling_matrix,
            sensor_indices=(0, 1, 2, 3),
            drift_axes=(),
            config=cfg,
            state_scales=net_scales,
            kind="bidirectional_network",
            state_space=(a_net, np.zeros(6)),
        ),
        analyze_configuration(
            "bidirectional_4_sensors_plus_XYZ",
            program=program,
            thermal_config=thermal_config,
            coupling_matrix=coupling_matrix,
            sensor_indices=(0, 1, 2, 3),
            drift_axes=("x", "y", "z"),
            config=cfg,
            state_scales=net_scales,
            kind="bidirectional_network",
            state_space=(a_net, np.zeros(6)),
        ),
    ]
    baseline = analyze_named_configurations(
        program, thermal_config, coupling_matrix, config=cfg
    )
    return {
        "network": network.to_dict(),
        "baseline": {
            key: baseline[key].to_dict()
            for key in ("4_holder_sensors", "4_holder_sensors_plus_XYZ")
        },
        "bidirectional": {result.label: result.to_dict() for result in network_config},
        "interpretation": (
            "Reciprocal coupling creates an observable pathway from hidden nodes to "
            "holder sensors, so the theoretical rank can increase. The reciprocal "
            "conductances are weak, so the corresponding Gramian eigenvalues are small "
            "and noise sensitivity remains severe. This is an unvalidated hypothesis, "
            "not a claim that the physical frame/scanner states are observable."
        ),
        "caveat": (
            "The alternative network was constructed from positive capacities and "
            "symmetric conductances, not tuned to maximize rank. Experimental "
            "validation of the reciprocal connections is required."
        ),
    }


__all__ = [
    "ObservabilityConfig",
    "ObservabilityResult",
    "observability_matrix",
    "finite_horizon_observability_gramian",
    "analyze_configuration",
    "named_measurement_configurations",
    "analyze_named_configurations",
    "analyze_all_sensor_subsets",
    "holder_only_unobservability_report",
    "analyze_bidirectional_network_observability",
]
