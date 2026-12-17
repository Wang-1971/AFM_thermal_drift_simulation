"""Optional physically reciprocal six-node thermal network.

The Phase 1 baseline has a directed one-way dependency ``holder -> frame/scanner``.
This module constructs an alternative hypothesis in which every conductive
connection is reciprocal (a symmetric conductance matrix), with positive heat
capacities and nonnegative conductances:

    C_i dT_i/dt = sum_j G_ij (T_j - T_i)
                  + G_stage_i (T_stage - T_i)
                  + G_ambient_i (T_ambient - T_i).

The frame/scanner nodes are connected to the holder nodes and to ambient with
conductances chosen to reproduce their nominal one-way time constants/gains
when reciprocal feedback is neglected.  Reciprocal feedback from the hidden
nodes to the holders is therefore a physically interpretable hypothesis, not
an artificial tuning solely for full-rank observability.  The baseline Phase 1
model remains a separate, preserved model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .state_space import propagate_linear_system
from .thermal_model import ThermalConfig, ThermalResult


@dataclass(frozen=True)
class ThermalNetworkConfig:
    """Positive-capacity, symmetric-conductance six-node thermal network."""

    name: str = "bidirectional_thermal_network"
    heat_capacities: tuple[float, float, float, float, float, float] = (1.0,) * 6
    conductance_matrix_J_per_K_s: tuple[tuple[float, ...], ...] = tuple(
        tuple(0.0 for _ in range(6)) for _ in range(6)
    )
    stage_conductance: tuple[float, float, float, float, float, float] = (0.0,) * 6
    ambient_conductance: tuple[float, float, float, float, float, float] = (0.0,) * 6
    ambient_temperature_C: float = 25.0

    def __post_init__(self) -> None:
        capacities = tuple(float(v) for v in self.heat_capacities)
        conductances = tuple(tuple(float(v) for v in row) for row in self.conductance_matrix_J_per_K_s)
        stage = tuple(float(v) for v in self.stage_conductance)
        ambient = tuple(float(v) for v in self.ambient_conductance)
        if len(capacities) != 6 or any(not np.isfinite(v) or v <= 0.0 for v in capacities):
            raise ValueError("heat_capacities must contain six finite positive values")
        if len(conductances) != 6 or any(len(row) != 6 for row in conductances):
            raise ValueError("conductance_matrix must be 6x6")
        g = np.asarray(conductances, dtype=float)
        if np.any(~np.isfinite(g)) or np.any(g < 0.0):
            raise ValueError("conductances must be finite and nonnegative")
        if np.any(np.abs(g - g.T) > 1.0e-12):
            raise ValueError("conductance_matrix must be symmetric for reciprocal conduction")
        if np.any(np.diag(g) != 0.0):
            raise ValueError("conductance_matrix diagonal must be zero; use stage/ambient terms")
        if len(stage) != 6 or len(ambient) != 6:
            raise ValueError("stage_conductance and ambient_conductance must contain six values")
        if any(not np.isfinite(v) or v < 0.0 for v in stage + ambient):
            raise ValueError("stage and ambient conductances must be finite and nonnegative")
        if not np.isfinite(self.ambient_temperature_C):
            raise ValueError("ambient_temperature_C must be finite")
        object.__setattr__(self, "heat_capacities", capacities)
        object.__setattr__(self, "conductance_matrix_J_per_K_s", conductances)
        object.__setattr__(self, "stage_conductance", stage)
        object.__setattr__(self, "ambient_conductance", ambient)

    def state_space_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(A, G)`` for temperature excursions above nominal ambient."""
        c = np.asarray(self.heat_capacities, dtype=float)
        g = np.asarray(self.conductance_matrix_J_per_K_s, dtype=float)
        stage = np.asarray(self.stage_conductance, dtype=float)
        ambient = np.asarray(self.ambient_conductance, dtype=float)
        a = np.zeros((6, 6), dtype=float)
        for i in range(6):
            a[i, i] = -(np.sum(g[i, :]) + stage[i] + ambient[i]) / c[i]
            for j in range(6):
                if i != j:
                    a[i, j] = g[i, j] / c[i]
        g_input = stage / c
        return a, g_input

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["heat_capacities"] = list(self.heat_capacities)
        data["conductance_matrix_J_per_K_s"] = [list(row) for row in self.conductance_matrix_J_per_K_s]
        data["stage_conductance"] = list(self.stage_conductance)
        data["ambient_conductance"] = list(self.ambient_conductance)
        return data


def build_bidirectional_network(
    thermal_config: ThermalConfig,
    *,
    holder_neighbour_coupling_fraction: float = 0.02,
    capacities: Sequence[float] | None = None,
) -> ThermalNetworkConfig:
    """Construct a reciprocal network from the nominal reduced-order parameters.

    With the reciprocal hidden-to-holder feedback partly removed, the hidden
    conductances reproduce the nominal hidden time constants and gains.  The
    retained symmetric connections make the frame and scanner weakly observable
    from holder sensors in the linear state-space sense.  Coupling strength is
    a physically motivated hypothesis parameter, not an observability tuning
    knob.
    """
    if holder_neighbour_coupling_fraction < 0.0:
        raise ValueError("holder_neighbour_coupling_fraction must be nonnegative")
    c = np.ones(6, dtype=float) if capacities is None else np.asarray(capacities, dtype=float)
    if c.shape != (6,) or np.any(c <= 0.0) or np.any(~np.isfinite(c)):
        raise ValueError("capacities must contain six positive finite values")
    g = np.zeros((6, 6), dtype=float)
    stage = np.zeros(6, dtype=float)
    ambient = np.zeros(6, dtype=float)
    taus_h = np.asarray(thermal_config.tau_holder_s, dtype=float)
    for i in range(4):
        stage[i] = c[i] / taus_h[i]
    for hidden, tau, gain in (
        (4, thermal_config.tau_frame_s, thermal_config.frame_gain),
        (5, thermal_config.tau_scanner_s, thermal_config.scanner_gain),
    ):
        # Total reciprocal conductance to the four holder regions.  In the
        # one-way limit, the hidden-state equation has gain/tau * mean(holder).
        total = c[hidden] * gain / tau
        per_holder = total / 4.0
        for i in range(4):
            g[hidden, i] = per_holder
            g[i, hidden] = per_holder
        ambient[hidden] = c[hidden] * (1.0 - gain) / tau
    # Nearest-neighbour conduction around the four holder corners.
    base_rates = 1.0 / taus_h
    for i, j in ((0, 1), (1, 3), (3, 2), (2, 0)):
        edge = holder_neighbour_coupling_fraction * 0.5 * (c[i] * base_rates[i] + c[j] * base_rates[j])
        g[i, j] += edge
        g[j, i] += edge
    return ThermalNetworkConfig(
        name="bidirectional_thermal_network",
        heat_capacities=tuple(float(v) for v in c),
        conductance_matrix_J_per_K_s=tuple(tuple(float(v) for v in row) for row in g),
        stage_conductance=tuple(float(v) for v in stage),
        ambient_conductance=tuple(float(v) for v in ambient),
        ambient_temperature_C=thermal_config.ambient_temperature_C,
    )


def simulate_network(
    program: Any,
    network: ThermalNetworkConfig,
    output_times_s: Sequence[float] | None = None,
) -> ThermalResult:
    """Simulate the reciprocal network and return the shared trajectory type."""
    times = (
        np.asarray(program.time_grid(), dtype=float)
        if output_times_s is None
        else np.asarray(output_times_s, dtype=float)
    )
    a, g_input = network.state_space_matrices()
    x = propagate_linear_system(
        a,
        g_input,
        program,
        times,
        ambient_temperature_C=network.ambient_temperature_C,
    )
    stage = np.asarray(program.temperature_at(times), dtype=float)
    rates = x @ a.T + (stage - network.ambient_temperature_C)[:, None] * g_input[None, :]
    # Reuse ThermalConfig purely for the common ThermalResult container.  The
    # network itself is the alternative model; this compatibility object is
    # not used to identify it as the baseline six-state model.
    compatibility = ThermalConfig(
        tau_holder_s=(1.0, 1.0, 1.0, 1.0),
        tau_frame_s=1.0,
        tau_scanner_s=1.0,
        frame_gain=0.0,
        scanner_gain=0.0,
        ambient_temperature_C=network.ambient_temperature_C,
    )
    return ThermalResult(
        time_s=times,
        stage_temperature_C=stage,
        temperatures_C=x + network.ambient_temperature_C,
        rates_C_per_s=rates,
        phase=np.asarray(program.phase_at(times)),
        config=compatibility,
        program=program,
        method="bidirectional_thermal_network",
    )


__all__ = [
    "ThermalNetworkConfig",
    "build_bidirectional_network",
    "simulate_network",
]
