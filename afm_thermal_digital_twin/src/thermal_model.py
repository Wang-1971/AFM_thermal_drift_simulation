"""Reduced-order, six-state lumped-parameter AFM thermal model.

The model is a *phenomenological* reduced-order thermal network, not a
finite-element heat-transfer calculation.  Its six states are effective
temperatures of:

* four spatially distributed sample-holder regions (T1--T4, at NW, NE, SW, and
  SE corners of the holder);
* the instrument frame (T_frame, hidden from the four holder sensors); and
* the piezoelectric scanner assembly (T_scanner, also hidden from the sensors).

Equations
---------
For i = 1..4::

    dT_i/dt = (T_stage(t) - T_i) / tau_i

For the frame and scanner::

    dT_frame/dt  = (T_ambient + g_frame  * (T_mean - T_ambient) - T_frame)  / tau_frame
    dT_scanner/dt = (T_ambient + g_scanner* (T_mean - T_ambient) - T_scanner)/ tau_scanner

with T_mean = (T1 + T2 + T3 + T4) / 4.  These are effective first-order
responses motivated by a general heat balance

    C_i dT_i/dt = sum_j G_ij (T_j - T_i) + Q_i(t).

The time constants and gains here are illustrative effective parameters.  They
are not measured material properties of a particular AFM, and the outputs
must not be presented as quantitatively validated predictions without
calibration against independent measurements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from .temperature_program import TemperatureProgramConfig


HOLDER_STATE_NAMES: tuple[str, ...] = ("holder_1", "holder_2", "holder_3", "holder_4")
THERMAL_STATE_NAMES: tuple[str, ...] = (
    "holder_1",
    "holder_2",
    "holder_3",
    "holder_4",
    "frame",
    "scanner",
)
THERMAL_STATE_LABELS: tuple[str, ...] = (
    "T1 NW holder",
    "T2 NE holder",
    "T3 SW holder",
    "T4 SE holder",
    "T5 frame",
    "T6 scanner",
)
STAGE_COLUMNS: tuple[str, ...] = (
    "holder_1_true_C",
    "holder_2_true_C",
    "holder_3_true_C",
    "holder_4_true_C",
    "frame_temperature_C",
    "scanner_temperature_C",
)
RATE_COLUMNS: tuple[str, ...] = (
    "holder_1_rate_C_per_s",
    "holder_2_rate_C_per_s",
    "holder_3_rate_C_per_s",
    "holder_4_rate_C_per_s",
    "frame_rate_C_per_s",
    "scanner_rate_C_per_s",
)


@dataclass(frozen=True)
class ThermalConfig:
    """Configuration of the six-state effective thermal network.

    Attributes
    ----------
    tau_holder_s:
        Time constants of the four holder regions, in seconds.
    tau_frame_s, tau_scanner_s:
        Time constants of the hidden frame and scanner states.
    frame_gain, scanner_gain:
        Effective thermal gains in [0, 1].  They set how strongly the hidden
        states follow the holder-mean excursion above ambient.
    ambient_temperature_C:
        Constant ambient temperature.  All states start at this temperature.

    Notes
    -----
    The time constants and gains are *effective* parameters of a reduced-order
    model.  They are not material properties.  For example, a holder-region
    time constant aggregates heat capacity, conductance to the stage, and
    internal redistribution that are not resolved geometrically.
    """

    tau_holder_s: tuple[float, float, float, float] = (35.0, 70.0, 100.0, 150.0)
    tau_frame_s: float = 420.0
    tau_scanner_s: float = 210.0
    frame_gain: float = 0.45
    scanner_gain: float = 0.75
    ambient_temperature_C: float = 25.0

    def __post_init__(self) -> None:
        holders = tuple(float(v) for v in self.tau_holder_s)
        if len(holders) != 4:
            raise ValueError("tau_holder_s must contain exactly four time constants")
        object.__setattr__(self, "tau_holder_s", holders)
        scalar_values = {
            "tau_frame_s": self.tau_frame_s,
            "tau_scanner_s": self.tau_scanner_s,
            "frame_gain": self.frame_gain,
            "scanner_gain": self.scanner_gain,
            "ambient_temperature_C": self.ambient_temperature_C,
        }
        for key, value in scalar_values.items():
            if not np.isfinite(value):
                raise ValueError(f"{key} must be finite, got {value!r}")
        for value in holders:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "All holder time constants must be finite and strictly positive, "
                    f"got {holders!r}"
                )
        if self.tau_frame_s <= 0.0 or self.tau_scanner_s <= 0.0:
            raise ValueError("tau_frame_s and tau_scanner_s must be strictly positive")
        if not (0.0 <= self.frame_gain <= 1.0):
            raise ValueError("frame_gain must lie in [0, 1]")
        if not (0.0 <= self.scanner_gain <= 1.0):
            raise ValueError("scanner_gain must lie in [0, 1]")
        if self.ambient_temperature_C < -273.15:
            raise ValueError("ambient_temperature_C is below absolute zero")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["tau_holder_s"] = list(self.tau_holder_s)
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ThermalConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown thermal-config keys: {sorted(unknown)}")
        data = {key: values[key] for key in values if key in allowed}
        if "tau_holder_s" in data:
            data["tau_holder_s"] = tuple(float(v) for v in data["tau_holder_s"])
        return cls(**data)


@dataclass
class ThermalResult:
    """Six-state thermal trajectory on a common time grid."""

    time_s: np.ndarray
    stage_temperature_C: np.ndarray
    temperatures_C: np.ndarray
    rates_C_per_s: np.ndarray
    phase: np.ndarray
    config: ThermalConfig
    program: TemperatureProgramConfig
    method: str = "RK45"
    rtol: float = 1.0e-8
    atol: float = 1.0e-10
    max_step_s: float = 5.0

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.stage_temperature_C = np.asarray(self.stage_temperature_C, dtype=float)
        self.temperatures_C = np.asarray(self.temperatures_C, dtype=float)
        self.rates_C_per_s = np.asarray(self.rates_C_per_s, dtype=float)
        if self.temperatures_C.ndim != 2 or self.temperatures_C.shape[1] != 6:
            raise ValueError("temperatures_C must have shape (n_times, 6)")
        n = self.time_s.size
        if self.temperatures_C.shape[0] != n or self.rates_C_per_s.shape != (n, 6):
            raise ValueError("ThermalResult arrays are not length-consistent")
        if self.stage_temperature_C.shape != (n,) or self.phase.shape != (n,):
            raise ValueError("ThermalResult stage/phase arrays are not length-consistent")

    # ------------------------------------------------------------------
    # Convenient labeled access
    # ------------------------------------------------------------------
    @property
    def holder_temperatures_C(self) -> np.ndarray:
        return self.temperatures_C[:, :4]

    @property
    def frame_temperature_C(self) -> np.ndarray:
        return self.temperatures_C[:, 4]

    @property
    def scanner_temperature_C(self) -> np.ndarray:
        return self.temperatures_C[:, 5]

    @property
    def holder_mean_C(self) -> np.ndarray:
        return self.temperatures_C[:, :4].mean(axis=1)

    @property
    def temperature_difference_EW_K(self) -> np.ndarray:
        t = self.temperatures_C
        return (t[:, 1] + t[:, 3] - t[:, 0] - t[:, 2]) / 2.0

    @property
    def temperature_difference_NS_K(self) -> np.ndarray:
        t = self.temperatures_C
        return (t[:, 0] + t[:, 1] - t[:, 2] - t[:, 3]) / 2.0

    @property
    def holder_mean_rate_C_per_s(self) -> np.ndarray:
        return self.rates_C_per_s[:, :4].mean(axis=1)

    @property
    def temperature_difference_EW_rate_K_per_s(self) -> np.ndarray:
        r = self.rates_C_per_s
        return (r[:, 1] + r[:, 3] - r[:, 0] - r[:, 2]) / 2.0

    @property
    def temperature_difference_NS_rate_K_per_s(self) -> np.ndarray:
        r = self.rates_C_per_s
        return (r[:, 0] + r[:, 1] - r[:, 2] - r[:, 3]) / 2.0

    def as_dataframe(self):
        """Return a labeled, synchronized thermal trajectory DataFrame."""
        import pandas as pd

        data: dict[str, np.ndarray] = {
            "time_s": self.time_s,
            "phase": self.phase,
            "stage_temperature_C": self.stage_temperature_C,
        }
        for idx, column in enumerate(STAGE_COLUMNS):
            data[column] = self.temperatures_C[:, idx]
        for idx, column in enumerate(RATE_COLUMNS):
            data[column] = self.rates_C_per_s[:, idx]
        data["holder_mean_C"] = self.holder_mean_C
        data["temperature_difference_EW_K"] = self.temperature_difference_EW_K
        data["temperature_difference_NS_K"] = self.temperature_difference_NS_K
        return pd.DataFrame(data)

    def subset(self, times_s: Sequence[float] | np.ndarray) -> "ThermalResult":
        """Return a result at times already present in this trajectory.

        This is used to select the requested export grid after the solver has
        been evaluated on the union of export, sensor, and stage-boundary times.
        Exact membership is required to avoid silently interpolating.
        """
        requested = np.asarray(times_s, dtype=float)
        if requested.ndim != 1 or requested.size == 0:
            raise ValueError("times_s must be a non-empty one-dimensional array")
        indices = np.searchsorted(self.time_s, requested)
        if np.any(indices >= self.time_s.size):
            raise ValueError("Requested times are not all present in the thermal trajectory")
        if not np.allclose(self.time_s[indices], requested, rtol=0.0, atol=1.0e-9):
            raise ValueError("Requested times are not all present in the thermal trajectory")
        return replace(
            self,
            time_s=self.time_s[indices].copy(),
            stage_temperature_C=self.stage_temperature_C[indices].copy(),
            temperatures_C=self.temperatures_C[indices].copy(),
            rates_C_per_s=self.rates_C_per_s[indices].copy(),
            phase=self.phase[indices].copy(),
        )


def thermal_state_rates(
    stage_temperature_C: float | np.ndarray,
    temperatures_C: np.ndarray,
    config: ThermalConfig,
) -> np.ndarray:
    """Evaluate the six thermal time derivatives.

    ``temperatures_C`` has shape ``(6,)`` or ``(n, 6)``.  ``stage_temperature_C``
    is a scalar or an array of length n.  This function is used both by the ODE
    right-hand side and for the analytic drift-velocity calculation.
    """
    state = np.asarray(temperatures_C, dtype=float)
    if state.shape[-1] != 6:
        raise ValueError("temperatures_C must end with a dimension of length 6")
    stage = np.asarray(stage_temperature_C, dtype=float)
    if stage.ndim > 1:
        raise ValueError("stage_temperature_C must be scalar or one-dimensional")
    if state.ndim == 1 and stage.ndim == 1 and stage.size != 1:
        raise ValueError("A scalar thermal state requires a scalar stage temperature")
    if state.ndim == 2 and stage.ndim == 1 and stage.size != state.shape[0]:
        raise ValueError("Array stage temperatures must match the state array length")

    holders = state[..., :4]
    frame = state[..., 4]
    scanner = state[..., 5]
    mean = holders.mean(axis=-1)
    tau_holder = np.asarray(config.tau_holder_s, dtype=float)
    stage_col = np.expand_dims(stage, axis=-1)

    d_holders = (stage_col - holders) / tau_holder
    frame_target = config.ambient_temperature_C + config.frame_gain * (
        mean - config.ambient_temperature_C
    )
    scanner_target = config.ambient_temperature_C + config.scanner_gain * (
        mean - config.ambient_temperature_C
    )
    d_frame = (frame_target - frame) / config.tau_frame_s
    d_scanner = (scanner_target - scanner) / config.tau_scanner_s
    return np.concatenate(
        [d_holders, np.expand_dims(d_frame, axis=-1), np.expand_dims(d_scanner, axis=-1)],
        axis=-1,
    )


def _validate_output_times(
    times_s: Sequence[float] | np.ndarray, total_duration_s: float
) -> np.ndarray:
    requested = np.asarray(times_s, dtype=float)
    if requested.ndim != 1 or requested.size == 0:
        raise ValueError("output_times_s must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(requested)):
        raise ValueError("output_times_s must contain only finite values")
    if np.any(np.diff(requested) <= 0.0):
        raise ValueError("output_times_s must be strictly increasing")
    tolerance = 1.0e-9 * max(1.0, total_duration_s)
    if requested[0] < -tolerance or requested[-1] > total_duration_s + tolerance:
        raise ValueError(
            f"output_times_s must lie within [0, {total_duration_s:.12g}] s"
        )
    return np.clip(requested, 0.0, total_duration_s)


def simulate_thermal(
    program: TemperatureProgramConfig,
    config: ThermalConfig,
    output_times_s: Sequence[float] | np.ndarray | None = None,
    *,
    method: str = "RK45",
    rtol: float = 1.0e-8,
    atol: float = 1.0e-10,
    max_step_s: float = 5.0,
    include_stage_boundaries: bool = False,
) -> ThermalResult:
    """Integrate the six-state thermal model with :func:`scipy.integrate.solve_ivp`.

    The integration is split at the four stage boundaries so that the finite
    jumps in the prescribed stage-temperature slope are handled cleanly.  All
    states start at ``config.ambient_temperature_C``.

    Parameters
    ----------
    output_times_s:
        Strictly increasing output times.  Defaults to
        ``program.time_grid()``.  Stage boundaries are always used internally
        as integration split points, independently of this output grid.
    include_stage_boundaries:
        If True, append the stage boundaries to the returned output times.
    """
    if not np.isfinite(max_step_s) or max_step_s <= 0.0:
        raise ValueError("max_step_s must be finite and strictly positive")
    if not np.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("rtol must be finite and strictly positive")
    if not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be finite and strictly positive")

    requested = (
        program.time_grid()
        if output_times_s is None
        else _validate_output_times(output_times_s, program.total_duration_s)
    )
    if include_stage_boundaries:
        requested = np.unique(
            np.concatenate([requested, program.stage_boundaries_s])
        )
        requested = np.sort(requested)

    boundaries = program.stage_boundaries_s
    internal_times = np.unique(np.concatenate([requested, boundaries]))
    states = np.empty((internal_times.size, 6), dtype=float)
    state = np.full(6, config.ambient_temperature_C, dtype=float)

    def rhs(time: float, y: np.ndarray) -> np.ndarray:
        return thermal_state_rates(program.temperature_at(time), y, config)

    collected_count = 0
    tolerance = 1.0e-10 * max(1.0, program.total_duration_s)
    for seg_index in range(4):
        start = float(boundaries[seg_index])
        end = float(boundaries[seg_index + 1])
        mask = (internal_times >= start - tolerance) & (internal_times <= end + tolerance)
        seg_times = internal_times[mask]
        if seg_index > 0:
            # The segment start was already returned by the preceding segment.
            seg_times = seg_times[seg_times > start + tolerance]
        if seg_times.size == 0:
            # This segment contains no requested output, but we still need its
            # end state to initialize the next segment.
            seg_times = np.array([end], dtype=float)
            collect = False
        else:
            collect = True
            if seg_times[-1] < end - tolerance:
                seg_times = np.append(seg_times, end)
                if seg_index > 0 and seg_times[0] <= start + tolerance:
                    seg_times = seg_times[1:]

        solution = solve_ivp(
            rhs,
            t_span=(start, end),
            y0=state,
            method=method,
            t_eval=seg_times,
            rtol=rtol,
            atol=atol,
            max_step=max_step_s,
        )
        if not solution.success:
            raise RuntimeError(
                f"solve_ivp failed on stage {seg_index + 1}: {solution.message}"
            )
        if solution.y.shape[1] != seg_times.size:
            raise RuntimeError("solve_ivp returned an unexpected number of samples")

        if collect:
            states[collected_count : collected_count + seg_times.size, :] = solution.y.T
            collected_count += seg_times.size

        # The final endpoint of this segment is the initial state of the next.
        # Evaluate at the exact segment end if it was not already included.
        if abs(seg_times[-1] - end) <= tolerance:
            state = solution.y[:, -1].copy()
        else:
            end_solution = solve_ivp(
                rhs,
                t_span=(start, end),
                y0=state,
                method=method,
                t_eval=np.array([end]),
                rtol=rtol,
                atol=atol,
                max_step=max_step_s,
            )
            if not end_solution.success:
                raise RuntimeError(
                    f"solve_ivp failed at the end of stage {seg_index + 1}: "
                    f"{end_solution.message}"
                )
            state = end_solution.y[:, -1].copy()

    if collected_count != internal_times.size:
        raise RuntimeError(
            "Internal consistency error while collecting thermal samples "
            f"({collected_count} collected, {internal_times.size} expected)"
        )

    stage_temps = program.temperature_at(internal_times)
    rates = thermal_state_rates(stage_temps, states, config)

    result = ThermalResult(
        time_s=internal_times,
        stage_temperature_C=stage_temps,
        temperatures_C=states,
        rates_C_per_s=rates,
        phase=program.phase_at(internal_times),
        config=config,
        program=program,
        method=method,
        rtol=float(rtol),
        atol=float(atol),
        max_step_s=float(max_step_s),
    )
    return result.subset(requested)


def time_to_fractional_response(
    times_s: np.ndarray,
    values_C: np.ndarray,
    initial_C: float,
    final_C: float,
    fraction: float,
) -> float | None:
    """First time at which a rising trajectory reaches a fractional excursion."""
    if final_C <= initial_C:
        return None
    threshold = initial_C + fraction * (final_C - initial_C)
    hits = np.flatnonzero(values_C >= threshold)
    if hits.size == 0:
        return None
    return float(times_s[hits[0]])


def compute_thermal_diagnostics(result: ThermalResult) -> dict[str, Any]:
    """Quantify thermal lag, plateau relaxation, and directional differences.

    The diagnostics intentionally refer to the *true* six-state model.  They do
    not use sensor noise.  The isothermal-hold diagnostics are the key
    demonstration that a constant stage temperature need not imply thermal
    equilibrium.
    """
    program = result.program
    config = result.config
    hold_start = program.phase_start_time("holding")
    hold_end = program.phase_end_time("holding")
    heating_end = program.phase_end_time("heating")
    times = result.time_s
    temps = result.temperatures_C
    mean = result.holder_mean_C
    delta = program.target_temperature_C - program.initial_temperature_C

    def state_at(time_s: float) -> np.ndarray:
        return np.array([np.interp(time_s, times, temps[:, i]) for i in range(6)])

    def mean_at(time_s: float) -> float:
        return float(np.interp(time_s, times, mean))

    hold_start_state = state_at(hold_start)
    hold_end_state = state_at(hold_end)
    heating_end_state = state_at(heating_end)
    hold_mask = (times >= hold_start) & (times <= hold_end)
    hidden_max_during_hold = float(np.max(temps[hold_mask, 4:]))
    holder_mean_rate = result.holder_mean_rate_C_per_s
    mean_rate_hold = holder_mean_rate[hold_mask]
    max_abs_ew = float(np.max(np.abs(result.temperature_difference_EW_K)))
    max_abs_ns = float(np.max(np.abs(result.temperature_difference_NS_K)))
    # Locate the times of maximum directional differences for reporting.
    ew_peak_time = float(times[int(np.argmax(np.abs(result.temperature_difference_EW_K)))])
    ns_peak_time = float(times[int(np.argmax(np.abs(result.temperature_difference_NS_K)))])

    def first_time_reaching(frac: float) -> float | None:
        return time_to_fractional_response(
            times,
            mean,
            program.initial_temperature_C,
            program.target_temperature_C,
            frac,
        )

    hold_end_rates = result.holder_mean_rate_C_per_s[
        int(np.argmin(np.abs(times - hold_end)))
    ]

    diagnostics: dict[str, Any] = {
        "protocol_name": program.name,
        "initial_temperature_C": program.initial_temperature_C,
        "target_temperature_C": program.target_temperature_C,
        "ambient_temperature_C": config.ambient_temperature_C,
        "holding_start_s": hold_start,
        "holding_end_s": hold_end,
        "four_holder_temperature_change_during_hold_K": (
            hold_end_state[:4] - hold_start_state[:4]
        ).tolist(),
        "holder_mean_hold_start_C": float(mean_at(hold_start)),
        "holder_mean_hold_end_C": float(mean_at(hold_end)),
        "holder_mean_relaxation_during_hold_K": float(
            mean_at(hold_end) - mean_at(hold_start)
        ),
        "holder_mean_remaining_to_target_at_hold_start_K": float(
            program.target_temperature_C - mean_at(hold_start)
        ),
        "holder_mean_remaining_to_target_at_hold_end_K": float(
            program.target_temperature_C - mean_at(hold_end)
        ),
        "holder_mean_rate_hold_start_C_per_s": float(
            np.interp(hold_start, times, holder_mean_rate)
        ),
        "holder_mean_rate_hold_end_C_per_s": float(hold_end_rates),
        "max_holder_mean_rate_during_hold_C_per_s": float(np.max(mean_rate_hold)),
        "min_holder_mean_rate_during_hold_C_per_s": float(np.min(mean_rate_hold)),
        "holder_lags_at_heating_end_K": (
            program.target_temperature_C - heating_end_state[:4]
        ).tolist(),
        "holder_mean_lag_at_heating_end_K": float(
            program.target_temperature_C - heating_end_state[:4].mean()
        ),
        "frame_hold_start_C": float(hold_start_state[4]),
        "frame_hold_end_C": float(hold_end_state[4]),
        "scanner_hold_start_C": float(hold_start_state[5]),
        "scanner_hold_end_C": float(hold_end_state[5]),
        "frame_hold_excursion_start_K": float(
            hold_start_state[4] - config.ambient_temperature_C
        ),
        "frame_hold_excursion_end_K": float(
            hold_end_state[4] - config.ambient_temperature_C
        ),
        "scanner_hold_excursion_start_K": float(
            hold_start_state[5] - config.ambient_temperature_C
        ),
        "scanner_hold_excursion_end_K": float(
            hold_end_state[5] - config.ambient_temperature_C
        ),
        "frame_lag_behind_holder_mean_at_hold_start_K": float(
            hold_start_state[:4].mean() - hold_start_state[4]
        ),
        "scanner_lag_behind_holder_mean_at_hold_start_K": float(
            hold_start_state[:4].mean() - hold_start_state[5]
        ),
        "frame_lag_behind_holder_mean_at_hold_end_K": float(
            hold_end_state[:4].mean() - hold_end_state[4]
        ),
        "scanner_lag_behind_holder_mean_at_hold_end_K": float(
            hold_end_state[:4].mean() - hold_end_state[5]
        ),
        "max_hidden_temperature_during_hold_C": hidden_max_during_hold,
        "max_abs_directional_difference_EW_K": max_abs_ew,
        "max_abs_directional_difference_NS_K": max_abs_ns,
        "time_of_max_abs_directional_difference_EW_s": ew_peak_time,
        "time_of_max_abs_directional_difference_NS_s": ns_peak_time,
        "time_to_63pct_holder_mean_response_s": first_time_reaching(0.632),
        "time_to_90pct_holder_mean_response_s": first_time_reaching(0.90),
        "time_to_95pct_holder_mean_response_s": first_time_reaching(0.95),
        "final_holder_mean_C": float(mean_at(times[-1])),
        "final_frame_C": float(state_at(times[-1])[4]),
        "final_scanner_C": float(state_at(times[-1])[5]),
        "final_holder_mean_excursion_K": float(mean_at(times[-1]) - config.ambient_temperature_C),
        "final_frame_excursion_K": float(
            state_at(times[-1])[4] - config.ambient_temperature_C
        ),
        "final_scanner_excursion_K": float(
            state_at(times[-1])[5] - config.ambient_temperature_C
        ),
        "holding_plateau_relaxes": bool(mean_at(hold_end) - mean_at(hold_start) > 1.0e-6),
        "isothermal_hold_max_abs_holder_mean_rate_C_per_s": float(
            np.max(np.abs(mean_rate_hold))
        ),
    }
    diagnostics["delta_holder_mean_during_hold_over_initial_target_span"] = (
        diagnostics["holder_mean_relaxation_during_hold_K"] / delta if delta != 0.0 else 0.0
    )
    return diagnostics
