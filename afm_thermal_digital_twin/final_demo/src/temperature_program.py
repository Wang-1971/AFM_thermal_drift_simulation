"""Synthetic, instrument-independent temperature programs.

The temperature program is deliberately kept independent of the thermal
instrument model.  A program only prescribes the stage temperature as a
function of time; it contains no time constants, thermal gains, sensor
parameters, or drift coefficients.

Default program (all durations in seconds):

    heating:   T_initial -> T_target
    holding:   T_target
    cooling:   T_target  -> T_initial
    recovery:  T_initial

The stage temperature is continuous and piecewise linear.  Its derivative has
finite jumps at stage boundaries, which is physically allowed for a prescribed
stage set-point and is handled by splitting the ODE integration at those
boundaries in :mod:`thermal_model`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


PHASE_NAMES: tuple[str, ...] = ("heating", "holding", "cooling", "recovery")
ABSOLUTE_ZERO_C = -273.15


@dataclass(frozen=True)
class TemperatureProgramConfig:
    """Configuration of a four-stage, piecewise-linear stage-temperature program.

    Parameters
    ----------
    name:
        Human-readable protocol name used in figures and exports.
    initial_temperature_C, target_temperature_C:
        Stage temperatures at the beginning and end of heating.  The target
        must be greater than or equal to the initial temperature.  Equality
        represents a constant-temperature protocol.
    heating_duration_s, holding_duration_s, cooling_duration_s, recovery_duration_s:
        Durations of the four stages.  All must be strictly positive.
    output_interval_s:
        Requested sampling interval of the exported temperature program.
    """

    name: str = "protocol"
    initial_temperature_C: float = 25.0
    target_temperature_C: float = 45.0
    heating_duration_s: float = 180.0
    holding_duration_s: float = 480.0
    cooling_duration_s: float = 300.0
    recovery_duration_s: float = 900.0
    output_interval_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        values = {
            "initial_temperature_C": self.initial_temperature_C,
            "target_temperature_C": self.target_temperature_C,
            "heating_duration_s": self.heating_duration_s,
            "holding_duration_s": self.holding_duration_s,
            "cooling_duration_s": self.cooling_duration_s,
            "recovery_duration_s": self.recovery_duration_s,
            "output_interval_s": self.output_interval_s,
        }
        for key, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"{key} must be finite, got {value!r}")
        if self.initial_temperature_C < ABSOLUTE_ZERO_C:
            raise ValueError(
                "initial_temperature_C is below absolute zero "
                f"({ABSOLUTE_ZERO_C} C)"
            )
        if self.target_temperature_C < self.initial_temperature_C:
            raise ValueError(
                "This heating-first protocol requires "
                "target_temperature_C >= initial_temperature_C"
            )
        for key in (
            "heating_duration_s",
            "holding_duration_s",
            "cooling_duration_s",
            "recovery_duration_s",
            "output_interval_s",
        ):
            if values[key] <= 0.0:
                raise ValueError(f"{key} must be strictly positive, got {values[key]!r}")
        if self.total_duration_s <= 0.0 or not np.isfinite(self.total_duration_s):
            raise ValueError("The total program duration must be finite and positive")

    # ------------------------------------------------------------------
    # Derived program quantities
    # ------------------------------------------------------------------
    @property
    def heating_rate_C_per_s(self) -> float:
        """Prescribed linear heating rate in degrees Celsius per second."""
        return (self.target_temperature_C - self.initial_temperature_C) / self.heating_duration_s

    @property
    def cooling_rate_C_per_s(self) -> float:
        """Prescribed linear cooling rate in degrees Celsius per second (negative)."""
        return (self.initial_temperature_C - self.target_temperature_C) / self.cooling_duration_s

    @property
    def heating_end_s(self) -> float:
        return self.heating_duration_s

    @property
    def holding_end_s(self) -> float:
        return self.heating_end_s + self.holding_duration_s

    @property
    def cooling_end_s(self) -> float:
        return self.holding_end_s + self.cooling_duration_s

    @property
    def total_duration_s(self) -> float:
        return self.cooling_end_s + self.recovery_duration_s

    @property
    def stage_boundaries_s(self) -> np.ndarray:
        """Stage-boundary times ``[0, end of heating, ..., end of recovery]``."""
        return np.array(
            [0.0, self.heating_end_s, self.holding_end_s, self.cooling_end_s, self.total_duration_s],
            dtype=float,
        )

    @property
    def scan_start_default_s(self) -> float:
        """Default scan start: the beginning of the isothermal holding phase."""
        return self.heating_end_s

    def phase_start_time(self, phase: str) -> float:
        """Start time of a named phase.

        Phase boundaries follow the half-open convention used by
        :meth:`phase_at`: heating starts at t=0, holding at the end of heating,
        cooling at the end of holding, and recovery at the end of cooling.
        """
        starts = {
            "heating": 0.0,
            "holding": self.heating_end_s,
            "cooling": self.holding_end_s,
            "recovery": self.cooling_end_s,
        }
        if phase not in starts:
            raise ValueError(f"Unknown phase {phase!r}; expected one of {PHASE_NAMES}")
        return float(starts[phase])

    def phase_end_time(self, phase: str) -> float:
        if phase not in PHASE_NAMES:
            raise ValueError(f"Unknown phase {phase!r}; expected one of {PHASE_NAMES}")
        return self.phase_start_time(phase) + {
            "heating": self.heating_duration_s,
            "holding": self.holding_duration_s,
            "cooling": self.cooling_duration_s,
            "recovery": self.recovery_duration_s,
        }[phase]

    def phase_interval(self, phase: str) -> tuple[float, float]:
        return self.phase_start_time(phase), self.phase_end_time(phase)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _as_times(self, times: float | Sequence[float] | np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(times, dtype=float)
        scalar = arr.ndim == 0
        arr = np.atleast_1d(arr)
        if np.any(~np.isfinite(arr)):
            raise ValueError("times must contain only finite values")
        tolerance = 1.0e-9 * max(1.0, self.total_duration_s)
        if np.any(arr < -tolerance) or np.any(arr > self.total_duration_s + tolerance):
            raise ValueError(
                f"times must lie within [0, {self.total_duration_s:.12g}] s; "
                f"got [{arr.min():.12g}, {arr.max():.12g}] s"
            )
        return np.clip(arr, 0.0, self.total_duration_s), scalar

    def temperature_at(self, times: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
        """Evaluate the continuous piecewise-linear stage temperature.

        Parameters are in seconds; returned temperatures are in degrees Celsius.
        Scalar input returns a Python float.  Array input returns an ndarray.
        """
        t, scalar = self._as_times(times)
        t0 = self.initial_temperature_C
        t1 = self.target_temperature_C
        dt_rise = t1 - t0
        temp = np.empty_like(t, dtype=float)

        heating = t < self.heating_end_s
        holding = (t >= self.heating_end_s) & (t < self.holding_end_s)
        cooling = (t >= self.holding_end_s) & (t < self.cooling_end_s)
        recovery = t >= self.cooling_end_s

        temp[heating] = t0 + dt_rise * (t[heating] / self.heating_duration_s)
        temp[holding] = t1
        temp[cooling] = t1 - dt_rise * (
            (t[cooling] - self.holding_end_s) / self.cooling_duration_s
        )
        temp[recovery] = t0

        if scalar:
            return float(temp[0])
        return temp

    def phase_at(self, times: float | Sequence[float] | np.ndarray) -> str | np.ndarray:
        """Return the phase active at each time.

        The convention is heating on [0, t_heat), holding on
        [t_heat, t_hold), cooling on [t_hold, t_cool), and recovery on
        [t_cool, t_total].  This makes the holding start exactly the scan
        default.
        """
        t, scalar = self._as_times(times)
        labels = np.empty(t.shape, dtype=object)
        labels[t < self.heating_end_s] = "heating"
        labels[(t >= self.heating_end_s) & (t < self.holding_end_s)] = "holding"
        labels[(t >= self.holding_end_s) & (t < self.cooling_end_s)] = "cooling"
        labels[t >= self.cooling_end_s] = "recovery"
        if scalar:
            return str(labels[0])
        return labels

    # ------------------------------------------------------------------
    # Sampling and construction helpers
    # ------------------------------------------------------------------
    def time_grid(self) -> np.ndarray:
        """Return the requested output grid, always including the final time.

        The final time is appended when it is not an integer multiple of
        ``output_interval_s`` so that a program is never silently truncated.
        """
        n = int(np.floor(self.total_duration_s / self.output_interval_s + 1.0e-12))
        times = np.arange(n + 1, dtype=float) * self.output_interval_s
        times = times[times <= self.total_duration_s + 1.0e-9]
        if times.size == 0 or times[-1] < self.total_duration_s - 1.0e-9:
            times = np.append(times, self.total_duration_s)
        else:
            times[-1] = self.total_duration_s
        return times

    def time_grid_phase(self) -> np.ndarray:
        return self.phase_at(self.time_grid())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "TemperatureProgramConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown temperature-program keys: {sorted(unknown)}")
        return cls(**{key: values[key] for key in values if key in allowed})

    @classmethod
    def from_rates(
        cls,
        *,
        initial_temperature_C: float,
        target_temperature_C: float,
        heating_rate_C_per_s: float,
        holding_duration_s: float,
        cooling_rate_C_per_s: float,
        recovery_duration_s: float,
        output_interval_s: float = 1.0,
        name: str = "protocol",
    ) -> "TemperatureProgramConfig":
        """Build a program from prescribed heating/cooling rates.

        The rate magnitudes must be positive.  This helper exists so that a
        user can specify arbitrary rates without manually converting them to
        durations; internally the same duration-based representation is used.
        """
        if target_temperature_C < initial_temperature_C:
            raise ValueError("A heating-first program requires target >= initial")
        delta = target_temperature_C - initial_temperature_C
        if delta == 0.0:
            raise ValueError(
                "A constant-temperature program has no positive heating/cooling "
                "rate; construct it directly with equal initial and target temperatures"
            )
        heating_rate_C_per_s = float(heating_rate_C_per_s)
        cooling_rate_C_per_s = float(cooling_rate_C_per_s)
        if not np.isfinite(heating_rate_C_per_s) or heating_rate_C_per_s <= 0.0:
            raise ValueError("heating_rate_C_per_s must be finite and positive")
        if not np.isfinite(cooling_rate_C_per_s) or cooling_rate_C_per_s <= 0.0:
            raise ValueError("cooling_rate_C_per_s magnitude must be finite and positive")
        return cls(
            name=name,
            initial_temperature_C=initial_temperature_C,
            target_temperature_C=target_temperature_C,
            heating_duration_s=delta / heating_rate_C_per_s,
            holding_duration_s=holding_duration_s,
            cooling_duration_s=delta / cooling_rate_C_per_s,
            recovery_duration_s=recovery_duration_s,
            output_interval_s=output_interval_s,
        )


def build_temperature_program(
    config: TemperatureProgramConfig,
    *,
    include_boundaries: bool = False,
) -> "object":
    """Return a time-indexed table of the temperature program.

    The returned object is a :class:`pandas.DataFrame` with columns
    ``time_s``, ``phase``, and ``stage_temperature_C``.  It also contains
    ``heating_rate_C_per_s`` and ``cooling_rate_C_per_s`` scalar metadata as
    attributes for convenience.  The function is intentionally a thin wrapper
    around :class:`TemperatureProgramConfig`; all physics lives downstream.
    """
    import pandas as pd

    times = config.time_grid()
    if include_boundaries:
        times = np.unique(np.concatenate([times, config.stage_boundaries_s]))
    frame = pd.DataFrame(
        {
            "time_s": times,
            "phase": config.phase_at(times),
            "stage_temperature_C": config.temperature_at(times),
        }
    )
    frame.attrs["protocol_name"] = config.name
    frame.attrs["heating_rate_C_per_s"] = config.heating_rate_C_per_s
    frame.attrs["cooling_rate_C_per_s"] = config.cooling_rate_C_per_s
    frame.attrs["total_duration_s"] = config.total_duration_s
    frame.attrs["output_interval_s"] = config.output_interval_s
    return frame
