"""Temperature-protocol definitions for the Phase 2 calibration benchmark.

Protocols P1--P5 use the existing four-stage Phase 1 program.  P6 is a
piecewise-linear multi-step protocol and therefore needs a small generalization
that preserves the same temperature-at-time semantics.  The Phase 1 model and
configuration files are not modified by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

import numpy as np

from .temperature_program import TemperatureProgramConfig


@dataclass(frozen=True)
class PiecewiseLinearProgram:
    """A general sequence of linear ramps and holds.

    Each segment is ``(phase_label, duration_s, target_temperature_C)`` and
    starts from the target temperature of the preceding segment (or from the
    initial temperature for the first segment).  Only linear transitions are
    supported; abrupt steps would require a discontinuous target and are
    intentionally not represented here.
    """

    name: str
    initial_temperature_C: float
    segments: tuple[tuple[str, float, float], ...]
    output_interval_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if len(self.segments) == 0:
            raise ValueError("segments must be non-empty")
        normalized: list[tuple[str, float, float]] = []
        for phase, duration, target in self.segments:
            duration = float(duration)
            target = float(target)
            if not isinstance(phase, str) or not phase.strip():
                raise ValueError("segment phase labels must be non-empty strings")
            if not np.isfinite(duration) or duration <= 0.0:
                raise ValueError("segment durations must be finite and positive")
            if not np.isfinite(target) or target < -273.15:
                raise ValueError("segment targets must be finite and above absolute zero")
            normalized.append((phase, duration, target))
        if not np.isfinite(self.initial_temperature_C) or self.initial_temperature_C < -273.15:
            raise ValueError("initial_temperature_C must be finite and above absolute zero")
        if not np.isfinite(self.output_interval_s) or self.output_interval_s <= 0.0:
            raise ValueError("output_interval_s must be finite and positive")
        object.__setattr__(self, "segments", tuple(normalized))

    @property
    def segment_boundaries_s(self) -> np.ndarray:
        durations = np.array([segment[1] for segment in self.segments], dtype=float)
        return np.concatenate([[0.0], np.cumsum(durations)])

    @property
    def total_duration_s(self) -> float:
        return float(self.segment_boundaries_s[-1])

    @property
    def target_temperature_C(self) -> float:
        return float(max(self.initial_temperature_C, *[seg[2] for seg in self.segments]))

    @property
    def final_temperature_C(self) -> float:
        return float(self.segments[-1][2])

    @property
    def heating_duration_s(self) -> float:
        return float(sum(seg[1] for seg in self.segments if seg[0] == "heating"))

    @property
    def holding_duration_s(self) -> float:
        return float(sum(seg[1] for seg in self.segments if seg[0] == "holding"))

    @property
    def cooling_duration_s(self) -> float:
        return float(sum(seg[1] for seg in self.segments if seg[0] == "cooling"))

    @property
    def recovery_duration_s(self) -> float:
        return float(sum(seg[1] for seg in self.segments if seg[0] == "recovery"))

    @property
    def stage_boundaries_s(self) -> np.ndarray:
        return self.segment_boundaries_s

    def _targets(self) -> np.ndarray:
        starts = np.concatenate([[self.initial_temperature_C], [seg[2] for seg in self.segments[:-1]]])
        ends = np.array([seg[2] for seg in self.segments], dtype=float)
        return np.column_stack([starts, ends])

    def phase_start_time(self, phase: str) -> float:
        boundaries = self.segment_boundaries_s
        for idx, segment in enumerate(self.segments):
            if segment[0] == phase:
                return float(boundaries[idx])
        raise ValueError(f"Phase {phase!r} does not occur in this program")

    def phase_end_time(self, phase: str) -> float:
        boundaries = self.segment_boundaries_s
        for idx in reversed(range(len(self.segments))):
            if self.segments[idx][0] == phase:
                return float(boundaries[idx + 1])
        raise ValueError(f"Phase {phase!r} does not occur in this program")

    def phase_at(self, times: float | Sequence[float] | np.ndarray) -> str | np.ndarray:
        t, scalar = self._as_times(times)
        boundaries = self.segment_boundaries_s
        labels = np.empty(t.shape, dtype=object)
        # Convention matching the Phase 1 program: a boundary belongs to the
        # segment that starts at that boundary.
        for idx in range(len(self.segments)):
            start = boundaries[idx]
            end = boundaries[idx + 1]
            mask = (t >= start) & (t < end)
            labels[mask] = self.segments[idx][0]
        labels[t >= boundaries[-1]] = self.segments[-1][0]
        if scalar:
            return str(labels[0])
        return labels

    def temperature_at(self, times: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
        t, scalar = self._as_times(times)
        boundaries = self.segment_boundaries_s
        targets = self._targets()
        values = np.empty(t.shape, dtype=float)
        for idx in range(len(self.segments)):
            start = boundaries[idx]
            end = boundaries[idx + 1]
            mask = (t >= start) & (t < end)
            target = targets[idx, 1]
            start_target = targets[idx, 0]
            values[mask] = start_target + (target - start_target) * (
                (t[mask] - start) / (end - start)
            )
        values[t >= boundaries[-1]] = targets[-1, 1]
        if scalar:
            return float(values[0])
        return values

    def _as_times(self, times: float | Sequence[float] | np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(times, dtype=float)
        scalar = arr.ndim == 0
        arr = np.atleast_1d(arr)
        if np.any(~np.isfinite(arr)):
            raise ValueError("times must contain only finite values")
        tol = 1.0e-9 * max(1.0, self.total_duration_s)
        if np.any(arr < -tol) or np.any(arr > self.total_duration_s + tol):
            raise ValueError(
                f"times must lie within [0, {self.total_duration_s:.12g}] s"
            )
        return np.clip(arr, 0.0, self.total_duration_s), scalar

    def time_grid(self) -> np.ndarray:
        n = int(np.floor(self.total_duration_s / self.output_interval_s + 1.0e-12))
        times = np.arange(n + 1, dtype=float) * self.output_interval_s
        times = times[times <= self.total_duration_s + 1.0e-9]
        if times.size == 0 or times[-1] < self.total_duration_s - 1.0e-9:
            times = np.append(times, self.total_duration_s)
        else:
            times[-1] = self.total_duration_s
        return times

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["segments"] = [list(segment) for segment in self.segments]
        return data

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "PiecewiseLinearProgram":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown program keys: {sorted(unknown)}")
        data = dict(values)
        if "segments" in data:
            data["segments"] = tuple(
                (str(seg[0]), float(seg[1]), float(seg[2])) for seg in data["segments"]
            )
        return cls(**data)


def build_benchmark_protocols(
    *,
    initial_temperature_C: float = 25.0,
    output_interval_s: float = 1.0,
) -> dict[str, Any]:
    """Construct P1--P6 exactly as documented in the Phase 2 plan.

    The cooling duration for P1--P5 is 300 s and the recovery duration is 900 s
    unless stated otherwise.  P6 is a multi-step protocol with peak 48 C.
    """
    common = dict(
        initial_temperature_C=initial_temperature_C,
        cooling_duration_s=300.0,
        recovery_duration_s=900.0,
        output_interval_s=output_interval_s,
    )
    programs: dict[str, Any] = {
        "P1": TemperatureProgramConfig(
            name="P1",
            target_temperature_C=45.0,
            heating_duration_s=180.0,
            holding_duration_s=480.0,
            **common,
        ),
        "P2": TemperatureProgramConfig(
            name="P2",
            target_temperature_C=45.0,
            heating_duration_s=600.0,
            holding_duration_s=480.0,
            **common,
        ),
        "P3": TemperatureProgramConfig(
            name="P3",
            target_temperature_C=40.0,
            heating_duration_s=90.0,
            holding_duration_s=600.0,
            **common,
        ),
        "P4": TemperatureProgramConfig(
            name="P4",
            target_temperature_C=50.0,
            heating_duration_s=300.0,
            holding_duration_s=900.0,
            **common,
        ),
        "P5": TemperatureProgramConfig(
            name="P5",
            target_temperature_C=45.0,
            heating_duration_s=900.0,
            holding_duration_s=300.0,
            **common,
        ),
        "P6": PiecewiseLinearProgram(
            name="P6",
            initial_temperature_C=initial_temperature_C,
            segments=(
                ("heating", 120.0, 35.0),
                ("holding", 180.0, 35.0),
                ("heating", 180.0, 48.0),
                ("holding", 240.0, 48.0),
                ("cooling", 120.0, 40.0),
                ("holding", 60.0, 40.0),
                ("cooling", 300.0, initial_temperature_C),
                ("recovery", 600.0, initial_temperature_C),
            ),
            output_interval_s=output_interval_s,
        ),
    }
    return programs


def load_phase2_protocols_yaml(path: str | Path) -> tuple[dict[str, Any], dict[str, tuple[str, ...]]]:
    """Load protocol definitions and split assignments from the Phase 2 YAML."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping) or "protocols" not in payload:
        raise ValueError("phase2_protocols.yaml must contain a 'protocols' mapping")
    programs: dict[str, Any] = {}
    for name, definition in payload["protocols"].items():
        if not isinstance(definition, Mapping):
            raise ValueError(f"Protocol {name!r} definition must be a mapping")
        kind = definition.get("kind")
        if kind == "four_stage":
            data = {k: v for k, v in definition.items() if k != "kind"}
            data["name"] = name
            programs[name] = TemperatureProgramConfig.from_dict(data)
        elif kind == "multi_step":
            data = {k: v for k, v in definition.items() if k != "kind"}
            data["name"] = name
            data["segments"] = tuple(
                (str(seg[0]), float(seg[1]), float(seg[2])) for seg in data["segments"]
            )
            programs[name] = PiecewiseLinearProgram.from_dict(data)
        else:
            raise ValueError(f"Unknown protocol kind for {name!r}: {kind!r}")
    split_payload = payload.get("splits", {})
    splits = {
        key: tuple(str(name) for name in split_payload.get(key, []))
        for key in ("calibration", "validation", "test")
    }
    unknown = (set(splits["calibration"]) | set(splits["validation"]) | set(splits["test"])) - set(programs)
    if unknown:
        raise ValueError(f"Split references unknown protocols: {sorted(unknown)}")
    return programs, splits
