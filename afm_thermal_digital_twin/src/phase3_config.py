"""Typed configuration and design manifest helpers for Phase 3A.

The Phase 3A pilot is a causal, fixed-origin synthetic forecasting benchmark.
These dataclasses are intentionally separate from the Phase 1 and Phase 2
configuration objects so that the preserved phases keep their original
behaviour.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class Phase3AMode:
    """Replication size for a named runtime mode."""

    n_groups: int
    n_transfer_groups: int

    def __post_init__(self) -> None:
        if self.n_groups < 1:
            raise ValueError("n_groups must be >= 1")
        if self.n_transfer_groups < 1:
            raise ValueError("n_transfer_groups must be >= 1")


@dataclass(frozen=True)
class Phase3AConfig:
    """Pre-specified synthetic design for the Phase 3A pilot."""

    random_seed: int = 202703
    t0_s: float = 960.0
    frame_time_s: float = 240.0
    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 240.0)
    calibration_protocols: tuple[str, ...] = ("P1", "P2", "P3", "P6")
    development_protocol_cycle: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P6")
    paired_protocol: str = "P4"
    transfer_protocol: str = "P4"
    transfer_instruments: tuple[str, ...] = ("I1", "I2")
    temperature_coupling_groups_1_per_K: tuple[tuple[str, float], ...] = (
        ("low", 0.0025),
        ("nominal", 0.005),
        ("high", 0.01),
    )
    matched_temperature_coupling_1_per_K: float = 0.0
    temperature_calibration_group: str = "nominal"
    paired_a_K: float = 0.1
    paired_L_s: float = 120.0
    paired_noise_scales: tuple[float, ...] = (0.5, 1.0, 1.5)
    paired_secondary_instrument: str | None = "I0"
    n_calibration_replicates: int = 2
    temperature_noise_std_C: float = 0.035
    xy_noise_std_nm: tuple[float, float] = (0.75, 0.75)
    dense_xy_latency_s: float = 0.5
    sparse_frame_time_s: float = 240.0
    sparse_xy_latency_s: float = 5.0
    temperature_latency_s: float = 0.0
    observer_window_s: float = 120.0
    observer_prior_std_K: float = 0.25
    observer_max_abs_prior_sd: float = 6.0
    observer_prior_sensitivity_K: tuple[float, ...] = (0.1, 0.25, 1.0)
    holder_kf_prior_std_C: float = 0.5
    holder_kf_process_noise_C: float = 0.0
    temperature_ridge_alphas: tuple[float, ...] = (
        1.0e-10,
        1.0e-8,
        1.0e-6,
        1.0e-4,
        1.0e-2,
        0.1,
        1.0,
        10.0,
    )
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = 202704
    bootstrap_confidence: float = 0.95
    practical_improvement_threshold_nm: float = 0.1
    research_precision_half_width_nm: float = 0.05
    modes: Mapping[str, Phase3AMode] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.random_seed < 0 or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be a non-negative integer")
        if self.t0_s < 0.0 or self.frame_time_s <= 0.0:
            raise ValueError("t0_s and frame_time_s must be non-negative/positive")
        if any(h < 0.0 or h > self.frame_time_s for h in self.horizons_s):
            raise ValueError("horizons_s must lie inside the frame duration")
        if self.paired_a_K < 0.0 or self.paired_L_s < 0.0:
            raise ValueError("paired_a_K and paired_L_s must be non-negative")
        if self.n_calibration_replicates < 1:
            raise ValueError("n_calibration_replicates must be >= 1")
        if self.observer_window_s <= 0.0:
            raise ValueError("observer_window_s must be positive")
        if self.observer_prior_std_K <= 0.0:
            raise ValueError("observer_prior_std_K must be positive")
        if self.observer_max_abs_prior_sd <= 0.0:
            raise ValueError("observer_max_abs_prior_sd must be positive")
        if any(v <= 0.0 for v in self.observer_prior_sensitivity_K):
            raise ValueError("observer_prior_sensitivity_K must be positive")
        if self.holder_kf_prior_std_C <= 0.0:
            raise ValueError("holder_kf_prior_std_C must be positive")
        if self.holder_kf_process_noise_C < 0.0:
            raise ValueError("holder_kf_process_noise_C must be non-negative")
        if self.temperature_noise_std_C <= 0.0:
            raise ValueError("temperature_noise_std_C must be positive")
        if any(v <= 0.0 for v in self.xy_noise_std_nm):
            raise ValueError("xy_noise_std_nm must be positive")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be >= 1")
        if not (0.0 < self.bootstrap_confidence < 1.0):
            raise ValueError("bootstrap_confidence must lie in (0, 1)")
        if self.practical_improvement_threshold_nm < 0.0:
            raise ValueError("practical_improvement_threshold_nm must be non-negative")
        if self.research_precision_half_width_nm <= 0.0:
            raise ValueError("research_precision_half_width_nm must be positive")

    @property
    def temperature_coupling_group_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.temperature_coupling_groups_1_per_K)

    @property
    def temperature_coupling_group_strengths(self) -> tuple[float, ...]:
        return tuple(float(value) for _, value in self.temperature_coupling_groups_1_per_K)

    def mode(self, name: str) -> Phase3AMode:
        if name not in self.modes:
            raise ValueError(f"Unknown Phase 3 mode {name!r}; known: {sorted(self.modes)}")
        return self.modes[name]


def _tuple_float(values: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def load_phase3_config(path: str | Path) -> Phase3AConfig:
    """Load the Phase 3 YAML into the typed Phase 3A configuration.

    The file is deliberately small and explicit. Unknown keys are rejected so
    that a typo cannot silently change a design choice.
    """

    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if "phase3a" not in payload or not isinstance(payload["phase3a"], Mapping):
        raise ValueError("phase3.yaml must contain a 'phase3a' mapping")
    raw = dict(payload["phase3a"])
    allowed = {f.name for f in Phase3AConfig.__dataclass_fields__.values()}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown phase3a keys: {sorted(unknown)}")
    raw["horizons_s"] = _tuple_float(raw.get("horizons_s", Phase3AConfig.horizons_s))
    for key in (
        "calibration_protocols",
        "development_protocol_cycle",
        "transfer_instruments",
    ):
        raw[key] = tuple(str(v) for v in raw.get(key, getattr(Phase3AConfig, key)))
    raw["xy_noise_std_nm"] = _tuple_float(
        raw.get("xy_noise_std_nm", Phase3AConfig.xy_noise_std_nm)
    )
    raw["observer_prior_sensitivity_K"] = _tuple_float(
        raw.get(
            "observer_prior_sensitivity_K",
            Phase3AConfig.observer_prior_sensitivity_K,
        )
    )
    raw["paired_noise_scales"] = _tuple_float(
        raw.get("paired_noise_scales", Phase3AConfig.paired_noise_scales)
    )
    raw["temperature_ridge_alphas"] = _tuple_float(
        raw.get(
            "temperature_ridge_alphas",
            Phase3AConfig.temperature_ridge_alphas,
        )
    )
    coupling = raw.get(
        "temperature_coupling_groups_1_per_K",
        dict(Phase3AConfig.temperature_coupling_groups_1_per_K),
    )
    raw["temperature_coupling_groups_1_per_K"] = tuple(
        (str(name), float(value)) for name, value in coupling.items()
    )
    modes_raw = raw.get("modes", {})
    raw["modes"] = {
        str(name): Phase3AMode(
            n_groups=int(values["n_groups"]),
            n_transfer_groups=int(values["n_transfer_groups"]),
        )
        for name, values in modes_raw.items()
    }
    return Phase3AConfig(**raw)


def load_sealed_protocol_payload(path: str | Path) -> dict[str, Any]:
    """Read the sealed design file without executing or generating truth."""

    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if payload.get("sealed_for") != "phase3c_final_confirmation":
        raise ValueError("phase3_sealed_protocols.yaml is not marked sealed for Phase 3C")
    if not payload.get("protocols"):
        raise ValueError("The sealed protocol file must define at least one protocol")
    return payload


def canonical_json_hash(payload: Mapping[str, Any] | Any) -> str:
    """Return a stable SHA-256 hash of a JSON-serializable object."""

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def config_as_dict(config: Phase3AConfig) -> dict[str, Any]:
    data = asdict(config)
    data["modes"] = {
        name: {"n_groups": mode.n_groups, "n_transfer_groups": mode.n_transfer_groups}
        for name, mode in config.modes.items()
    }
    return data
