"""Typed configuration for the Phase 3A.1 causal strength-identification study."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class A1Mode:
    n_groups: int

    def __post_init__(self) -> None:
        if self.n_groups < 1:
            raise ValueError("n_groups must be >= 1")


@dataclass(frozen=True)
class Phase3A1Config:
    random_seed: int = 202811
    exploratory_seed: int = 202703
    t0_s: float = 960.0
    frame_time_s: float = 240.0
    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 240.0)
    development_protocol_cycle: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P6")
    strength_groups_1_per_K: tuple[tuple[str, float], ...] = (
        ("zero", 0.0),
        ("low", 0.0025),
        ("nominal", 0.005),
        ("high", 0.01),
    )
    combined_strength_group: str = "high"
    paired_L_s: float = 120.0
    paired_a_K: float = 0.1
    temperature_noise_std_C: float = 0.035
    xy_noise_std_nm: tuple[float, float] = (0.75, 0.75)
    dense_xy_latency_s: float = 0.5
    sparse_frame_time_s: float = 240.0
    sparse_xy_latency_s: float = 5.0
    temperature_latency_s: float = 0.0
    original_sparse_window_s: float = 120.0
    dense_reference_noise_std_nm: float = 0.0
    original_sparse_reference_noise_std_nm: float = 0.0
    released_sparse_reference_noise_std_nm: float = 0.5
    mode_window_s: float = 120.0
    a_prior_mean: float = 1.0
    a_prior_std: float = 0.5
    mode_prior_std_K: float = 0.1
    min_abs_a_update: float = 0.4
    min_independent_contrasts: int = 1
    max_conditional_se_a: float = 0.5
    max_abs_a_deviation: float = 3.0
    max_abs_mode_K: float = 1.5
    max_mode_condition_number: float = 100.0
    hard_rejection_sd_a: float = 3.0
    hard_rejection_sd_mode: float = 6.0
    primary_decomposition: str = "nominal_base"
    deployable_mode_policy: str = "scalar_only"
    primary_cadence: str = "sparse_released"
    primary_budget: str = "nominal"
    primary_track: str = "T+XY_sparse_released"
    provisional_matched_degradation_nm: float = 0.05
    provisional_min_useful_improvement_nm: float = 0.1
    primary_metric: str = "pixel_rmse_xy_nm"
    prior_calibration_replicates: int = 2
    calibration_protocols: tuple[str, ...] = ("P1", "P2", "P3", "P6")
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = 202812
    bootstrap_confidence: float = 0.95
    modes: Mapping[str, A1Mode] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.t0_s < 0.0 or self.frame_time_s <= 0.0:
            raise ValueError("t0_s must be non-negative and frame_time_s positive")
        if any(h < 0.0 or h > self.frame_time_s for h in self.horizons_s):
            raise ValueError("horizons_s must lie inside the frame")
        if self.paired_L_s < 0.0 or self.paired_a_K < 0.0:
            raise ValueError("paired_L_s and paired_a_K must be non-negative")
        if self.mode_window_s <= 0.0:
            raise ValueError("mode_window_s must be positive")
        if self.a_prior_std <= 0.0 or self.mode_prior_std_K <= 0.0:
            raise ValueError("prior standard deviations must be positive")
        if self.min_abs_a_update < 0.0:
            raise ValueError("min_abs_a_update must be non-negative")
        if self.min_independent_contrasts < 1:
            raise ValueError("min_independent_contrasts must be >= 1")
        if self.max_conditional_se_a <= 0.0:
            raise ValueError("max_conditional_se_a must be positive")
        if self.primary_decomposition not in {"nominal_base", "matched_baseline"}:
            raise ValueError("Unsupported primary_decomposition")
        if self.deployable_mode_policy not in {"scalar_only", "combined"}:
            raise ValueError("Unsupported deployable_mode_policy")
        if self.max_abs_a_deviation <= 0.0 or self.max_abs_mode_K <= 0.0:
            raise ValueError("amplitude bounds must be positive")
        if self.max_mode_condition_number <= 1.0:
            raise ValueError("max_mode_condition_number must exceed 1")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be >= 1")
        if not (0.0 < self.bootstrap_confidence < 1.0):
            raise ValueError("bootstrap_confidence must lie in (0, 1)")
        if self.prior_calibration_replicates < 1:
            raise ValueError("prior_calibration_replicates must be >= 1")
        if self.primary_cadence not in {"dense", "sparse_window", "sparse_released"}:
            raise ValueError("Unsupported primary_cadence")
        if self.primary_budget not in {"zero", "nominal", "prior"}:
            raise ValueError("Unsupported primary_budget")
        if self.combined_strength_group not in dict(self.strength_groups_1_per_K):
            raise ValueError("combined_strength_group is not a strength group")

    @property
    def strength_labels(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.strength_groups_1_per_K)

    @property
    def strength_values(self) -> tuple[float, ...]:
        return tuple(float(v) for _, v in self.strength_groups_1_per_K)

    def strength_value(self, label: str) -> float:
        values = dict(self.strength_groups_1_per_K)
        if label not in values:
            raise ValueError(f"Unknown strength group {label!r}")
        return float(values[label])

    def mode(self, name: str) -> A1Mode:
        if name not in self.modes:
            raise ValueError(f"Unknown Phase 3A.1 mode {name!r}; known: {sorted(self.modes)}")
        return self.modes[name]


def _tuple_float(values: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def load_phase3a1_config(path: str | Path) -> Phase3A1Config:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if "phase3a1" not in payload or not isinstance(payload["phase3a1"], Mapping):
        raise ValueError("phase3a1.yaml must contain a 'phase3a1' mapping")
    raw = dict(payload["phase3a1"])
    allowed = {f.name for f in Phase3A1Config.__dataclass_fields__.values()}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown phase3a1 keys: {sorted(unknown)}")
    for key in ("horizons_s", "xy_noise_std_nm"):
        raw[key] = _tuple_float(raw.get(key, getattr(Phase3A1Config, key)))
    for key in ("development_protocol_cycle", "calibration_protocols"):
        raw[key] = tuple(str(v) for v in raw.get(key, getattr(Phase3A1Config, key)))
    strengths = raw.get(
        "strength_groups_1_per_K",
        dict(Phase3A1Config.strength_groups_1_per_K),
    )
    raw["strength_groups_1_per_K"] = tuple(
        (str(name), float(value)) for name, value in strengths.items()
    )
    modes_raw = raw.get("modes", {})
    raw["modes"] = {
        str(name): A1Mode(n_groups=int(values["n_groups"]))
        for name, values in modes_raw.items()
    }
    return Phase3A1Config(**raw)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_as_dict(config: Phase3A1Config) -> dict[str, Any]:
    data = asdict(config)
    data["modes"] = {
        name: {"n_groups": mode.n_groups} for name, mode in config.modes.items()
    }
    return data


def canonical_json_hash(payload: Mapping[str, Any] | Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")
