"""Typed configuration for the prior-aware Phase 3A.3 gating study."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .phase2_protocols import load_phase2_protocols_yaml
from .phase3a2_config import Phase3A2Config, load_phase3a2_config


@dataclass(frozen=True)
class Phase3A3Mode:
    name: str
    n_groups: int
    n_instruments: int
    protocol_set: str
    include_timing: bool
    include_stability: bool
    include_application: bool
    include_prior: bool


@dataclass(frozen=True)
class Phase3A3Config:
    raw: dict[str, Any]
    base: Phase3A2Config
    random_seed: int
    development_seed: int
    evaluation_seed: int
    protocols: dict[str, tuple[str, ...]]
    modes: dict[str, Phase3A3Mode]
    precision: dict[str, Any]
    gate: dict[str, Any]
    selection: dict[str, Any]
    primary: dict[str, Any]
    primary_anchor: dict[str, Any]
    secondary: list[dict[str, Any]]
    safety: dict[str, Any]
    tail: dict[str, Any]
    thresholds: dict[str, Any]
    bootstrap: dict[str, Any]
    evaluation: dict[str, Any]

    def mode(self, name: str) -> Phase3A3Mode:
        if name not in self.modes:
            raise KeyError(f"Unknown Phase 3A.3 mode {name!r}")
        return self.modes[name]

    def protocols_for(self, protocol_set: str) -> tuple[str, ...]:
        if protocol_set not in self.protocols:
            raise KeyError(f"Unknown protocol set {protocol_set!r}")
        return self.protocols[protocol_set]

    def base_for(self, split: str, *, augmented: bool = False) -> Phase3A2Config:
        if split == "development":
            protocol_names = self.protocols["development"]
        elif split == "evaluation":
            protocol_names = self.protocols[
                "evaluation_augmented" if augmented else "evaluation"
            ]
        else:
            raise ValueError("split must be 'development' or 'evaluation'")
        prior = dict(self.base.prior_calibration)
        prior["protocols"] = list(self.protocols["prior"])
        return replace(
            self.base,
            random_seed=int(self.random_seed),
            development_seed=int(self.development_seed),
            evaluation_seed=int(self.evaluation_seed),
            protocols=tuple(str(v) for v in protocol_names),
            prior_calibration=prior,
        )


def load_phase3a3_protocols(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    programs, _ = load_phase2_protocols_yaml(root / "configs" / "phase3a3_protocols.yaml")
    return programs


def load_phase3a3_config(project_root: str | Path) -> Phase3A3Config:
    root = Path(project_root).resolve()
    payload = yaml.safe_load((root / "configs" / "phase3a3.yaml").read_text(encoding="utf-8"))
    raw = payload["phase3a3"]
    base = load_phase3a2_config(root / str(raw["base_config"]))
    protocols = {
        str(name): tuple(str(v) for v in values)
        for name, values in raw["protocols"].items()
    }
    modes = {
        str(name): Phase3A3Mode(
            name=str(name),
            n_groups=int(spec["n_groups"]),
            n_instruments=int(spec["n_instruments"]),
            protocol_set=str(spec.get("protocol_set", "evaluation")),
            include_timing=bool(spec.get("include_timing", False)),
            include_stability=bool(spec.get("include_stability", True)),
            include_application=bool(spec.get("include_application", False)),
            include_prior=bool(spec.get("include_prior", True)),
        )
        for name, spec in raw["modes"].items()
    }
    return Phase3A3Config(
        raw=raw,
        base=base,
        random_seed=int(raw["random_seed"]),
        development_seed=int(raw["development_seed"]),
        evaluation_seed=int(raw["evaluation_seed"]),
        protocols=protocols,
        modes=modes,
        precision=dict(raw["precision"]),
        gate=dict(raw["gate"]),
        selection=dict(raw["selection"]),
        primary=dict(raw["primary"]),
        primary_anchor=dict(raw["primary_anchor"]),
        secondary=list(raw["secondary"]),
        safety=dict(raw["safety"]),
        tail=dict(raw["tail"]),
        thresholds=dict(raw["thresholds"]),
        bootstrap=dict(raw["bootstrap"]),
        evaluation=dict(raw["evaluation"]),
    )


def config_snapshot(config: Phase3A3Config) -> dict[str, Any]:
    return {
        "phase": "3A.3",
        "base_config": {
            "path": "configs/phase3a2.yaml",
            "random_seed": config.base.random_seed,
            "development_seed": config.base.development_seed,
            "evaluation_seed": config.base.evaluation_seed,
            "protocols": list(config.base.protocols),
            "measurement_primary": asdict(config.base.measurement_primary),
            "measurement_auxiliary": asdict(config.base.measurement_auxiliary),
            "prior_calibration": dict(config.base.prior_calibration),
            "prior_measurement": asdict(config.base.prior_measurement),
            "stability": dict(config.base.stability),
            "mismatch_levels": dict(config.base.mismatch_levels),
        },
        "phase3a3": {
            "random_seed": config.random_seed,
            "development_seed": config.development_seed,
            "evaluation_seed": config.evaluation_seed,
            "protocols": {name: list(values) for name, values in config.protocols.items()},
            "modes": {name: asdict(mode) for name, mode in config.modes.items()},
            "precision": dict(config.precision),
            "gate": dict(config.gate),
            "selection": dict(config.selection),
            "primary": dict(config.primary),
            "primary_anchor": dict(config.primary_anchor),
            "secondary": list(config.secondary),
            "safety": dict(config.safety),
            "tail": dict(config.tail),
            "thresholds": dict(config.thresholds),
            "bootstrap": dict(config.bootstrap),
            "evaluation": dict(config.evaluation),
        },
    }
