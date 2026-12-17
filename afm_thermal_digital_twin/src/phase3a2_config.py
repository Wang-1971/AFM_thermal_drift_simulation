"""Typed configuration for the Phase 3A.2 measurement-aware study."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MeasurementConfig:
    """One causal observation-availability configuration."""

    name: str
    mode: str
    interval_s: float
    window_s: float
    latency_s: float
    sample_noise_std_nm: tuple[float, float]
    reference_noise_std_nm: float
    auxiliary: bool = False
    sweep: str = ""
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"point", "frame"}:
            raise ValueError("mode must be 'point' or 'frame'")
        if self.interval_s <= 0.0:
            raise ValueError("interval_s must be positive")
        if self.window_s <= 0.0:
            raise ValueError("window_s must be positive")
        if self.latency_s < 0.0:
            raise ValueError("latency_s must be non-negative")
        sample = tuple(float(v) for v in self.sample_noise_std_nm)
        if len(sample) != 2 or any(v < 0.0 for v in sample):
            raise ValueError("sample_noise_std_nm must be two non-negative values")
        if self.reference_noise_std_nm < 0.0:
            raise ValueError("reference_noise_std_nm must be non-negative")
        object.__setattr__(self, "sample_noise_std_nm", sample)
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})


@dataclass(frozen=True)
class Phase3A2Mode:
    name: str
    n_groups: int
    n_instruments: int
    include_timing: bool
    include_stability: bool
    include_application: bool
    include_prior: bool


@dataclass(frozen=True)
class Phase3A2Config:
    raw: dict[str, Any]
    random_seed: int
    development_seed: int
    evaluation_seed: int
    t0_s: float
    frame_time_s: float
    horizons_s: tuple[float, ...]
    protocols: tuple[str, ...]
    primary_decomposition: str
    nominal_strength_1_per_K: float
    mismatch_levels: dict[str, float]
    allowed_strength_range_1_per_K: tuple[float, float]
    instrument: dict[str, Any]
    stability: dict[str, Any]
    temperature_noise_std_C: float
    temperature_latency_s: float
    xy_noise_std_nm: tuple[float, float]
    frame_reference_noise_std_nm: float
    measurement_primary: MeasurementConfig
    measurement_auxiliary: MeasurementConfig
    measurement_sweeps: dict[str, list[MeasurementConfig]]
    prior_calibration: dict[str, Any]
    prior_measurement: MeasurementConfig
    adaptation: dict[str, Any]
    candidate_rules: list[dict[str, Any]]
    rule_selection: dict[str, Any]
    strategies: tuple[str, ...]
    comparisons: list[dict[str, Any]]
    primary_metric: str
    bootstrap: dict[str, Any]
    thresholds: dict[str, Any]
    application: dict[str, Any]
    operating_regime: dict[str, Any]
    modes: dict[str, Phase3A2Mode]

    def mode(self, name: str) -> Phase3A2Mode:
        if name not in self.modes:
            raise KeyError(f"Unknown Phase 3A.2 mode {name!r}")
        return self.modes[name]

    def strength_value(self, name: str) -> float:
        return float(self.mismatch_levels[name])


def _measurement(
    name: str,
    *,
    mode: str,
    interval_s: float,
    window_s: float,
    latency_s: float,
    sample_noise_std_nm: tuple[float, float],
    reference_noise_std_nm: float,
    auxiliary: bool,
    sweep: str = "",
) -> MeasurementConfig:
    return MeasurementConfig(
        name=name,
        mode=mode,
        interval_s=float(interval_s),
        window_s=float(window_s),
        latency_s=float(latency_s),
        sample_noise_std_nm=tuple(float(v) for v in sample_noise_std_nm),
        reference_noise_std_nm=float(reference_noise_std_nm),
        auxiliary=bool(auxiliary),
        sweep=sweep,
    )


def _build_sweeps(raw: dict[str, Any], root: dict[str, Any]) -> dict[str, list[MeasurementConfig]]:
    base_noise = tuple(float(v) for v in root.get("xy_noise_std_nm", (0.75, 0.75)))
    frame_ref = float(root.get("frame_reference_noise_std_nm", 0.5))
    sweeps: dict[str, list[MeasurementConfig]] = {}
    for sweep_name, spec in (raw.get("measurement", {}).get("sweeps", {}) or {}).items():
        mode = str(spec["mode"])
        values = [float(v) for v in spec["values_s"]]
        entries: list[MeasurementConfig] = []
        for value in values:
            interval = float(spec.get("interval_s", base_noise[0] if False else 1.0))
            window = float(spec.get("window_s", 960.0))
            latency = float(spec.get("latency_s", 0.0))
            sample_noise = base_noise
            reference_noise = frame_ref if mode == "frame" else 0.0
            label_value = value
            if sweep_name in {"point_interval", "frame_duration"}:
                interval = value
            elif sweep_name == "point_latency":
                latency = value
            elif sweep_name == "point_window":
                window = value
            elif sweep_name == "frame_latency":
                latency = value
            elif sweep_name == "noise":
                sample_noise = (value, value)
            else:
                raise ValueError(f"Unknown measurement sweep {sweep_name!r}")
            entries.append(
                _measurement(
                    name=f"{sweep_name}_{label_value:g}",
                    mode=mode,
                    interval_s=interval,
                    window_s=window,
                    latency_s=latency,
                    sample_noise_std_nm=sample_noise,
                    reference_noise_std_nm=reference_noise,
                    auxiliary=bool(spec.get("auxiliary", mode == "point")),
                    sweep=sweep_name,
                )
            )
        sweeps[sweep_name] = entries
    return sweeps


def load_phase3a2_config(path: str | Path) -> Phase3A2Config:
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = payload["phase3a2"]
    measurement = root["measurement"]
    primary_spec = measurement["primary"]
    auxiliary_spec = measurement["auxiliary"]
    primary = _measurement(
        primary_spec["name"],
        mode=primary_spec["mode"],
        interval_s=primary_spec["interval_s"],
        window_s=primary_spec["window_s"],
        latency_s=primary_spec["latency_s"],
        sample_noise_std_nm=tuple(primary_spec["sample_noise_std_nm"]),
        reference_noise_std_nm=primary_spec["reference_noise_std_nm"],
        auxiliary=primary_spec.get("auxiliary", False),
    )
    auxiliary = _measurement(
        auxiliary_spec["name"],
        mode=auxiliary_spec["mode"],
        interval_s=auxiliary_spec["interval_s"],
        window_s=auxiliary_spec["window_s"],
        latency_s=auxiliary_spec["latency_s"],
        sample_noise_std_nm=tuple(auxiliary_spec["sample_noise_std_nm"]),
        reference_noise_std_nm=auxiliary_spec["reference_noise_std_nm"],
        auxiliary=auxiliary_spec.get("auxiliary", True),
    )
    prior_spec = root["prior_calibration"]
    prior_measurement = _measurement(
        "prior_point_1_w960_d05",
        mode=prior_spec.get("mode", "point"),
        interval_s=prior_spec.get("interval_s", 1.0),
        window_s=prior_spec.get("window_s", 960.0),
        latency_s=prior_spec.get("latency_s", 0.5),
        sample_noise_std_nm=tuple(prior_spec.get("sample_noise_std_nm", root["xy_noise_std_nm"])),
        reference_noise_std_nm=prior_spec.get("reference_noise_std_nm", 0.0),
        auxiliary=False,
    )
    sweeps = _build_sweeps(root, root)
    modes = {
        name: Phase3A2Mode(
            name=name,
            n_groups=int(spec["n_groups"]),
            n_instruments=int(spec["n_instruments"]),
            include_timing=bool(spec.get("include_timing", False)),
            include_stability=bool(spec.get("include_stability", True)),
            include_application=bool(spec.get("include_application", False)),
            include_prior=bool(spec.get("include_prior", True)),
        )
        for name, spec in root["modes"].items()
    }
    adaptation = dict(root["adaptation"])
    return Phase3A2Config(
        raw=root,
        random_seed=int(root["random_seed"]),
        development_seed=int(root["development_seed"]),
        evaluation_seed=int(root["evaluation_seed"]),
        t0_s=float(root["t0_s"]),
        frame_time_s=float(root["frame_time_s"]),
        horizons_s=tuple(float(v) for v in root["horizons_s"]),
        protocols=tuple(str(v) for v in root["protocols"]),
        primary_decomposition=str(root["primary_decomposition"]),
        nominal_strength_1_per_K=float(root["nominal_strength_1_per_K"]),
        mismatch_levels={str(k): float(v) for k, v in root["mismatch_levels"].items()},
        allowed_strength_range_1_per_K=tuple(
            float(v) for v in root["allowed_strength_range_1_per_K"]
        ),
        instrument=dict(root["instrument"]),
        stability=dict(root["stability"]),
        temperature_noise_std_C=float(root["temperature_noise_std_C"]),
        temperature_latency_s=float(root["temperature_latency_s"]),
        xy_noise_std_nm=tuple(float(v) for v in root["xy_noise_std_nm"]),
        frame_reference_noise_std_nm=float(root["frame_reference_noise_std_nm"]),
        measurement_primary=primary,
        measurement_auxiliary=auxiliary,
        measurement_sweeps=sweeps,
        prior_calibration=dict(prior_spec),
        prior_measurement=prior_measurement,
        adaptation=adaptation,
        candidate_rules=list(adaptation.get("candidate_rules", [])),
        rule_selection=dict(root.get("rule_selection", {})),
        strategies=tuple(str(v) for v in root["strategies"]),
        comparisons=list(root["comparisons"]),
        primary_metric=str(root["primary_metric"]),
        bootstrap=dict(root["bootstrap"]),
        thresholds=dict(root["thresholds"]),
        application=dict(root["application"]),
        operating_regime=dict(root["operating_regime"]),
        modes=modes,
    )


def config_as_dict(config: Phase3A2Config) -> dict[str, Any]:
    """Return a JSON-serialisable snapshot with parsed measurement settings."""
    data = {
        "random_seed": config.random_seed,
        "development_seed": config.development_seed,
        "evaluation_seed": config.evaluation_seed,
        "t0_s": config.t0_s,
        "frame_time_s": config.frame_time_s,
        "horizons_s": list(config.horizons_s),
        "protocols": list(config.protocols),
        "primary_decomposition": config.primary_decomposition,
        "nominal_strength_1_per_K": config.nominal_strength_1_per_K,
        "mismatch_levels": dict(config.mismatch_levels),
        "allowed_strength_range_1_per_K": list(config.allowed_strength_range_1_per_K),
        "instrument": dict(config.instrument),
        "stability": dict(config.stability),
        "temperature_noise_std_C": config.temperature_noise_std_C,
        "temperature_latency_s": config.temperature_latency_s,
        "xy_noise_std_nm": list(config.xy_noise_std_nm),
        "frame_reference_noise_std_nm": config.frame_reference_noise_std_nm,
        "measurement_primary": asdict(config.measurement_primary),
        "measurement_auxiliary": asdict(config.measurement_auxiliary),
        "measurement_sweeps": {
            name: [asdict(item) for item in items]
            for name, items in config.measurement_sweeps.items()
        },
        "prior_calibration": dict(config.prior_calibration),
        "prior_measurement": asdict(config.prior_measurement),
        "adaptation": dict(config.adaptation),
        "candidate_rules": list(config.candidate_rules),
        "rule_selection": dict(config.rule_selection),
        "strategies": list(config.strategies),
        "comparisons": list(config.comparisons),
        "primary_metric": config.primary_metric,
        "bootstrap": dict(config.bootstrap),
        "thresholds": dict(config.thresholds),
        "application": dict(config.application),
        "operating_regime": dict(config.operating_regime),
        "modes": {name: asdict(mode) for name, mode in config.modes.items()},
    }
    return data
