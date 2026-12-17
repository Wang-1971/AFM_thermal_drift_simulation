"""Typed configuration for the predictive multi-frame drift benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    label: str
    file: str


@dataclass(frozen=True)
class ScanSettings:
    n_x: int = 192
    n_y: int = 192
    trace_fraction: float = 0.8
    retrace_fraction: float = 0.2
    drift_reference: str = "zero"


@dataclass(frozen=True)
class CorrelationSettings:
    sigma_px: float = 1.0
    max_shift_fraction: float = 0.25


@dataclass(frozen=True)
class PredictionSettings:
    windows: tuple[str, ...] = ("growing", "sliding_3")
    degrees: tuple[int, ...] = (1, 2)
    min_target_index: int = 3


@dataclass(frozen=True)
class BenchmarkConfig:
    presentation_root: Path
    protocols: tuple[ProtocolSpec, ...]
    frame_durations_s: tuple[float, ...]
    noise_sigma_nm: tuple[float, ...]
    scan: ScanSettings
    correlation: CorrelationSettings
    prediction: PredictionSettings
    seed: int = 2025
    reference_diagnostic_protocols: tuple[str, ...] = ("fast_heating",)
    reference_diagnostic_frame_times_s: tuple[float, ...] = (30.0, 60.0)
    z_channel_frame_time_s: float = 30.0
    z_channel_noise_sigma_nm: float = 0.5
    figure_dpi: int = 200


def _as_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return result


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value)


def load_config(path: str | Path) -> BenchmarkConfig:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark config not found: {path}")
    project_root = path.parent.parent
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Benchmark config must be a mapping")

    presentation_root = (project_root / raw.get("presentation_root", "../final_release/AFM_Digital_Twin_Demo_Final")).resolve()
    if not presentation_root.is_dir():
        raise FileNotFoundError(f"Presentation package not found: {presentation_root}")
    if not (presentation_root / "src").is_dir():
        raise FileNotFoundError(f"Presentation package has no src/ directory: {presentation_root}")

    protocol_rows = raw.get("protocols") or []
    if not isinstance(protocol_rows, list) or not protocol_rows:
        raise ValueError("protocols must be a non-empty list")
    protocols = []
    for item in protocol_rows:
        if not isinstance(item, dict):
            raise ValueError("Each protocol entry must be a mapping")
        name = str(item["name"])
        label = str(item.get("label", name))
        file = str(item["file"])
        if not (presentation_root / "configs" / file).is_file():
            raise FileNotFoundError(f"Protocol config not found: {file}")
        protocols.append(ProtocolSpec(name=name, label=label, file=file))

    frame_durations = tuple(_as_float(v, "frame_durations_s[]") for v in raw.get("frame_durations_s", [60.0]))
    noise_levels = tuple(_as_float(v, "noise_sigma_nm[]") for v in raw.get("noise_sigma_nm", [0.0, 0.5]))
    if any(value <= 0 for value in frame_durations):
        raise ValueError("frame_durations_s values must be positive")
    if any(value < 0 for value in noise_levels):
        raise ValueError("noise_sigma_nm values must be non-negative")

    scan_raw = raw.get("scan", {})
    scan = ScanSettings(
        n_x=_as_int(scan_raw.get("n_x", 192), "scan.n_x"),
        n_y=_as_int(scan_raw.get("n_y", 192), "scan.n_y"),
        trace_fraction=_as_float(scan_raw.get("trace_fraction", 0.8), "scan.trace_fraction"),
        retrace_fraction=_as_float(scan_raw.get("retrace_fraction", 0.2), "scan.retrace_fraction"),
        drift_reference=str(scan_raw.get("drift_reference", "zero")),
    )
    if scan.n_x < 8 or scan.n_y < 8:
        raise ValueError("scan dimensions must be at least 8")
    if abs(scan.trace_fraction + scan.retrace_fraction - 1.0) > 1.0e-9:
        raise ValueError("scan trace_fraction + retrace_fraction must equal 1")
    if scan.drift_reference not in {"zero", "scan_start"}:
        raise ValueError("scan.drift_reference must be 'zero' or 'scan_start'")

    corr_raw = raw.get("correlation", {})
    correlation = CorrelationSettings(
        sigma_px=_as_float(corr_raw.get("sigma_px", 1.0), "correlation.sigma_px"),
        max_shift_fraction=_as_float(corr_raw.get("max_shift_fraction", 0.25), "correlation.max_shift_fraction"),
    )
    if correlation.sigma_px < 0:
        raise ValueError("correlation.sigma_px must be non-negative")
    if not (0.0 < correlation.max_shift_fraction <= 0.5):
        raise ValueError("correlation.max_shift_fraction must be in (0, 0.5]")

    pred_raw = raw.get("prediction", {})
    windows = tuple(str(v) for v in pred_raw.get("windows", ["growing", "sliding_3"]))
    degrees = tuple(_as_int(v, "prediction.degrees[]") for v in pred_raw.get("degrees", [1, 2]))
    if any(not (w == "growing" or w.startswith("sliding_")) for w in windows):
        raise ValueError("prediction windows must be 'growing' or 'sliding_<n>'")
    for window in windows:
        if window.startswith("sliding_"):
            try:
                width = int(window.split("_", 1)[1])
            except ValueError as exc:
                raise ValueError("sliding windows must end with an integer") from exc
            if width < 2:
                raise ValueError("sliding windows must use at least 2 frames")
    if any(degree not in (1, 2) for degree in degrees):
        raise ValueError("prediction degrees must be 1 or 2")
    min_target = _as_int(pred_raw.get("min_target_index", 3), "prediction.min_target_index")
    if min_target < 2:
        raise ValueError("prediction.min_target_index must be at least 2")
    prediction = PredictionSettings(windows=windows, degrees=degrees, min_target_index=min_target)

    ref_protocols = tuple(str(v) for v in raw.get("reference_diagnostic_protocols", [protocols[0].name]))
    unknown = set(ref_protocols) - {p.name for p in protocols}
    if unknown:
        raise ValueError(f"Unknown reference_diagnostic_protocols: {sorted(unknown)}")
    ref_times = tuple(_as_float(v, "reference_diagnostic_frame_times_s[]") for v in raw.get("reference_diagnostic_frame_times_s", [30.0, 60.0]))

    return BenchmarkConfig(
        presentation_root=presentation_root,
        protocols=tuple(protocols),
        frame_durations_s=frame_durations,
        noise_sigma_nm=noise_levels,
        scan=scan,
        correlation=correlation,
        prediction=prediction,
        seed=_as_int(raw.get("seed", 2025), "seed"),
        reference_diagnostic_protocols=ref_protocols,
        reference_diagnostic_frame_times_s=ref_times,
        z_channel_frame_time_s=_as_float(raw.get("z_channel_frame_time_s", 30.0), "z_channel_frame_time_s"),
        z_channel_noise_sigma_nm=_as_float(raw.get("z_channel_noise_sigma_nm", 0.5), "z_channel_noise_sigma_nm"),
        figure_dpi=_as_int(raw.get("figure_dpi", 200), "figure_dpi"),
    )
