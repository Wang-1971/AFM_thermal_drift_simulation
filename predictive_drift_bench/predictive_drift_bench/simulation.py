"""Forward AFM frame generation for the multi-frame drift benchmark.

The benchmark intentionally uses the already validated, non-sealed forward
model in the final presentation package.  Nothing in that package is modified.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .configuration import ProtocolSpec, ScanSettings


@dataclass
class ProtocolContext:
    presentation_root: Path
    spec: ProtocolSpec
    instrument: Any
    program: Any
    surface: Any
    drift: Any
    x_nominal_nm: np.ndarray
    y_nominal_nm: np.ndarray
    hold_start_s: float
    hold_duration_s: float


@dataclass
class FrameSet:
    mode: str
    protocol_name: str
    label: str
    frame_time_s: float
    reference: str
    channel: str
    noise_sigma_nm: float
    noise_seed: int | None
    frame_starts_s: np.ndarray
    frame_midpoints_s: np.ndarray
    absolute_truth_nm: np.ndarray
    scan_start_truth_nm: np.ndarray
    images_nm: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.images_nm.shape[0])

    @property
    def visible_truth_nm(self) -> np.ndarray:
        if self.reference == "zero":
            return self.absolute_truth_nm
        if self.reference == "scan_start":
            return self.scan_start_truth_nm
        raise ValueError(f"Unknown reference: {self.reference}")


def _twin_modules(presentation_root: Path):
    root = str(Path(presentation_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.configuration import (  # type: ignore
        ScanConfig,
        load_instrument_configs,
        load_temperature_program,
    )
    from src.reference_surface import build_synthetic_reference_surface  # type: ignore
    from src.pipeline import run_protocol  # type: ignore
    from src.raster_scan import simulate_raster_scan  # type: ignore
    from src.drift_model import drift_at_times  # type: ignore

    return (
        ScanConfig,
        load_instrument_configs,
        load_temperature_program,
        build_synthetic_reference_surface,
        run_protocol,
        simulate_raster_scan,
        drift_at_times,
    )


def load_protocol_context(
    *,
    presentation_root: Path,
    spec: ProtocolSpec,
    scan: ScanSettings,
    base_frame_time_s: float = 30.0,
) -> ProtocolContext:
    (
        ScanConfig,
        load_instrument_configs,
        load_temperature_program,
        build_synthetic_reference_surface,
        run_protocol,
        _simulate_raster_scan,
        _drift_at_times,
    ) = _twin_modules(presentation_root)

    root = Path(presentation_root)
    instrument = load_instrument_configs(root / "configs" / "instrument.yaml")
    program = load_temperature_program(root / "configs" / spec.file)
    surface = build_synthetic_reference_surface(instrument.reference_surface)
    base_scan = ScanConfig(
        n_x=scan.n_x,
        n_y=scan.n_y,
        frame_time_s=float(base_frame_time_s),
        trace_fraction=scan.trace_fraction,
        retrace_fraction=scan.retrace_fraction,
        start_at="holding_start",
        start_offset_s=0.0,
        drift_reference=scan.drift_reference,
    )
    run = run_protocol(program, instrument, base_scan, reference_surface=surface)
    return ProtocolContext(
        presentation_root=root,
        spec=spec,
        instrument=instrument,
        program=program,
        surface=surface,
        drift=run.drift,
        x_nominal_nm=np.asarray(run.scan.x_nominal_nm, dtype=float),
        y_nominal_nm=np.asarray(run.scan.y_nominal_nm, dtype=float),
        hold_start_s=float(program.phase_start_time("holding")),
        hold_duration_s=float(program.holding_duration_s),
    )


def frame_count_for(frame_time_s: float, hold_duration_s: float) -> int:
    if frame_time_s <= 0:
        raise ValueError("frame_time_s must be positive")
    count = int(round(hold_duration_s / frame_time_s))
    if count < 2:
        raise ValueError("frame_time_s is too long for the hold interval")
    if abs(count * frame_time_s - hold_duration_s) > 1.0e-6:
        raise ValueError(
            f"frame_time_s={frame_time_s} does not divide hold_duration_s={hold_duration_s}"
        )
    return count


def build_clean_frame_set(
    *,
    context: ProtocolContext,
    mode: str,
    frame_time_s: float,
    reference: str,
    channel: str,
    scan: ScanSettings,
) -> FrameSet:
    if mode not in {"rigid", "raster"}:
        raise ValueError("mode must be 'rigid' or 'raster'")
    if reference not in {"zero", "scan_start"}:
        raise ValueError("reference must be 'zero' or 'scan_start'")
    if mode == "rigid" and reference != "zero":
        raise ValueError("rigid frames only support reference='zero'")
    if channel not in {"xy", "xyz"}:
        raise ValueError("channel must be 'xy' or 'xyz'")

    (
        ScanConfig,
        _load_instrument_configs,
        _load_temperature_program,
        _build_synthetic_reference_surface,
        _run_protocol,
        simulate_raster_scan,
        drift_at_times,
    ) = _twin_modules(context.presentation_root)

    n_frames = frame_count_for(frame_time_s, context.hold_duration_s)
    starts = context.hold_start_s + np.arange(n_frames, dtype=float) * frame_time_s
    midpoints = starts + 0.5 * frame_time_s
    r_mid = np.asarray(drift_at_times(context.drift, midpoints), dtype=float)
    r_start = np.asarray(drift_at_times(context.drift, starts), dtype=float)

    absolute_truth = r_mid[:, :2] - r_mid[0, :2]
    q_scan_start = r_mid[:, :2] - r_start[:, :2]
    scan_start_truth = q_scan_start - q_scan_start[0]

    if mode == "rigid":
        images = []
        for k in range(n_frames):
            image = context.surface.height(
                context.x_nominal_nm + r_mid[k, 0],
                context.y_nominal_nm + r_mid[k, 1],
            )
            images.append(np.asarray(image, dtype=float))
        images_nm = np.stack(images, axis=0)
    else:
        images = []
        for k in range(n_frames):
            scan_config = ScanConfig(
                n_x=scan.n_x,
                n_y=scan.n_y,
                frame_time_s=float(frame_time_s),
                trace_fraction=scan.trace_fraction,
                retrace_fraction=scan.retrace_fraction,
                start_at="holding_start",
                start_offset_s=float(k * frame_time_s),
                drift_reference=reference,
            )
            result = simulate_raster_scan(
                context.drift, context.surface, scan_config, context.program
            )
            image = result.image_xyz_nm if channel == "xyz" else result.image_xy_nm
            images.append(np.asarray(image, dtype=float))
        images_nm = np.stack(images, axis=0)

    return FrameSet(
        mode=mode,
        protocol_name=context.spec.name,
        label=context.spec.label,
        frame_time_s=float(frame_time_s),
        reference=reference,
        channel=channel,
        noise_sigma_nm=0.0,
        noise_seed=None,
        frame_starts_s=starts,
        frame_midpoints_s=midpoints,
        absolute_truth_nm=absolute_truth,
        scan_start_truth_nm=scan_start_truth,
        images_nm=images_nm,
    )


def with_noise(frame_set: FrameSet, *, sigma_nm: float, seed: int) -> FrameSet:
    if sigma_nm < 0:
        raise ValueError("sigma_nm must be non-negative")
    if sigma_nm == 0.0:
        return FrameSet(
            mode=frame_set.mode,
            protocol_name=frame_set.protocol_name,
            label=frame_set.label,
            frame_time_s=frame_set.frame_time_s,
            reference=frame_set.reference,
            channel=frame_set.channel,
            noise_sigma_nm=0.0,
            noise_seed=None,
            frame_starts_s=frame_set.frame_starts_s,
            frame_midpoints_s=frame_set.frame_midpoints_s,
            absolute_truth_nm=frame_set.absolute_truth_nm,
            scan_start_truth_nm=frame_set.scan_start_truth_nm,
            images_nm=frame_set.images_nm.copy(),
        )
    rng = np.random.default_rng(int(seed))
    images = frame_set.images_nm.copy()
    for k in range(images.shape[0]):
        images[k] = images[k] + rng.normal(0.0, sigma_nm, size=images[k].shape)
    return FrameSet(
        mode=frame_set.mode,
        protocol_name=frame_set.protocol_name,
        label=frame_set.label,
        frame_time_s=frame_set.frame_time_s,
        reference=frame_set.reference,
        channel=frame_set.channel,
        noise_sigma_nm=float(sigma_nm),
        noise_seed=int(seed),
        frame_starts_s=frame_set.frame_starts_s,
        frame_midpoints_s=frame_set.frame_midpoints_s,
        absolute_truth_nm=frame_set.absolute_truth_nm,
        scan_start_truth_nm=frame_set.scan_start_truth_nm,
        images_nm=images,
    )
