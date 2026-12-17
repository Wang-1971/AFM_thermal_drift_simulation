"""Build a per-scan-row drift field in pixel coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .configuration import DriftConfig
from .drift_bank import DriftBank


@dataclass(frozen=True)
class DriftField:
    dx_px: np.ndarray
    dy_px: np.ndarray
    protocol: str
    severity: float
    rotation_deg: int
    window_start_s: float

    @property
    def height(self) -> int:
        return int(self.dx_px.shape[0])


def _rotate(
    dx: np.ndarray, dy: np.ndarray, rotation_deg: int
) -> Tuple[np.ndarray, np.ndarray]:
    if rotation_deg == 0:
        return dx, dy
    if rotation_deg == 90:
        return -dy, dx
    if rotation_deg == 180:
        return -dx, -dy
    if rotation_deg == 270:
        return dy, -dx
    raise ValueError("rotation_deg must be one of 0, 90, 180, 270")


def build_drift_field(
    bank: DriftBank,
    rng: np.random.Generator,
    config: DriftConfig,
    height: int,
    width: int,
    severity: Optional[float] = None,
    rotation_deg: Optional[int] = None,
) -> DriftField:
    height = int(height)
    width = int(width)
    if height < 2 or width < 2:
        raise ValueError("Image height and width must be at least 2 pixels")
    if severity is None:
        low, high = config.train_severity
        severity = float(rng.uniform(low, high))
    severity = float(severity)
    if not np.isfinite(severity) or severity < 0:
        raise ValueError("severity must be a finite non-negative number")
    if rotation_deg is None:
        if config.rotate_multiples_of_90:
            rotation_deg = int(rng.choice([0, 90, 180, 270]))
        else:
            rotation_deg = 0
    if rotation_deg not in (0, 90, 180, 270):
        raise ValueError("rotation_deg must be one of 0, 90, 180, 270")

    dx_nm, dy_nm, protocol, start = bank.sample_row_drift(
        rng, config.frame_time_s, height
    )
    dx_rot, dy_rot = _rotate(dx_nm, dy_nm, rotation_deg)
    px_per_nm = float(width) / float(config.fov_nm)
    dx_px = np.asarray(dx_rot, dtype=float) * severity * px_per_nm
    dy_px = np.asarray(dy_rot, dtype=float) * severity * px_per_nm

    y_out = np.arange(height, dtype=float)
    y_in = y_out + dy_px
    if np.any(np.diff(y_in) <= 0.0):
        y_in = np.maximum.accumulate(y_in)
        y_in = y_in + np.arange(height, dtype=float) * 1e-6
        dy_px = y_in - y_out
    return DriftField(
        dx_px=dx_px,
        dy_px=dy_px,
        protocol=protocol,
        severity=severity,
        rotation_deg=rotation_deg,
        window_start_s=float(start),
    )
