"""Row-time mapping and row-wise drift conversion for the detector replay."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def physical_row_midpoint_times(scan: object) -> np.ndarray:
    """Return the midpoint acquisition time of each active trace line."""
    acquisition = np.asarray(scan.acquisition_time_s, dtype=float)
    if acquisition.ndim != 2:
        raise ValueError("scan.acquisition_time_s must be two-dimensional")
    return acquisition.mean(axis=1)


def detector_row_coordinates(
    detector_height: int, physical_height: int
) -> np.ndarray:
    """Map detector row centres to physical row-centre coordinates.

    Detector row ``y`` has normalised slow-axis position ``(y + 0.5) / H``.
    Physical row ``i`` has normalised position ``(i + 0.5) / N``.  The
    returned coordinate is in physical-row-index units and is clamped by the
    interpolation step at the boundary bands.
    """
    if detector_height < 2 or physical_height < 2:
        raise ValueError("detector_height and physical_height must be at least 2")
    centres = (np.arange(detector_height, dtype=float) + 0.5) / detector_height
    return centres * physical_height - 0.5


def detector_row_times(
    physical_times: np.ndarray, detector_height: int
) -> np.ndarray:
    """Interpolate physical row-midpoint times onto detector image rows."""
    physical_times = np.asarray(physical_times, dtype=float)
    if physical_times.ndim != 1 or physical_times.size < 2:
        raise ValueError("physical_times must be a one-dimensional array")
    coordinates = detector_row_coordinates(detector_height, physical_times.size)
    return np.interp(
        coordinates,
        np.arange(physical_times.size, dtype=float),
        physical_times,
        left=physical_times[0],
        right=physical_times[-1],
    )


def detector_row_times_from_scan(scan: object, detector_height: int) -> np.ndarray:
    """Derive one timestamp per detector row from a simulated raster scan."""
    return detector_row_times(physical_row_midpoint_times(scan), detector_height)


def validate_strict_row_map(dy_px: np.ndarray, height: Optional[int] = None) -> None:
    """Raise when ``y + dy[y]`` is not strictly increasing."""
    dy_px = np.asarray(dy_px, dtype=float)
    if dy_px.ndim != 1:
        raise ValueError("dy_px must be one-dimensional")
    if height is not None and dy_px.size != int(height):
        raise ValueError("dy_px length does not match height")
    if dy_px.size < 2:
        raise ValueError("dy_px must contain at least two rows")
    if not np.all(np.isfinite(dy_px)):
        raise ValueError("dy_px must be finite")
    row_map = np.arange(dy_px.size, dtype=float) + dy_px
    if np.any(np.diff(row_map) <= 0.0):
        raise ValueError(
            "row map y + dy[y] is not strictly increasing; the pullback is not invertible"
        )


def drift_to_pixels(
    dx_nm: np.ndarray,
    dy_nm: np.ndarray,
    *,
    fov_width_nm: float,
    fov_height_nm: float,
    image_width_px: int,
    image_height_px: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert signed displacement in nanometres to detector pixels."""
    if fov_width_nm <= 0 or fov_height_nm <= 0:
        raise ValueError("field-of-view dimensions must be positive")
    if image_width_px < 2 or image_height_px < 2:
        raise ValueError("image dimensions must be at least 2 pixels")
    dx_nm = np.asarray(dx_nm, dtype=float)
    dy_nm = np.asarray(dy_nm, dtype=float)
    if dx_nm.shape != dy_nm.shape:
        raise ValueError("dx_nm and dy_nm must have the same shape")
    pitch_x = float(fov_width_nm) / float(image_width_px)
    pitch_y = float(fov_height_nm) / float(image_height_px)
    return dx_nm / pitch_x, dy_nm / pitch_y
