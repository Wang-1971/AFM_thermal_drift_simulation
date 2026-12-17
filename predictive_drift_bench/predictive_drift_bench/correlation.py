"""Sub-pixel pairwise displacement measurement by normalized cross-correlation.

Sign convention
---------------
``estimate_pair_shift(reference, moving)`` returns the drift difference
``r_moving - r_reference`` in pixels, not the visual shift of features.  For a
surface sampled at ``x_nominal + drift`` a positive drift moves image features
in the negative image direction.  The returned quantity therefore has the same
sign as the absolute tip drift difference.  This convention is exercised in
``tests/test_correlation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class PairShift:
    dx_px: float
    dy_px: float
    peak: float
    at_search_boundary: bool


def _parabolic_offset(left: float, centre: float, right: float) -> float:
    denominator = left - 2.0 * centre + right
    if abs(denominator) < 1.0e-15:
        return 0.0
    return 0.5 * (left - right) / denominator


def estimate_pair_shift(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    sigma_px: float = 1.0,
    max_shift_fraction: float = 0.25,
) -> PairShift:
    """Estimate the relative tip drift between two images.

    The images are zero-mean Gaussian-smoothed normalized cross-correlations.
    A parabolic fit around the discrete peak provides sub-pixel estimates.
    """
    reference = np.asarray(reference, dtype=float)
    moving = np.asarray(moving, dtype=float)
    if reference.ndim != 2 or moving.ndim != 2:
        raise ValueError("images must be 2-D")
    if reference.shape != moving.shape:
        raise ValueError("reference and moving images must have the same shape")
    if reference.shape[0] < 4 or reference.shape[1] < 4:
        raise ValueError("images must be at least 4 x 4 pixels")
    if not (np.all(np.isfinite(reference)) and np.all(np.isfinite(moving))):
        raise ValueError("images must be finite")
    if sigma_px < 0:
        raise ValueError("sigma_px must be non-negative")
    if not (0.0 < max_shift_fraction <= 0.5):
        raise ValueError("max_shift_fraction must be in (0, 0.5]")

    if sigma_px > 0:
        reference = gaussian_filter(reference, sigma=sigma_px, mode="reflect")
        moving = gaussian_filter(moving, sigma=sigma_px, mode="reflect")
    reference = reference - reference.mean()
    moving = moving - moving.mean()
    denominator = float(np.sqrt(np.sum(reference**2) * np.sum(moving**2)))
    if denominator <= 1.0e-15:
        raise ValueError("images have no variance; cannot estimate a shift")

    cross = np.fft.fft2(reference) * np.conj(np.fft.fft2(moving))
    corr = np.fft.fftshift(np.fft.ifft2(cross / denominator).real)

    n_y, n_x = reference.shape
    cy, cx = n_y // 2, n_x // 2
    max_dy = int(max_shift_fraction * n_y)
    max_dx = int(max_shift_fraction * n_x)
    y0, y1 = cy - max_dy, cy + max_dy + 1
    x0, x1 = cx - max_dx, cx + max_dx + 1
    search = corr[y0:y1, x0:x1]
    iy, ix = np.unravel_index(int(np.argmax(search)), search.shape)
    peak_y = int(iy - max_dy)
    peak_x = int(ix - max_dx)
    at_boundary = (
        abs(peak_y) == max_dy or abs(peak_x) == max_dx
    )

    y = cy + peak_y
    x = cx + peak_x
    centre = float(corr[y, x])
    sub_y = _parabolic_offset(
        float(corr[(y - 1) % n_y, x]),
        centre,
        float(corr[(y + 1) % n_y, x]),
    )
    sub_x = _parabolic_offset(
        float(corr[y, (x - 1) % n_x]),
        centre,
        float(corr[y, (x + 1) % n_x]),
    )
    return PairShift(
        dx_px=float(peak_x + sub_x),
        dy_px=float(peak_y + sub_y),
        peak=centre,
        at_search_boundary=bool(at_boundary),
    )
