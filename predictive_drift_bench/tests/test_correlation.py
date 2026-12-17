import numpy as np
import pytest
from scipy.ndimage import shift as nd_shift

from predictive_drift_bench.correlation import estimate_pair_shift


def blob(shape=(96, 96), y=42.0, x=51.0, sy=3.0, sx=3.0):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return np.exp(-0.5 * ((yy - y) / sy) ** 2 - 0.5 * ((xx - x) / sx) ** 2)


def test_sign_and_subpixel_recovery():
    reference = blob()
    for drift_x_px, drift_y_px in [(1.3, -2.4), (-3.0, 1.0), (0.25, 0.75)]:
        # A positive tip drift moves image content in the opposite direction.
        moving = nd_shift(reference, (-drift_y_px, -drift_x_px), order=3)
        result = estimate_pair_shift(reference, moving, sigma_px=1.0)
        assert result.dx_px == pytest.approx(drift_x_px, abs=0.08)
        assert result.dy_px == pytest.approx(drift_y_px, abs=0.08)
        assert not result.at_search_boundary


def test_zero_shift_and_peak_quality():
    reference = blob()
    result = estimate_pair_shift(reference, reference.copy(), sigma_px=1.0)
    assert abs(result.dx_px) < 0.02
    assert abs(result.dy_px) < 0.02
    assert result.peak > 0.99


def test_bad_inputs():
    image = blob()
    with pytest.raises(ValueError, match="2-D"):
        estimate_pair_shift(image[None], image[None])
    with pytest.raises(ValueError, match="same shape"):
        estimate_pair_shift(image, image[:-1])
    with pytest.raises(ValueError, match="finite"):
        estimate_pair_shift(image, np.full_like(image, np.nan))
    with pytest.raises(ValueError, match="variance"):
        estimate_pair_shift(np.ones_like(image), np.ones_like(image))
