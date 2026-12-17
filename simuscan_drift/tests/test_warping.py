import numpy as np
import pytest

from simuscan_drift.drift_field import DriftField
from simuscan_drift.warping import warp_image


def make_field(height, dx=0.0, dy=0.0):
    return DriftField(
        dx_px=np.full(height, float(dx)),
        dy_px=np.full(height, float(dy)),
        protocol="test",
        severity=1.0,
        rotation_deg=0,
        window_start_s=0.0,
    )


def test_identity_is_exact():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    np.testing.assert_array_equal(warp_image(image, make_field(8)), image)


def test_x_shift_moves_content_left():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[10, 10] = 255
    out = warp_image(image, make_field(20, dx=3.0))
    assert out[10, 7] == 255
    assert out[10, 10] == 0


def test_y_shift_moves_content_up():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[10, 10] = 255
    out = warp_image(image, make_field(20, dy=2.0))
    assert out[8, 10] == 255


def test_rgb_and_dtype_guard():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[4, 4] = [10, 20, 30]
    out = warp_image(image, make_field(8))
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    with pytest.raises(ValueError, match="uint8"):
        warp_image(image.astype(np.float32), make_field(8))
