import numpy as np
import pytest

from simuscan_drift.configuration import DriftConfig
from simuscan_drift.drift_bank import DriftBank, ProtocolTrajectory
from simuscan_drift.drift_field import build_drift_field


def bank_from(dx_nm, dy_nm, hold=4.0):
    count = len(dx_nm)
    t = np.linspace(0.0, hold, count)
    return DriftBank(
        {
            "test": ProtocolTrajectory(
                "test",
                t,
                np.asarray(dx_nm, dtype=float),
                np.asarray(dy_nm, dtype=float),
                0.0,
                hold,
            )
        }
    )


def test_scale_severity_and_rotation():
    count = 5
    dx = np.linspace(0.0, 40.0, count)
    dy = np.zeros(count)
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=100.0, rotate_multiples_of_90=False)
    field = build_drift_field(
        bank_from(dx, dy),
        np.random.default_rng(0),
        cfg,
        height=count,
        width=100,
        severity=1.0,
        rotation_deg=0,
    )
    np.testing.assert_allclose(field.dx_px, dx - dx[0])
    np.testing.assert_allclose(field.dy_px, 0.0)

    rotated = build_drift_field(
        bank_from(dx, dy),
        np.random.default_rng(0),
        cfg,
        height=count,
        width=100,
        severity=1.0,
        rotation_deg=90,
    )
    np.testing.assert_allclose(rotated.dx_px, 0.0)
    np.testing.assert_allclose(rotated.dy_px, dx - dx[0])

    doubled = build_drift_field(
        bank_from(dx, dy),
        np.random.default_rng(0),
        cfg,
        height=count,
        width=100,
        severity=2.0,
        rotation_deg=0,
    )
    np.testing.assert_allclose(doubled.dx_px, 2.0 * field.dx_px)


def test_monotonic_y_guard():
    count = 5
    dy = -2.0 * np.arange(count)
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=10.0, rotate_multiples_of_90=False)
    field = build_drift_field(
        bank_from(np.zeros(count), dy),
        np.random.default_rng(0),
        cfg,
        height=count,
        width=10,
        severity=1.0,
        rotation_deg=0,
    )
    y_in = np.arange(count) + field.dy_px
    assert np.all(np.diff(y_in) > 0)


def test_rejects_bad_rotation():
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=10.0)
    with pytest.raises(ValueError, match="rotation"):
        build_drift_field(
            bank_from(np.zeros(5), np.zeros(5)),
            np.random.default_rng(0),
            cfg,
            height=5,
            width=10,
            severity=1.0,
            rotation_deg=45,
        )
