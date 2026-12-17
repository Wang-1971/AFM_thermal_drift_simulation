import numpy as np
import pytest

from simuscan_drift.drift_bank import (
    DriftBank,
    ProtocolTrajectory,
    load_bank,
    save_bank,
)


def make_bank():
    t = np.linspace(0.0, 10.0, 11)
    return DriftBank(
        {
            "test": ProtocolTrajectory(
                name="test",
                t_s=t,
                dx_nm=t.copy(),
                dy_nm=np.zeros_like(t),
                hold_start_s=0.0,
                hold_end_s=10.0,
            )
        }
    )


def test_save_load_roundtrip(work_dir):
    path = work_dir / "bank.npz"
    save_bank(make_bank(), path)
    loaded = load_bank(path)
    assert loaded.names == ["test"]
    np.testing.assert_allclose(
        loaded.protocols["test"].dx_nm, make_bank().protocols["test"].dx_nm
    )
    assert loaded.protocols["test"].hold_end_s == 10.0


def test_sample_is_deterministic_and_starts_at_zero():
    bank = make_bank()
    dx1, dy1, name1, start1 = bank.sample_row_drift(np.random.default_rng(123), 4.0, 5)
    dx2, dy2, name2, start2 = bank.sample_row_drift(np.random.default_rng(123), 4.0, 5)
    np.testing.assert_allclose(dx1, dx2)
    np.testing.assert_allclose(dy1, dy2)
    assert name1 == name2 == "test"
    assert start1 == start2
    assert dx1.shape == (5,)
    assert dx1[0] == 0.0
    assert dy1[0] == 0.0


def test_rejects_window_longer_than_hold():
    with pytest.raises(ValueError, match="longer than"):
        make_bank().sample_row_drift(np.random.default_rng(0), 11.0, 5)


def test_rejects_empty_protocols():
    with pytest.raises(ValueError, match="no protocols"):
        DriftBank({}).sample_row_drift(np.random.default_rng(0), 4.0, 5)
