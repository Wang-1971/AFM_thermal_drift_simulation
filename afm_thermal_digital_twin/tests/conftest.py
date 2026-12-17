"""Shared fixtures for the Phase 1 verification tests."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

from src.configuration import (
    load_instrument_configs,
    load_scan_config,
    load_temperature_program,
)
from src.drift_model import DriftModelConfig, DriftTrajectory
from src.raster_scan import ScanConfig
from src.reference_surface import ReferenceSurface
from src.temperature_program import TemperatureProgramConfig
from src.thermal_model import simulate_thermal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


@pytest.fixture
def test_tmp_path():
    """Writable, cleaned-up temporary directory inside the project tree.

    This avoids relying on the process temp directory, which is not always
    writable in confined execution environments.  The directory is created
    with default permissions (unlike ``tempfile.mkdtemp`` on some Windows
    configurations) and removed after the test.
    """
    root = PROJECT_ROOT / ".test_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="session")
def instrument():
    return load_instrument_configs(CONFIG_DIR / "instrument.yaml")


@pytest.fixture(scope="session")
def scan_config():
    return load_scan_config(CONFIG_DIR / "scan.yaml")


@pytest.fixture(scope="session")
def fast_program():
    return load_temperature_program(CONFIG_DIR / "fast_heating.yaml")


@pytest.fixture(scope="session")
def slow_program():
    return load_temperature_program(CONFIG_DIR / "slow_heating.yaml")


@pytest.fixture(scope="session")
def fast_thermal(instrument, fast_program):
    return simulate_thermal(fast_program, instrument.thermal)


@pytest.fixture(scope="session")
def small_program():
    """A short constant-temperature program used for low-level scan tests."""
    return TemperatureProgramConfig(
        name="test_constant",
        initial_temperature_C=25.0,
        target_temperature_C=25.0,
        heating_duration_s=1.0,
        holding_duration_s=100.0,
        cooling_duration_s=1.0,
        recovery_duration_s=1.0,
        output_interval_s=1.0,
    )


@pytest.fixture(scope="session")
def small_surface():
    """A smooth ground-truth surface over a larger domain than its nominal FOV."""
    fov = 320.0
    margin = 100.0
    resolution = 421
    x = np.linspace(-margin, fov + margin, resolution)
    y = np.linspace(-margin, fov + margin, resolution)
    x_grid, y_grid = np.meshgrid(x, y)
    height = (
        8.0 * np.exp(-((x_grid - 160.0) ** 2 + (y_grid - 160.0) ** 2) / (2.0 * 45.0**2))
        + 0.15 * np.sin(2.0 * np.pi * x_grid / 80.0) * np.cos(2.0 * np.pi * y_grid / 95.0)
    )
    return ReferenceSurface.from_height_map(
        x,
        y,
        height,
        fov_width_nm=fov,
        fov_height_nm=fov,
        name="test_surface",
    )


@pytest.fixture(scope="session")
def small_scan():
    return ScanConfig(
        n_x=64,
        n_y=64,
        frame_time_s=64.0,
        trace_fraction=0.8,
        retrace_fraction=0.2,
        start_at="holding_start",
        start_offset_s=0.0,
        drift_reference="scan_start",
        bidirectional=False,
    )


@pytest.fixture
def make_drift():
    """Factory for an absolute XYZ trajectory on a supplied time grid."""

    def _make(
        times_s: np.ndarray,
        x_nm: float | np.ndarray,
        y_nm: float | np.ndarray,
        z_nm: float | np.ndarray,
    ) -> DriftTrajectory:
        times = np.asarray(times_s, dtype=float)
        x = np.broadcast_to(np.asarray(x_nm, dtype=float), times.shape).copy()
        y = np.broadcast_to(np.asarray(y_nm, dtype=float), times.shape).copy()
        z = np.broadcast_to(np.asarray(z_nm, dtype=float), times.shape).copy()
        zeros = np.zeros((times.size, 3, 5), dtype=float)
        return DriftTrajectory(
            time_s=times,
            displacement_nm=np.column_stack([x, y, z]),
            velocity_nm_s=np.zeros((times.size, 3), dtype=float),
            theta=np.zeros((times.size, 5), dtype=float),
            mode_contributions_nm=zeros,
            config=DriftModelConfig.zero(),
        )

    return _make
