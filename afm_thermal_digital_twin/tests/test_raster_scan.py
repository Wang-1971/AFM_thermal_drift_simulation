"""Tests for time-resolved raster acquisition and image formation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.drift_model import relative_drift
from src.raster_scan import simulate_raster_scan


def _times(program):
    return np.asarray(program.time_grid(), dtype=float)


def test_zero_drift_reproduces_reference_image(small_program, small_surface, small_scan, make_drift):
    drift = make_drift(_times(small_program), 0.0, 0.0, 0.0)
    scan = simulate_raster_scan(drift, small_surface, small_scan, small_program)
    assert np.allclose(scan.image_xy_nm, scan.reference_height_nm, equal_nan=True)
    assert np.allclose(scan.image_z_nm, scan.reference_height_nm, equal_nan=True)
    assert np.allclose(scan.image_xyz_nm, scan.reference_height_nm, equal_nan=True)
    assert scan.out_of_bounds_count == 0
    assert np.all(scan.valid_mask)


def test_pure_z_drift_adds_height_without_changing_sampling_coordinates(
    small_program, small_surface, small_scan, make_drift
):
    times = _times(small_program)
    z_drift = 1.25 + 0.02 * times
    drift = make_drift(times, 0.0, 0.0, z_drift)
    scan_config = replace(small_scan, drift_reference="zero")
    scan = simulate_raster_scan(drift, small_surface, scan_config, small_program)
    assert np.allclose(scan.x_actual_nm, scan.x_nominal_nm)
    assert np.allclose(scan.y_actual_nm, scan.y_nominal_nm)
    assert np.allclose(scan.image_xy_nm, scan.reference_height_nm)
    assert np.allclose(scan.image_z_nm, scan.reference_height_nm + scan.drift_nm[..., 2])
    assert np.allclose(scan.image_xyz_nm, scan.image_z_nm)
    assert np.allclose(scan.drift_nm[..., 0], 0.0)
    assert np.allclose(scan.drift_nm[..., 1], 0.0)


def test_pure_xy_drift_changes_coordinates_without_independent_z_offset(
    small_program, small_surface, small_scan, make_drift
):
    times = _times(small_program)
    drift = make_drift(times, 0.03 * times, -0.01 * times, 0.0)
    scan_config = replace(small_scan, drift_reference="scan_start")
    scan = simulate_raster_scan(drift, small_surface, scan_config, small_program)
    assert not np.allclose(scan.x_actual_nm, scan.x_nominal_nm)
    assert not np.allclose(scan.y_actual_nm, scan.y_nominal_nm)
    assert np.allclose(scan.drift_nm[..., 2], 0.0)
    assert np.allclose(scan.image_z_nm, scan.reference_height_nm)
    assert np.allclose(scan.image_xy_nm, scan.image_xyz_nm, equal_nan=True)


def test_known_constant_lateral_displacement_gives_expected_translation(
    small_program, small_surface, small_scan, make_drift
):
    times = _times(small_program)
    # One nominal scan pixel is 320/64 = 5 nm in both axes.
    pixel_nm = small_surface.fov_width_nm / small_scan.n_x
    drift = make_drift(times, 2.0 * pixel_nm, 1.0 * pixel_nm, 0.0)
    scan_config = replace(small_scan, drift_reference="zero")
    scan = simulate_raster_scan(drift, small_surface, scan_config, small_program)
    expected = scan.reference_height_nm[1:, 2:]
    observed = scan.image_xy_nm[:-1, :-2]
    assert np.allclose(observed, expected, equal_nan=True)
    assert scan.valid_mask[:-1, :-2].all()


def test_raster_timestamps_increase_in_scan_order_and_include_retrace_dead_time(
    small_program, small_surface, small_scan, make_drift
):
    drift = make_drift(_times(small_program), 0.0, 0.0, 0.0)
    scan = simulate_raster_scan(drift, small_surface, small_scan, small_program)
    times = scan.acquisition_time_s.ravel()
    assert np.all(np.diff(times) > 0.0)
    expected_pixel_dwell = small_scan.trace_time_per_line_s / small_scan.n_x
    assert scan.acquisition_time_s[0, 1] - scan.acquisition_time_s[0, 0] == pytest.approx(
        expected_pixel_dwell
    )
    # The gap between the last trace pixel of line i and the first pixel of
    # line i+1 includes the retrace time rather than hiding it.
    line_gap = scan.acquisition_time_s[1, 0] - scan.acquisition_time_s[0, -1]
    assert line_gap > small_scan.retrace_time_per_line_s - 1.0e-12


def test_out_of_bounds_sampling_is_detected_not_clipped_or_wrapped(
    small_program, small_surface, small_scan, make_drift
):
    drift = make_drift(_times(small_program), 3000.0, 0.0, 0.0)
    scan_config = replace(small_scan, drift_reference="zero")
    scan = simulate_raster_scan(drift, small_surface, scan_config, small_program)
    assert scan.out_of_bounds_count == scan.valid_mask.size
    assert not np.any(scan.valid_mask)
    assert np.all(np.isnan(scan.image_xy_nm))
    assert np.all(np.isnan(scan.image_xyz_nm))


def test_reference_surface_interpolation_outside_domain_is_nan(small_surface):
    assert small_surface.in_bounds(100.0, 100.0)
    assert not small_surface.in_bounds(-500.0, 100.0)
    assert np.isnan(small_surface.height(-500.0, 100.0))
    assert np.isnan(small_surface.height(5000.0, 5000.0))


def test_bidirectional_retrace_channel_is_time_ordered_physically(
    small_program, small_surface, small_scan, make_drift
):
    drift = make_drift(_times(small_program), 0.0, 0.0, 0.0)
    scan = simulate_raster_scan(
        drift,
        small_surface,
        replace(small_scan, bidirectional=True),
        small_program,
    )
    assert scan.retrace is not None
    retrace_times = scan.retrace.acquisition_time_s
    # The retrace channel is stored in display order, so within each line its
    # acquisition timestamps decrease from west to east.
    assert np.all(np.diff(retrace_times[0]) < 0.0)
    # Every retrace sample occurs after all trace samples of the same line.
    assert np.all(retrace_times >= scan.acquisition_time_s[:, -1][:, None] - 1.0e-12)


def test_scan_start_is_beginning_of_holding_by_default(
    small_program, small_surface, small_scan, make_drift
):
    drift = make_drift(_times(small_program), 0.0, 0.0, 0.0)
    scan = simulate_raster_scan(drift, small_surface, small_scan, small_program)
    assert scan.scan_start_time_s == pytest.approx(small_program.phase_start_time("holding"))
    assert scan.scan_end_time_s - scan.scan_start_time_s == pytest.approx(small_scan.frame_time_s)
