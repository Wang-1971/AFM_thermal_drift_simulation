import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from predictive_drift_bench.configuration import load_config
from predictive_drift_bench.simulation import (
    build_clean_frame_set,
    frame_count_for,
    load_protocol_context,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_config_loads_and_manifest_is_intact():
    config = load_config(PROJECT_ROOT / "configs" / "benchmark.yaml")
    manifest_path = config.presentation_root / "MANIFEST.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = config.presentation_root / entry["path"]
        assert path.is_file(), entry["path"]
        assert path.stat().st_size == entry["size_bytes"], entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]


def test_frame_count_validation():
    assert frame_count_for(30.0, 480.0) == 16
    assert frame_count_for(60.0, 480.0) == 8
    with pytest.raises(ValueError, match="divide"):
        frame_count_for(70.0, 480.0)


def test_rigid_frame_set_truth_and_shapes():
    config = load_config(PROJECT_ROOT / "configs" / "benchmark.yaml")
    spec = config.protocols[0]
    context = load_protocol_context(
        presentation_root=config.presentation_root,
        spec=spec,
        scan=config.scan,
        base_frame_time_s=120.0,
    )
    frames = build_clean_frame_set(
        context=context,
        mode="rigid",
        frame_time_s=120.0,
        reference="zero",
        channel="xy",
        scan=config.scan,
    )
    assert frames.n_frames == 4
    assert frames.images_nm.shape == (4, config.scan.n_y, config.scan.n_x)
    assert frames.absolute_truth_nm.shape == (4, 2)
    np.testing.assert_allclose(frames.absolute_truth_nm[0], [0.0, 0.0], atol=1e-12)
    assert np.all(np.isfinite(frames.images_nm))


def test_raster_frame_set_truth_and_reference_modes():
    config = load_config(PROJECT_ROOT / "configs" / "benchmark.yaml")
    spec = config.protocols[0]
    context = load_protocol_context(
        presentation_root=config.presentation_root,
        spec=spec,
        scan=config.scan,
        base_frame_time_s=120.0,
    )
    zero = build_clean_frame_set(
        context=context,
        mode="raster",
        frame_time_s=60.0,
        reference="zero",
        channel="xyz",
        scan=config.scan,
    )
    scan_start = build_clean_frame_set(
        context=context,
        mode="raster",
        frame_time_s=60.0,
        reference="scan_start",
        channel="xyz",
        scan=config.scan,
    )
    assert zero.n_frames == scan_start.n_frames == 8
    np.testing.assert_allclose(zero.absolute_truth_nm, zero.visible_truth_nm, atol=1e-12)
    # The per-frame baseline removes the absolute starting drift, so the visible
    # displacement is generally smaller than the absolute frame displacement.
    assert np.max(np.linalg.norm(scan_start.visible_truth_nm, axis=1)) < np.max(
        np.linalg.norm(scan_start.absolute_truth_nm, axis=1)
    )
