from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from heat_bends_detection import assets, metrics
from heat_bends_detection.config import load_bridge_config
from heat_bends_detection.rows import (
    detector_row_times,
    drift_to_pixels,
    validate_strict_row_map,
)

def has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def test_config_uses_relative_roots():
    raw_text = (Path(__file__).resolve().parents[1] / "configs" / "bridge.yaml").read_text(
        encoding="utf-8"
    )
    assert "C:\\" not in raw_text
    assert "C:/" not in raw_text
    assert "/Users/" not in raw_text


def test_metric_arithmetic_and_retention_definitions():
    payload = {
        "results": {
            "paired": {
                "base": {
                    "clean": {"mAP50_95_box": 0.70},
                    "program_A": {"mAP50_95_box": 0.74},
                    "program_B": {"mAP50_95_box": 0.66},
                },
                "clean_ft": {
                    "clean": {"mAP50_95_box": 0.80},
                    "program_A": {"mAP50_95_box": 0.81},
                    "program_B": {"mAP50_95_box": 0.79},
                },
                "drift_ft": {
                    "clean": {"mAP50_95_box": 0.82},
                    "program_A": {"mAP50_95_box": 0.85},
                    "program_B": {"mAP50_95_box": 0.80},
                },
            }
        }
    }
    rows = metrics.build_retention_rows(payload, "paired", ("clean", "program_A", "program_B"))
    clean, a, b = rows
    assert clean["G_base"] == pytest.approx(0.0)
    assert a["G_base"] == pytest.approx(0.04)
    assert b["G_base"] == pytest.approx(-0.04)
    assert a["U"] == pytest.approx(0.04)
    assert a["R"] == pytest.approx(0.02)
    assert b["U"] == pytest.approx(0.01)
    assert b["R"] == pytest.approx(-0.01)
    assert all(row["retention_identified"] for row in rows)


def test_retention_is_unidentified_without_clean_control():
    payload = {
        "results": {
            "paired": {
                "base": {
                    "clean": {"mAP50_95_box": 0.70},
                    "program_B": {"mAP50_95_box": 0.66},
                },
                "drift_ft": {
                    "clean": {"mAP50_95_box": 0.82},
                    "program_B": {"mAP50_95_box": 0.80},
                },
            }
        }
    }
    rows = metrics.build_retention_rows(payload, "paired", ("clean", "program_B"))
    b = next(row for row in rows if row["condition"] == "program_B")
    assert b["U"] is None
    assert b["R"] is None
    assert b["retention_identified"] is False


def test_row_time_mapping_and_monotonic_validation():
    physical_times = np.array([0.5, 1.0, 1.5, 2.0])
    mapped = detector_row_times(physical_times, 8)
    assert mapped.shape == (8,)
    assert np.all(np.diff(mapped) >= 0)
    assert mapped[0] == pytest.approx(0.5)
    assert mapped[-1] == pytest.approx(2.0)
    validate_strict_row_map(np.zeros(8), 8)
    with pytest.raises(ValueError):
        validate_strict_row_map(np.array([0.0, 0.0, -2.0, 0.0]), 4)
    dx, dy = drift_to_pixels(
        np.array([1.953125]),
        np.array([3.90625]),
        fov_width_nm=1000.0,
        fov_height_nm=1000.0,
        image_width_px=512,
        image_height_px=512,
    )
    assert dx == pytest.approx(1.0)
    assert dy == pytest.approx(2.0)


def test_programs_differ_only_in_heating_duration():
    config = load_bridge_config()
    from heat_bends_detection.utils import read_yaml

    program_a = read_yaml(config.program_a_path)
    program_b = read_yaml(config.program_b_path)
    differing = sorted(key for key in set(program_a) | set(program_b) if program_a.get(key) != program_b.get(key))
    assert differing == ["heating_duration_s", "name"]


def test_forward_physics_and_original_metric_verification():
    config = load_bridge_config()
    from heat_bends_detection.forward import run_forward_comparison

    comparison = run_forward_comparison(config)
    assert comparison.rate_ratio == pytest.approx(0.7003891050583658, rel=0, abs=1e-15)
    assert comparison.metrics_a.hold_lateral_drift_nm == pytest.approx(36.059706004040166, abs=1e-9)
    assert comparison.metrics_b.hold_lateral_drift_nm == pytest.approx(28.593610272366927, abs=1e-9)
    assert comparison.metrics_a.image_height_rmse_nm == pytest.approx(1.3968532356930765, abs=1e-9)
    assert comparison.metrics_b.image_height_rmse_nm == pytest.approx(1.539495980254263, abs=1e-9)
    assert comparison.metrics_a.scan_window_endpoint_xy_nm == pytest.approx(48.254082513139274, abs=1e-9)
    assert comparison.metrics_b.scan_window_endpoint_xy_nm == pytest.approx(33.41395735796528, abs=1e-9)
    assert comparison.metrics_a.decomposition_residual_nm2 == pytest.approx(0.0, abs=1e-12)
    assert comparison.metrics_b.decomposition_residual_nm2 == pytest.approx(0.0, abs=1e-12)
    assert comparison.metrics_a.max_within_line_xy_deviation_detector_px == pytest.approx(
        0.11316456544516462, abs=1e-9
    )
    assert comparison.metrics_b.max_within_line_xy_deviation_detector_px == pytest.approx(
        0.08236227615403087, abs=1e-9
    )

    with config.original_metrics_path.open("r", newline="", encoding="utf-8") as handle:
        original = {row["protocol"]: row for row in csv.DictReader(handle)}
    for program_id, computed in (
        ("A", comparison.metrics_a),
        ("B", comparison.metrics_b),
    ):
        assert computed.image_height_rmse_nm == pytest.approx(
            float(original[program_id]["image_height_rmse_nm"]), abs=1e-9
        )
        assert computed.hold_lateral_drift_nm == pytest.approx(
            float(original[program_id]["hold_lateral_drift_nm"]), abs=1e-9
        )


def test_trajectory_interface_covers_scan_and_rows():
    config = load_bridge_config()
    from heat_bends_detection.forward import run_forward_comparison

    comparison = run_forward_comparison(config)
    for run in (comparison.run_a, comparison.run_b):
        times = np.asarray(run.drift.time_s, dtype=float)
        assert np.all(np.diff(times) > 0)
        assert times[0] <= run.scan.scan_start_time_s
        assert run.scan.scan_end_time_s <= times[-1]
    for program_id in ("A", "B"):
        program = comparison.run_a if program_id == "A" else comparison.run_b
        scan_start = float(program.scan.scan_start_time_s)
        scan_end = float(program.scan.scan_end_time_s)
        assert scan_end - scan_start == pytest.approx(240.0)
        assert program.program.phase_start_time("holding") <= scan_start
        assert scan_start < program.program.phase_end_time("holding")


def test_class_mapping_and_source_split_metadata():
    config = load_bridge_config()
    mapping = assets.verify_class_mapping(config, base_names=config.target_names)
    assert mapping["verified"] is True
    assert mapping["source_names_match"] is True
    assert mapping["class_map_is_bijection"] is True
    assert mapping["class_map_matches_semantic_pairs"] is True
    counts = assets._source_dataset_counts(config)
    assert counts["split_image_counts"] == {"train": 56, "val": 8, "test": 16}
    assert counts["test_label_objects"] == 128


def test_final_physics_verification_matches_imported_metrics(final_run):
    import json

    verification = json.loads(
        (final_run / "physics" / "verification.json").read_text(encoding="utf-8")
    )
    assert verification["matched"] is True
    assert max(verification["max_absolute_difference"].values()) == 0.0


@pytest.mark.skipif(has_torch(), reason="torch-free import check is meaningful only without torch")
def test_forward_and_report_import_without_torch():
    import sys

    import heat_bends_detection.forward  # noqa: F401
    import heat_bends_detection.report  # noqa: F401

    assert "torch" not in sys.modules
    assert "ultralytics" not in sys.modules
