from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from heat_bends_detection.rows import validate_strict_row_map


def _modules(config):
    if str(config.simuscan_drift_root) not in sys.path:
        sys.path.insert(0, str(config.simuscan_drift_root))
    import simuscan_drift.drift_field as drift_field
    import simuscan_drift.labels as labels
    import simuscan_drift.warping as warping

    return drift_field, labels, warping


def _field(drift_field, dx, dy):
    return drift_field.DriftField(
        dx_px=np.asarray(dx, dtype=float),
        dy_px=np.asarray(dy, dtype=float),
        protocol="unit_test",
        severity=1.0,
        rotation_deg=0,
        window_start_s=0.0,
    )


def _row_image(height: int, width: int) -> np.ndarray:
    rows = np.repeat(np.arange(height, dtype=np.uint8)[:, None], width, axis=1)
    return rows


def _column_image(height: int, width: int) -> np.ndarray:
    return np.repeat(np.arange(width, dtype=np.uint8)[None, :], height, axis=0)


@pytest.mark.parametrize("shift", [-3.0, 0.0, 3.0])
def test_row_pullback_known_shifts_both_signs_and_zero(config, shift):
    drift_field, _, warping = _modules(config)
    height = 64
    image = _row_image(height, height)
    field = _field(drift_field, np.zeros(height), np.full(height, shift))
    warped = warping.warp_image(image, field)
    if shift == 0.0:
        assert np.array_equal(warped, image)
    elif shift > 0:
        assert np.array_equal(warped[: height - int(shift), :], image[int(shift) :, :])
    else:
        assert np.array_equal(warped[int(-shift) :, :], image[: height - int(-shift), :])


@pytest.mark.parametrize("shift", [-2.0, 2.0])
def test_column_pullback_constant_shifts(config, shift):
    drift_field, _, warping = _modules(config)
    height = 64
    image = _column_image(height, height)
    field = _field(drift_field, np.full(height, shift), np.zeros(height))
    warped = warping.warp_image(image, field)
    if shift > 0:
        assert np.array_equal(warped[:, : height - int(shift)], image[:, int(shift) :])
    else:
        assert np.array_equal(warped[:, int(-shift) :], image[:, : height - int(-shift)])


def test_smooth_variable_row_pullback(config):
    drift_field, _, warping = _modules(config)
    height = 64
    image = _row_image(height, height)
    dy = np.linspace(-2.0, 2.0, height)
    warped = warping.warp_image(image, _field(drift_field, np.zeros(height), dy))
    interior = np.arange(3, 61)
    expected = np.rint(interior + dy[interior]).astype(np.uint8)
    assert np.array_equal(warped[interior, 0], expected)


def test_non_invertible_row_map_is_rejected():
    with pytest.raises(ValueError):
        validate_strict_row_map(np.array([0.0, 0.0, -2.0, 0.0]), 4)


def test_hybrid_label_parsing_and_class_remapping(config, work_dir):
    _, labels, _ = _modules(config)
    hybrid = "0 0.5 0.5 0.2 0.3 0.4 0.35 0.6 0.35 0.6 0.65 0.4 0.65"
    obj = labels.parse_yolo_line(hybrid, "hybrid")
    assert obj.class_id == 0
    assert obj.polygon.shape == (4, 2)
    assert obj.polygon[0].tolist() == pytest.approx([0.4, 0.35])
    path = work_dir / "label.txt"
    labels.write_label_file(path, [obj], label_format="detect", class_map={0: 1, 1: 3, 2: 0, 3: 2})
    parts = path.read_text(encoding="utf-8").strip().split()
    assert len(parts) == 5
    assert parts[0] == "1"
    parsed = labels.read_label_file(path, num_classes=4, label_format="detect")
    assert parsed.errors == []
    assert parsed.objects[0].class_id == 1


def test_class_mapping_against_source_and_checkpoint(config):
    from heat_bends_detection.assets import verify_class_mapping

    mapping = verify_class_mapping(config, base_names=config.target_names)
    assert mapping["verified"] is True
    assert mapping["source_names_match"] is True
    assert mapping["target_names_match_base_checkpoint"] is True
    assert mapping["class_map"] == {"0": 1, "1": 3, "2": 0, "3": 2}
    assert mapping["class_map_matches_semantic_pairs"] is True


def test_clipping_padding_and_valid_area_tracked(final_run):
    manifest = json.loads((final_run / "paired_ab" / "manifest.json").read_text(encoding="utf-8"))
    diagnostics = manifest["condition_diagnostics"]
    assert diagnostics["clean"]["kept_objects"] == 128
    assert diagnostics["clean"]["dropped_objects"] == 0
    assert diagnostics["clean"]["clipped_objects"] == 0
    assert diagnostics["program_A"]["kept_objects"] == 120
    assert diagnostics["program_A"]["dropped_objects"] == 8
    assert diagnostics["program_A"]["clipped_objects"] == 8
    assert diagnostics["program_B"]["kept_objects"] == 128
    assert diagnostics["program_B"]["dropped_objects"] == 0
    assert diagnostics["program_B"]["clipped_objects"] == 8
    assert diagnostics["program_A"]["out_of_domain_sampling_fraction"] > 0
    assert diagnostics["program_B"]["out_of_domain_sampling_fraction"] > 0
    assert diagnostics["program_A"]["valid_sampling_fraction"] < 1.0
    assert diagnostics["program_B"]["valid_sampling_fraction"] < 1.0


def test_split_isolation_by_source_image_id(config, final_run):
    from heat_bends_detection import assets

    source = assets._simuscan_dataset_path(config)
    train_ids = sorted(path.stem for path in (source / "images" / "train").iterdir() if path.is_file())
    val_ids = sorted(path.stem for path in (source / "images" / "val").iterdir() if path.is_file())
    test_ids = sorted(path.stem for path in (source / "images" / "test").iterdir() if path.is_file())
    assert (len(train_ids), len(val_ids), len(test_ids)) == (56, 8, 16)
    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))

    paired = json.loads((final_run / "paired_ab" / "manifest.json").read_text(encoding="utf-8"))
    assert paired["source_image_ids"] == test_ids
    clean = json.loads(
        (final_run / "clean_control" / "dataset" / "manifest.json").read_text(encoding="utf-8")
    )
    assert clean["source_train_ids"] == train_ids
    assert clean["train_images"] == 168
    assert clean["clean_exposures_per_source_per_epoch"] == 3
    clean_train_ids = Counter(
        path.stem.split("__clean_")[0]
        for path in (final_run / "clean_control" / "dataset" / "images" / "train").glob("*.png")
    )
    assert set(clean_train_ids) == set(train_ids)
    assert all(count == 3 for count in clean_train_ids.values())
    assert not (set(clean_train_ids) & set(test_ids))

    from heat_bends_detection.training import _val_signature

    clean_val = final_run / "clean_control" / "dataset" / "images" / "val"
    clean_val_labels = final_run / "clean_control" / "dataset" / "labels" / "val"
    historical_val = config.existing_severity_dataset / "train_dataset" / "images" / "val"
    historical_val_labels = config.existing_severity_dataset / "train_dataset" / "labels" / "val"
    assert _val_signature(clean_val, clean_val_labels) == _val_signature(
        historical_val, historical_val_labels
    )
    assert clean["val_signature"] == _val_signature(clean_val, clean_val_labels)

    for condition in ("clean", "mild", "medium", "severe"):
        severity_dir = final_run / "severity" / f"test_drift_{condition}" if condition != "clean" else final_run / "severity" / "test_clean"
        ids = sorted(
            {path.stem.split("__")[0] for path in (severity_dir / "images" / "test").iterdir() if path.is_file()}
        )
        assert ids == test_ids


def test_row_schedule_time_alignment(final_run):
    with (final_run / "paired_ab" / "row_schedule.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 512
    relative_a = np.array([float(row["time_s_from_hold_onset_A"]) for row in rows])
    relative_b = np.array([float(row["time_s_from_hold_onset_B"]) for row in rows])
    abs_a = np.array([float(row["time_s_abs_A"]) for row in rows])
    abs_b = np.array([float(row["time_s_abs_B"]) for row in rows])
    assert np.allclose(relative_a, relative_b, atol=1e-9)
    assert np.allclose(abs_b - abs_a, 77.0, atol=1e-9)
    assert relative_a[0] >= 0.0
    assert relative_a[-1] <= 240.0
    assert np.all(np.diff(relative_a) > 0.0)


def test_segmentation_label_copies_match_detection_counts(final_run, config):
    _, labels, _ = _modules(config)
    manifest = json.loads((final_run / "paired_ab" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["segmentation_labels"]) >= {"clean", "program_A", "program_B"}
    expected = {"clean": 128, "program_A": 120, "program_B": 128}
    for condition, dirname in (
        ("clean", "test_clean"),
        ("program_A", "test_drift_program_A"),
        ("program_B", "test_drift_program_B"),
    ):
        seg_dir = final_run / "paired_ab" / dirname / "labels_seg" / "test"
        detect_dir = final_run / "paired_ab" / dirname / "labels" / "test"
        seg_files = sorted(seg_dir.glob("*.txt"))
        detect_files = sorted(detect_dir.glob("*.txt"))
        assert len(seg_files) == 16
        assert len(detect_files) == 16
        total = 0
        for seg_file, detect_file in zip(seg_files, detect_files):
            seg_result = labels.read_label_file(seg_file, num_classes=4, label_format="seg")
            detect_result = labels.read_label_file(detect_file, num_classes=4, label_format="detect")
            assert seg_result.errors == []
            assert len(seg_result.objects) == len(detect_result.objects)
            total += len(seg_result.objects)
        assert total == expected[condition]
        assert manifest["condition_diagnostics"][condition]["segmentation_label_files"] == 16


def test_zoom_crop_metadata_and_full_frame_backup(final_run):
    zoom = json.loads(
        (final_run / "figures" / "Figure5_zoom_metadata.json").read_text(encoding="utf-8")
    )
    assert zoom["source_image_id"] == "000040"
    assert zoom["crop_xyxy_px"] == [0, 40, 240, 340]
    assert zoom["crop_width_px"] == 240
    assert zoom["crop_height_px"] == 300
    assert zoom["n_fully_contained_clean_objects"] == 5
    assert zoom["used_for_metrics"] is False
    assert "independent" in zoom["rule"].lower() or "Model predictions are not used" in zoom["rule"]
    assert (final_run / "figures" / "Figure5_full.png").is_file()
    assert (final_run / "figures" / "Figure5_full.pdf").is_file()
    assert (final_run / "FIGURE5_FULL_CAPTION.md").is_file()


def test_display_source_rule(final_run, config):
    paired = json.loads((final_run / "paired_ab" / "manifest.json").read_text(encoding="utf-8"))
    assert paired["selected_display_source_id"] == "000040"
    assert paired["display_source_selection_rule"] == (
        "first_test_id_with_eight_objects_two_per_class_and_5pct_margin"
    )
    _, labels, _ = _modules(config)
    labels_dir = final_run / "paired_ab" / "test_clean" / "labels" / "test"
    objects = labels.read_label_file(
        labels_dir / "000040.txt", num_classes=4, label_format="detect"
    ).objects
    assert len(objects) == 8
    counts = Counter(obj.class_id for obj in objects)
    assert all(counts[class_id] == 2 for class_id in range(4))
    for obj in objects:
        bbox = labels.polygon_to_bbox(np.clip(obj.polygon, 0.0, 1.0))
        cx, cy, width, height = [float(value) for value in bbox]
        assert cx - width / 2.0 >= 0.05
        assert cy - height / 2.0 >= 0.05
        assert cx + width / 2.0 <= 0.95
        assert cy + height / 2.0 <= 0.95
