import numpy as np
import pytest

from simuscan_drift.drift_field import DriftField
from simuscan_drift.labels import (
    LabelTransformStats,
    YoloObject,
    densify_polygon,
    parse_yolo_line,
    read_label_file,
    transform_labels,
    write_label_file,
)


def make_field(height, dx=0.0, dy=0.0):
    return DriftField(
        dx_px=np.full(height, float(dx)),
        dy_px=np.full(height, float(dy)),
        protocol="test",
        severity=1.0,
        rotation_deg=0,
        window_start_s=0.0,
    )


def test_parse_bbox_and_polygon():
    bbox = parse_yolo_line("2 0.5 0.5 0.25 0.125")
    assert bbox.class_id == 2
    assert bbox.polygon.shape == (4, 2)
    np.testing.assert_allclose(bbox.polygon[0], [0.375, 0.4375])

    polygon = parse_yolo_line("0 0.1 0.1 0.2 0.1 0.15 0.2")
    assert polygon.polygon.shape == (3, 2)


def test_identity_transform_preserves_square_bounds():
    square = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    objects = [YoloObject(2, square / 32.0)]
    transformed, stats = transform_labels(objects, make_field(32), 32, 32)
    assert len(transformed) == 1
    assert isinstance(stats, LabelTransformStats)
    assert stats.total == 1 and stats.kept == 1 and stats.dropped == 0
    out = transformed[0].polygon * np.array([32.0, 32.0])
    assert out[:, 0].min() == pytest.approx(10.0, abs=1e-6)
    assert out[:, 0].max() == pytest.approx(20.0, abs=1e-6)


def test_constant_shift_uses_inverse_mapping():
    square = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    objects = [YoloObject(2, square / 32.0)]
    transformed, _ = transform_labels(objects, make_field(32, dx=2.0), 32, 32)
    out = transformed[0].polygon * np.array([32.0, 32.0])
    assert out[:, 0].min() == pytest.approx(8.0, abs=1e-6)
    assert out[:, 0].max() == pytest.approx(18.0, abs=1e-6)

    transformed_y, _ = transform_labels(objects, make_field(32, dy=3.0), 32, 32)
    out_y = transformed_y[0].polygon * np.array([32.0, 32.0])
    assert out_y[:, 1].min() == pytest.approx(7.0, abs=1e-6)
    assert out_y[:, 1].max() == pytest.approx(17.0, abs=1e-6)


def test_clipping_and_dropping():
    clipped = np.array([[-5.0, 10.0], [5.0, 10.0], [5.0, 20.0], [-5.0, 20.0]])
    objects = [YoloObject(0, clipped / 32.0)]
    transformed, stats = transform_labels(objects, make_field(32), 32, 32)
    assert len(transformed) == 1
    assert stats.clipped == 1
    out = transformed[0].polygon * 32.0
    assert out[:, 0].min() >= 0.0
    assert out[:, 0].min() == pytest.approx(0.0)

    outside = np.array([[-20.0, 10.0], [-10.0, 10.0], [-10.0, 20.0], [-20.0, 20.0]])
    transformed, stats = transform_labels(
        [YoloObject(0, outside / 32.0)], make_field(32), 32, 32
    )
    assert len(transformed) == 0
    assert stats.dropped == 1


def test_read_write_roundtrip_and_invalid_lines(work_dir):
    path = work_dir / "labels.txt"
    path.write_text(
        "1 0.1 0.1 0.2 0.1 0.1 0.2\nnot-a-line\n0 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    result = read_label_file(path, num_classes=4)
    assert result.invalid_lines == 1
    assert len(result.objects) == 2
    output = work_dir / "out.txt"
    write_label_file(output, result.objects)
    reread = read_label_file(output, num_classes=4)
    assert len(reread.objects) == 2
    assert reread.objects[0].class_id == 1


def test_bbox_only_line_is_converted():
    obj = parse_yolo_line("3 0.5 0.5 0.2 0.2")
    assert obj.class_id == 3
    assert obj.polygon.shape == (4, 2)
    assert densify_polygon(obj.polygon * 100.0, 10.0).shape[0] >= 4


def test_detection_label_format_with_class_map(work_dir):
    square = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    objects = [YoloObject(2, square / 32.0)]
    path = work_dir / "detect.txt"
    write_label_file(path, objects, label_format="detect", class_map={2: 0})
    parts = path.read_text(encoding="utf-8").split()
    assert len(parts) == 5
    assert parts[0] == "0"
    assert float(parts[1]) == pytest.approx(15.0 / 32.0)
    assert float(parts[2]) == pytest.approx(15.0 / 32.0)
    assert float(parts[3]) == pytest.approx(10.0 / 32.0)
    assert float(parts[4]) == pytest.approx(10.0 / 32.0)


def test_detection_label_format_requires_class_mapping(work_dir):
    square = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    with pytest.raises(ValueError, match="mapping"):
        write_label_file(
            work_dir / "detect.txt",
            [YoloObject(2, square / 32.0)],
            label_format="detect",
            class_map={0: 1},
        )


def test_parse_hybrid_line_uses_only_polygon_part():
    line = "2 0.5 0.5 0.25 0.25 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6"
    obj = parse_yolo_line(line, label_format="hybrid")
    assert obj.class_id == 2
    assert obj.polygon.shape == (4, 2)
    np.testing.assert_allclose(obj.polygon[0], [0.4, 0.4])


def test_read_hybrid_label_file(work_dir):
    path = work_dir / "hybrid.txt"
    path.write_text(
        "2 0.5 0.5 0.25 0.25 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n",
        encoding="utf-8",
    )
    result = read_label_file(path, num_classes=4, label_format="hybrid")
    assert len(result.objects) == 1
    assert result.invalid_lines == 0
    assert result.objects[0].polygon.shape == (4, 2)
