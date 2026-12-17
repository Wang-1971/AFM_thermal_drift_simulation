from pathlib import Path

from simuscan_drift.configuration import DriftConfig, load_config


def test_defaults():
    cfg = DriftConfig()
    assert cfg.frame_time_s == 240.0
    assert cfg.fov_nm == 1000.0
    assert cfg.variants_train == 2
    assert cfg.severity_levels["medium"] == 1.0


def test_load_overrides(work_dir: Path):
    path = work_dir / "cfg.yaml"
    path.write_text(
        "frame_time_s: 30.0\n"
        "variants_train: 1\n"
        "train_severity: [0.25, 0.75]\n"
        "severity_levels:\n  mild: 0.25\n  medium: 0.5\n  severe: 0.75\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.frame_time_s == 30.0
    assert cfg.variants_train == 1
    assert cfg.train_severity == (0.25, 0.75)
    assert cfg.severity_levels["severe"] == 0.75


def test_rejects_missing_medium_severity(work_dir: Path):
    path = work_dir / "cfg.yaml"
    path.write_text("severity_levels:\n  low: 0.1\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="medium"):
        load_config(path)


def test_detection_config(work_dir: Path):
    path = work_dir / "detect.yaml"
    path.write_text(
        "label_format: detect\n"
        "source_label_format: hybrid\n"
        "class_map:\n"
        "  0: 1\n"
        "  1: 3\n"
        "  2: 0\n"
        "  3: 2\n"
        "target_names:\n"
        "  - rectangle\n"
        "  - circle\n"
        "  - triangle\n"
        "  - hexagon\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.label_format == "detect"
    assert cfg.source_label_format == "hybrid"
    assert cfg.class_map == {0: 1, 1: 3, 2: 0, 3: 2}
    assert cfg.target_names == ["rectangle", "circle", "triangle", "hexagon"]


def test_invalid_label_format(work_dir: Path):
    path = work_dir / "bad.yaml"
    path.write_text("label_format: bbox\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="label_format"):
        load_config(path)
