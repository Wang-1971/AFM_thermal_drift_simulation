import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from simuscan_drift.configuration import DriftConfig
from simuscan_drift.dataset_builder import build_dataset, read_dataset_names
from simuscan_drift.drift_bank import DriftBank, ProtocolTrajectory
from simuscan_drift.labels import YoloObject, read_label_file, write_label_file

NAMES = ["ellipse", "hexagon", "square", "triangle"]


def make_source(root, hybrid=False):
    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for index in range(2):
            image = Image.new("L", (64, 64), 0)
            draw = ImageDraw.Draw(image)
            draw.rectangle([20, 20, 40, 40], fill=255)
            image.save(image_dir / f"{split}_{index}.png")
            polygon = np.asarray([[20, 20], [40, 20], [40, 40], [20, 40]], dtype=float) / 64.0
            if hybrid:
                coords = " ".join(f"{value:.6f}" for value in polygon.reshape(-1))
                text = f"2 0.468750 0.468750 0.312500 0.312500 {coords}\n"
                (label_dir / f"{split}_{index}.txt").write_text(text, encoding="utf-8")
            else:
                write_label_file(label_dir / f"{split}_{index}.txt", [YoloObject(2, polygon)])
    (root / "dataset.yaml").write_text(yaml.safe_dump({"names": NAMES}), encoding="utf-8")


def make_bank():
    t = np.linspace(0.0, 20.0, 21)
    return DriftBank(
        {
            "test": ProtocolTrajectory(
                "test", t, 0.5 * t, 0.2 * np.sin(t), 0.0, 20.0
            )
        }
    )


def make_config():
    return DriftConfig(
        frame_time_s=5.0,
        fov_nm=64.0,
        variants_train=1,
        variants_val=1,
        variants_test=1,
        seed=7,
    )


def test_read_names(work_dir):
    path = work_dir / "dataset.yaml"
    path.write_text(yaml.safe_dump({"names": NAMES}), encoding="utf-8")
    assert read_dataset_names(path) == NAMES


def test_build_structure_and_counts(work_dir):
    source = work_dir / "source"
    make_source(source)
    out = work_dir / "out"
    result = build_dataset(
        source_dir=source, output_dir=out, bank=make_bank(), config=make_config()
    )
    assert (out / "train_dataset" / "dataset.yaml").is_file()
    assert len(list((out / "train_dataset" / "images" / "train").glob("*.png"))) == 4
    assert len(list((out / "train_dataset" / "images" / "val").glob("*.png"))) == 4
    assert len(list((out / "test_clean" / "images" / "test").glob("*.png"))) == 2
    assert len(list((out / "test_drift_medium" / "images" / "test").glob("*.png"))) == 2
    assert result.manifest["counts"]["test_clean"]["total"] == 2
    assert result.manifest["counts"]["test_drift_severe"]["total"] == 2
    for label_path in out.rglob("*.txt"):
        label_result = read_label_file(label_path)
        for obj in label_result.objects:
            assert np.all(obj.polygon >= 0.0)
            assert np.all(obj.polygon <= 1.0)


def test_build_is_deterministic(work_dir):
    source = work_dir / "source"
    make_source(source)
    out1 = work_dir / "out1"
    out2 = work_dir / "out2"
    build_dataset(source_dir=source, output_dir=out1, bank=make_bank(), config=make_config())
    build_dataset(source_dir=source, output_dir=out2, bank=make_bank(), config=make_config())
    for path in out1.rglob("*"):
        if not path.is_file():
            continue
        if path.name == "manifest.json" or path.name == "dataset.yaml":
            continue
        relative = path.relative_to(out1)
        assert path.read_bytes() == (out2 / relative).read_bytes()


def test_overwrite_guard(work_dir):
    source = work_dir / "source"
    make_source(source)
    out = work_dir / "out"
    build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config())
    with pytest.raises(FileExistsError):
        build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config())
    build_dataset(
        source_dir=source,
        output_dir=out,
        bank=make_bank(),
        config=make_config(),
        overwrite=True,
    )


def test_rejects_output_inside_source(work_dir):
    source = work_dir / "source"
    make_source(source)
    with pytest.raises(ValueError, match="nested"):
        build_dataset(
            source_dir=source,
            output_dir=source / "out",
            bank=make_bank(),
            config=make_config(),
        )


def test_detection_format_and_class_mapping(work_dir):
    source = work_dir / "source"
    make_source(source)
    config = make_config()
    config.label_format = "detect"
    config.class_map = {0: 1, 1: 3, 2: 0, 3: 2}
    config.target_names = ["rectangle", "circle", "triangle", "hexagon"]
    out = work_dir / "out_detect"
    build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=config)
    dataset_yaml = yaml.safe_load(
        (out / "train_dataset" / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert dataset_yaml["names"] == ["rectangle", "circle", "triangle", "hexagon"]
    for label_path in out.rglob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            assert len(parts) == 5
            assert parts[0] == "0"


def test_hybrid_source_labels(work_dir):
    source = work_dir / "source_hybrid"
    make_source(source, hybrid=True)
    config = make_config()
    config.source_label_format = "hybrid"
    config.label_format = "detect"
    config.class_map = {0: 1, 1: 3, 2: 0, 3: 2}
    config.target_names = ["rectangle", "circle", "triangle", "hexagon"]
    out = work_dir / "out_hybrid"
    build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=config)
    label_path = out / "train_dataset" / "labels" / "train" / "train_0.txt"
    parts = label_path.read_text(encoding="utf-8").split()
    assert len(parts) == 5
    assert parts[0] == "0"
    assert float(parts[1]) == pytest.approx(30.0 / 64.0, abs=1e-3)
    assert float(parts[2]) == pytest.approx(30.0 / 64.0, abs=1e-3)
    assert float(parts[3]) == pytest.approx(20.0 / 64.0, abs=1e-3)
    assert float(parts[4]) == pytest.approx(20.0 / 64.0, abs=1e-3)
