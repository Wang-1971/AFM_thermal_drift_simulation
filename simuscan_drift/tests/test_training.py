import importlib.util
from pathlib import Path

import pytest

from simuscan_drift.training import PRESETS, train_yolo


def test_presets():
    assert PRESETS["quick"]["epochs"] == 3
    assert PRESETS["quick"]["imgsz"] == 256
    assert PRESETS["quick"]["freeze"] == 10
    assert PRESETS["standard"]["epochs"] == 5
    assert PRESETS["standard"]["imgsz"] == 320


def test_train_requires_ultralytics(work_dir: Path):
    if importlib.util.find_spec("ultralytics") is not None:
        pytest.skip("ultralytics is installed")
    data_yaml = work_dir / "dataset.yaml"
    data_yaml.write_text("names: [a]\n", encoding="utf-8")
    weights = work_dir / "weights.pt"
    weights.write_bytes(b"")
    with pytest.raises(RuntimeError, match="ultralytics is required"):
        train_yolo(
            data_yaml=data_yaml,
            weights=weights,
            out_dir=work_dir / "out",
            epochs=1,
            imgsz=64,
            batch=1,
            freeze=0,
        )
