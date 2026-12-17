import importlib.util
from pathlib import Path

import pytest

from simuscan_drift.evaluation import (
    discover_test_subsets,
    evaluate_weights,
    parse_weight_arguments,
)


def test_discover_test_subsets(work_dir: Path):
    for name in ("test_clean", "test_drift_medium", "test_drift_mild"):
        directory = work_dir / name
        directory.mkdir()
        (directory / "dataset.yaml").write_text("names: [a]\n", encoding="utf-8")
    (work_dir / "other").mkdir()
    subsets = discover_test_subsets(work_dir)
    assert [name for name, _ in subsets] == [
        "test_clean",
        "test_drift_medium",
        "test_drift_mild",
    ]


def test_discover_requires_a_test_set(work_dir: Path):
    with pytest.raises(FileNotFoundError):
        discover_test_subsets(work_dir)


def test_parse_weight_arguments():
    weights = parse_weight_arguments(["base=base.pt", "tuned.pt"])
    assert weights == {"base": Path("base.pt"), "tuned": Path("tuned.pt")}


def test_parse_weight_arguments_rejects_duplicates():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_weight_arguments(["base=one.pt", "base=two.pt"])


def test_parse_weight_arguments_rejects_empty():
    with pytest.raises(ValueError, match="At least one"):
        parse_weight_arguments([])


def test_evaluate_requires_ultralytics(work_dir: Path):
    if importlib.util.find_spec("ultralytics") is not None:
        pytest.skip("ultralytics is installed")
    with pytest.raises(RuntimeError, match="ultralytics is required"):
        evaluate_weights(work_dir, ["base=base.pt"], work_dir / "eval")
