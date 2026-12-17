import subprocess
import sys
from pathlib import Path

from simuscan_drift.cli import build_parser, main


def test_module_help():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "simuscan_drift", "--help"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0
    assert "build-dataset" in completed.stdout
    assert "evaluate" in completed.stdout


def test_evaluate_accepts_multiple_weights_in_one_option():
    args = build_parser().parse_args(
        [
            "evaluate",
            "--data",
            "dataset",
            "--out",
            "eval",
            "--weights",
            "base=base.pt",
            "tuned=tuned.pt",
        ]
    )
    assert args.weights == ["base=base.pt", "tuned=tuned.pt"]


def test_missing_bank_prints_error(work_dir):
    result = main(
        [
            "build-dataset",
            "--source",
            str(work_dir / "source"),
            "--out",
            str(work_dir / "out"),
            "--bank",
            str(work_dir / "missing.npz"),
        ]
    )
    assert result == 2
