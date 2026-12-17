from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

from heat_bends_detection.config import load_bridge_config

RUN_ID = "run_20261217_heat_bends_detection"


@pytest.fixture(scope="session")
def config():
    resolved = load_bridge_config()
    if str(resolved.simuscan_drift_root) not in sys.path:
        sys.path.insert(0, str(resolved.simuscan_drift_root))
    return resolved


@pytest.fixture(scope="session")
def run_id():
    return RUN_ID


@pytest.fixture(scope="session")
def final_run(config, run_id):
    path = config.run_dir(run_id)
    if not path.is_dir():
        pytest.skip(f"Final validated run not present: {path}")
    return path


@pytest.fixture
def work_dir(request):
    base = Path(__file__).resolve().parent / ".runs"
    name = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in request.node.name
    )
    path = base / name
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None
