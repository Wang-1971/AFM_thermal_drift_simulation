from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

WORK_ROOT = Path(__file__).resolve().parent / ".runs"


@pytest.fixture
def work_dir() -> Path:
    WORK_ROOT.mkdir(exist_ok=True)
    path = WORK_ROOT / uuid.uuid4().hex
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
