# SimuScan-Drift Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add thermal-drift augmentation and a CPU-friendly YOLO fine-tuning/evaluation workflow on top of SimuScan-AFMtools data and weights.

**Architecture:** A standalone `simuscan_drift` Python package reads a precomputed drift bank derived from `afm_thermal_digital_twin`, warps SimuScan YOLO-seg images row-by-row, transforms their polygon labels with the same inverse mapping, and writes clean/drift split-safe datasets. Thin adapters call Ultralytics for frozen-backbone CPU fine-tuning and validation; pure-Python reporting writes JSON/CSV/Markdown results. A Tkinter GUI is deferred to v2.

**Tech Stack:** Python 3.9+ (primary: `afm_drift` conda env), NumPy, SciPy, Pillow, PyYAML, pytest, Ultralytics/PyTorch (optional for data-side tests).

**No git repository:** This workspace is not a git repository. Commit steps are intentionally omitted; do not initialize git without the user's permission.

**Execution mode:** Inline execution in this session (the user asked to start implementation directly; no subagent skill is installed in this harness).

---

## File Structure

```text
simuscan_drift/
  README.md
  ATTRIBUTION.md
  requirements.txt
  requirements-dl.txt
  pytest.ini
  configs/default.yaml
  data/drift_bank.npz
  simuscan_drift/
    __init__.py
    __main__.py
    cli.py
    configuration.py
    drift_bank.py
    drift_field.py
    warping.py
    labels.py
    dataset_builder.py
    reporting.py
    evaluation.py
    training.py
    demo.py
  tests/
    test_configuration.py
    test_drift_bank.py
    test_drift_field.py
    test_warping.py
    test_labels.py
    test_dataset_builder.py
    test_reporting.py
    test_cli.py
  docs/superpowers/specs/2026-12-17-simuscan-drift-design.md
  docs/superpowers/plans/2026-12-17-simuscan-drift.md
```

Each module has one job:

| File | Responsibility |
|---|---|
| `configuration.py` | Typed drift/dataset config and YAML loading/validation |
| `drift_bank.py` | Store/load trajectories, sample per-row nm drift, build bank from twin |
| `drift_field.py` | Convert a sampled window to per-row pixel shifts, rotation, monotonic guard |
| `warping.py` | Bilinear image warp from a drift field |
| `labels.py` | Parse/transform/write YOLO-seg polygons, clipping and stats |
| `dataset_builder.py` | Build clean/drift train/val/test YOLO datasets and manifest |
| `reporting.py` | Turn evaluation payload into JSON/CSV/Markdown |
| `evaluation.py` | Ultralytics validation on clean/drift test sets |
| `training.py` | Ultralytics CPU fine-tune adapter and manifest |
| `demo.py` | Self-contained synthetic shapes demo and overlay visualization |
| `cli.py` | `python -m simuscan_drift` commands |

---

## Task 1: Skeleton, configuration, and dependencies

**Files:**
- Create: `simuscan_drift/requirements.txt`
- Create: `simuscan_drift/requirements-dl.txt`
- Create: `simuscan_drift/pytest.ini`
- Create: `simuscan_drift/configs/default.yaml`
- Create: `simuscan_drift/simuscan_drift/__init__.py`
- Create: `simuscan_drift/simuscan_drift/configuration.py`
- Create: `simuscan_drift/tests/test_configuration.py`

- [ ] **Step 1: Write the failing config test**

```python
from pathlib import Path

from simuscan_drift.configuration import DriftConfig, load_config


def test_defaults():
    cfg = DriftConfig()
    assert cfg.frame_time_s == 240.0
    assert cfg.fov_nm == 1000.0
    assert cfg.variants_train == 2
    assert cfg.severity_levels["medium"] == 1.0


def test_load_overrides(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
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


def test_rejects_missing_medium_severity(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
    path.write_text("severity_levels:\n  low: 0.1\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="medium"):
        load_config(path)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_configuration.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'simuscan_drift.configuration'`.

- [ ] **Step 3: Add the skeleton files**

`requirements.txt`:

```text
numpy>=1.26
scipy>=1.11
pillow>=10
PyYAML>=6
pytest>=8
```

`requirements-dl.txt`:

```text
ultralytics>=8.3,<9
```

`pytest.ini`:

```ini
[pytest]
testpaths = tests
pythonpath = .
addopts = -q
```

`configs/default.yaml`:

```yaml
frame_time_s: 240.0
fov_nm: 1000.0
rotate_multiples_of_90: true
train_severity: [0.5, 1.5]
severity_levels:
  mild: 0.5
  medium: 1.0
  severe: 1.5
max_edge_step_px: 2.0
min_polygon_area_px2: 1.0
variants_train: 2
variants_val: 1
variants_test: 1
seed: 2025
```

`simuscan_drift/__init__.py`:

```python
"""SimuScan-Drift: thermal-drift augmentation and CPU fine-tuning for AFM segmentation."""

__version__ = "0.1.0"
```

`simuscan_drift/__main__.py`:

```python
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

`simuscan_drift/configuration.py`:

```python
"""Typed configuration for drift augmentation and dataset generation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml


@dataclass
class DriftConfig:
    frame_time_s: float = 240.0
    fov_nm: float = 1000.0
    rotate_multiples_of_90: bool = True
    train_severity: Tuple[float, float] = (0.5, 1.5)
    severity_levels: Dict[str, float] = field(
        default_factory=lambda: {"mild": 0.5, "medium": 1.0, "severe": 1.5}
    )
    max_edge_step_px: float = 2.0
    min_polygon_area_px2: float = 1.0
    variants_train: int = 2
    variants_val: int = 1
    variants_test: int = 1
    seed: int = 2025

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _as_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def load_config(path: Optional[Union[str, Path]] = None) -> DriftConfig:
    config = DriftConfig()
    if path is None:
        return config
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config must be a mapping: {path}")

    if "frame_time_s" in raw:
        config.frame_time_s = _as_float(raw["frame_time_s"], "frame_time_s")
    if "fov_nm" in raw:
        config.fov_nm = _as_float(raw["fov_nm"], "fov_nm")
    if "rotate_multiples_of_90" in raw:
        value = raw["rotate_multiples_of_90"]
        if not isinstance(value, bool):
            raise ValueError("rotate_multiples_of_90 must be a boolean")
        config.rotate_multiples_of_90 = value
    if "train_severity" in raw:
        value = raw["train_severity"]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("train_severity must be [low, high]")
        config.train_severity = (
            _as_float(value[0], "train_severity[0]"),
            _as_float(value[1], "train_severity[1]"),
        )
    if "severity_levels" in raw:
        levels = raw["severity_levels"]
        if not isinstance(levels, Mapping) or not levels:
            raise ValueError("severity_levels must be a non-empty mapping")
        config.severity_levels = {
            str(name): _as_float(value, f"severity_levels[{name}]")
            for name, value in levels.items()
        }
    for key in ("max_edge_step_px", "min_polygon_area_px2"):
        if key in raw:
            setattr(config, key, _as_float(raw[key], key))
    for key in ("variants_train", "variants_val", "variants_test", "seed"):
        if key in raw:
            setattr(config, key, _as_int(raw[key], key))

    if config.frame_time_s <= 0:
        raise ValueError("frame_time_s must be positive")
    if config.fov_nm <= 0:
        raise ValueError("fov_nm must be positive")
    if config.max_edge_step_px <= 0:
        raise ValueError("max_edge_step_px must be positive")
    if config.min_polygon_area_px2 <= 0:
        raise ValueError("min_polygon_area_px2 must be positive")
    if config.variants_train < 0 or config.variants_val < 0 or config.variants_test < 1:
        raise ValueError("variants_train/variants_val must be >= 0 and variants_test >= 1")
    low, high = config.train_severity
    if low < 0 or high < low:
        raise ValueError("train_severity must satisfy 0 <= low <= high")
    if any(value < 0 for value in config.severity_levels.values()):
        raise ValueError("severity_levels values must be non-negative")
    if "medium" not in config.severity_levels:
        raise ValueError("severity_levels must contain 'medium'")
    return config
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_configuration.py -q`
Expected: PASS (3 passed).

---

## Task 2: Drift bank storage and sampling

**Files:**
- Create: `simuscan_drift/simuscan_drift/drift_bank.py`
- Create: `simuscan_drift/tests/test_drift_bank.py`

- [ ] **Step 1: Write the failing bank test**

```python
import numpy as np
import pytest

from simuscan_drift.drift_bank import (
    DriftBank,
    ProtocolTrajectory,
    load_bank,
    save_bank,
)


def make_bank():
    t = np.linspace(0.0, 10.0, 11)
    return DriftBank(
        {
            "test": ProtocolTrajectory(
                name="test",
                t_s=t,
                dx_nm=t.copy(),
                dy_nm=np.zeros_like(t),
                hold_start_s=0.0,
                hold_end_s=10.0,
            )
        }
    )


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / "bank.npz"
    save_bank(make_bank(), path)
    loaded = load_bank(path)
    assert loaded.names == ["test"]
    np.testing.assert_allclose(loaded.protocols["test"].dx_nm, make_bank().protocols["test"].dx_nm)
    assert loaded.protocols["test"].hold_end_s == 10.0


def test_sample_is_deterministic_and_starts_at_zero():
    bank = make_bank()
    dx1, dy1, name1, start1 = bank.sample_row_drift(np.random.default_rng(123), 4.0, 5)
    dx2, dy2, name2, start2 = bank.sample_row_drift(np.random.default_rng(123), 4.0, 5)
    np.testing.assert_allclose(dx1, dx2)
    np.testing.assert_allclose(dy1, dy2)
    assert name1 == name2 == "test"
    assert start1 == start2
    assert dx1.shape == (5,)
    assert dx1[0] == 0.0
    assert dy1[0] == 0.0


def test_rejects_window_longer_than_hold():
    with pytest.raises(ValueError, match="longer than"):
        make_bank().sample_row_drift(np.random.default_rng(0), 11.0, 5)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_drift_bank.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `drift_bank.py`**

```python
"""Thermal-drift trajectory bank, sampling, and generation from the twin."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class ProtocolTrajectory:
    name: str
    t_s: np.ndarray
    dx_nm: np.ndarray
    dy_nm: np.ndarray
    hold_start_s: float
    hold_end_s: float


@dataclass
class DriftBank:
    protocols: Dict[str, ProtocolTrajectory]

    @property
    def names(self) -> List[str]:
        return list(self.protocols.keys())

    def sample_row_drift(
        self,
        rng: np.random.Generator,
        frame_time_s: float,
        height: int,
    ) -> Tuple[np.ndarray, np.ndarray, str, float]:
        if not self.protocols:
            raise ValueError("Drift bank contains no protocols")
        if height < 2:
            raise ValueError("height must be at least 2")
        if frame_time_s <= 0:
            raise ValueError("frame_time_s must be positive")
        names = list(self.protocols.keys())
        name = names[int(rng.integers(0, len(names)))]
        protocol = self.protocols[name]
        hold_duration = protocol.hold_end_s - protocol.hold_start_s
        if frame_time_s > hold_duration + 1e-9:
            raise ValueError(
                f"frame_time_s ({frame_time_s}) is longer than the hold duration "
                f"of protocol {name!r} ({hold_duration})"
            )
        latest_start = protocol.hold_end_s - frame_time_s
        if latest_start <= protocol.hold_start_s:
            start = protocol.hold_start_s
        else:
            start = float(rng.uniform(protocol.hold_start_s, latest_start))
        times = np.linspace(start, start + frame_time_s, height)
        dx = np.interp(times, protocol.t_s, protocol.dx_nm)
        dy = np.interp(times, protocol.t_s, protocol.dy_nm)
        dx = dx - dx[0]
        dy = dy - dy[0]
        return dx, dy, name, float(start)


def _validate_protocol(protocol: ProtocolTrajectory) -> None:
    if not protocol.name:
        raise ValueError("Protocol name must be non-empty")
    count = protocol.t_s.shape[0]
    if count < 2:
        raise ValueError(f"Protocol {protocol.name!r} must have at least 2 time points")
    for label, array in (("t_s", protocol.t_s), ("dx_nm", protocol.dx_nm), ("dy_nm", protocol.dy_nm)):
        if array.ndim != 1 or array.shape[0] != count:
            raise ValueError(f"{protocol.name}.{label} must be a 1-D array of length {count}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{protocol.name}.{label} contains non-finite values")
    if np.any(np.diff(protocol.t_s) <= 0):
        raise ValueError(f"{protocol.name}.t_s must be strictly increasing")
    if protocol.hold_end_s <= protocol.hold_start_s:
        raise ValueError(f"{protocol.name} hold interval is empty")


def bank_from_protocols(protocols: Sequence[ProtocolTrajectory]) -> DriftBank:
    result = {}
    for protocol in protocols:
        _validate_protocol(protocol)
        if protocol.name in result:
            raise ValueError(f"Duplicate protocol name: {protocol.name!r}")
        result[protocol.name] = protocol
    if not result:
        raise ValueError("At least one protocol is required")
    return DriftBank(result)


def save_bank(bank: DriftBank, path: Path) -> None:
    if not bank.protocols:
        raise ValueError("Cannot save an empty drift bank")
    arrays = {}
    for name, protocol in bank.protocols.items():
        _validate_protocol(protocol)
        arrays[f"{name}__t_s"] = np.asarray(protocol.t_s, dtype=float)
        arrays[f"{name}__dx_nm"] = np.asarray(protocol.dx_nm, dtype=float)
        arrays[f"{name}__dy_nm"] = np.asarray(protocol.dy_nm, dtype=float)
        arrays[f"{name}__hold_start_s"] = np.asarray(protocol.hold_start_s, dtype=float)
        arrays[f"{name}__hold_end_s"] = np.asarray(protocol.hold_end_s, dtype=float)
    arrays["protocol_names"] = np.asarray(bank.names, dtype=str)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_bank(path: Path) -> DriftBank:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Drift bank not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "protocol_names" not in data:
            raise ValueError(f"{path} is not a valid drift bank (missing protocol_names)")
        names = [str(name) for name in np.atleast_1d(data["protocol_names"]).tolist()]
        protocols = {}
        for name in names:
            required = [
                f"{name}__t_s",
                f"{name}__dx_nm",
                f"{name}__dy_nm",
                f"{name}__hold_start_s",
                f"{name}__hold_end_s",
            ]
            missing = [key for key in required if key not in data]
            if missing:
                raise ValueError(f"Drift bank {path} is missing keys for {name!r}: {missing}")
            protocol = ProtocolTrajectory(
                name=name,
                t_s=np.asarray(data[f"{name}__t_s"], dtype=float),
                dx_nm=np.asarray(data[f"{name}__dx_nm"], dtype=float),
                dy_nm=np.asarray(data[f"{name}__dy_nm"], dtype=float),
                hold_start_s=float(data[f"{name}__hold_start_s"]),
                hold_end_s=float(data[f"{name}__hold_end_s"]),
            )
            _validate_protocol(protocol)
            protocols[name] = protocol
    if not protocols:
        raise ValueError(f"Drift bank {path} contains no protocols")
    return DriftBank(protocols)


def build_bank_from_twin(
    twin_root: Path,
    output_path: Path,
    protocol_names: Sequence[str] = ("fast_heating", "slow_heating"),
) -> DriftBank:
    twin_root = Path(twin_root).resolve()
    config_dir = twin_root / "configs"
    if not config_dir.is_dir():
        raise FileNotFoundError(f"afm_thermal_digital_twin config directory not found: {config_dir}")
    sys.path.insert(0, str(twin_root))
    try:
        from src.configuration import load_instrument_configs, load_temperature_program
        from src.drift_model import compute_drift
        from src.thermal_model import simulate_thermal
    except Exception as exc:
        raise RuntimeError(f"Could not import the thermal digital twin from {twin_root}: {exc}") from exc

    instrument = load_instrument_configs(config_dir / "instrument.yaml")
    trajectories = []
    for name in protocol_names:
        program_path = config_dir / f"{name}.yaml"
        if not program_path.is_file():
            raise FileNotFoundError(f"Protocol config not found: {program_path}")
        program = load_temperature_program(program_path)
        thermal = simulate_thermal(program, instrument.thermal, output_times_s=program.time_grid())
        drift = compute_drift(thermal, instrument.thermo_mechanical)
        hold_start = float(program.phase_start_time("holding"))
        hold_end = hold_start + float(program.holding_duration_s)
        mask = (drift.time_s >= hold_start - 1e-9) & (drift.time_s <= hold_end + 1e-9)
        if int(mask.sum()) < 2:
            raise ValueError(f"Protocol {name!r} does not contain a usable hold interval")
        trajectories.append(
            ProtocolTrajectory(
                name=name,
                t_s=np.asarray(drift.time_s[mask], dtype=float),
                dx_nm=np.asarray(drift.x_nm[mask], dtype=float),
                dy_nm=np.asarray(drift.y_nm[mask], dtype=float),
                hold_start_s=hold_start,
                hold_end_s=hold_end,
            )
        )
    bank = bank_from_protocols(trajectories)
    save_bank(bank, output_path)
    return bank
```

- [ ] **Step 4: Run the bank test to verify it passes**

Run: `pytest tests/test_drift_bank.py -q`
Expected: PASS (3 passed).

---

## Task 3: Per-row pixel drift field

**Files:**
- Create: `simuscan_drift/simuscan_drift/drift_field.py`
- Create: `simuscan_drift/tests/test_drift_field.py`

- [ ] **Step 1: Write the failing field test**

```python
import numpy as np
import pytest

from simuscan_drift.configuration import DriftConfig
from simuscan_drift.drift_bank import DriftBank, ProtocolTrajectory
from simuscan_drift.drift_field import build_drift_field


def bank_from(dx_nm, dy_nm, hold=4.0):
    n = len(dx_nm)
    t = np.linspace(0.0, hold, n)
    return DriftBank({"test": ProtocolTrajectory("test", t, np.asarray(dx_nm, float), np.asarray(dy_nm, float), 0.0, hold)})


def test_scale_severity_and_rotation():
    n = 5
    dx = np.linspace(0.0, 40.0, n)
    dy = np.zeros(n)
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=100.0, rotate_multiples_of_90=False)
    field = build_drift_field(bank_from(dx, dy), np.random.default_rng(0), cfg, height=n, width=100, severity=1.0, rotation_deg=0)
    np.testing.assert_allclose(field.dx_px, dx - dx[0])
    np.testing.assert_allclose(field.dy_px, 0.0)

    rotated = build_drift_field(bank_from(dx, dy), np.random.default_rng(0), cfg, height=n, width=100, severity=1.0, rotation_deg=90)
    np.testing.assert_allclose(rotated.dx_px, 0.0)
    np.testing.assert_allclose(rotated.dy_px, dx - dx[0])

    doubled = build_drift_field(bank_from(dx, dy), np.random.default_rng(0), cfg, height=n, width=100, severity=2.0, rotation_deg=0)
    np.testing.assert_allclose(doubled.dx_px, 2.0 * field.dx_px)


def test_monotonic_y_guard():
    n = 5
    dy = -2.0 * np.arange(n)
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=10.0, rotate_multiples_of_90=False)
    field = build_drift_field(bank_from(np.zeros(n), dy), np.random.default_rng(0), cfg, height=n, width=10, severity=1.0, rotation_deg=0)
    y_in = np.arange(n) + field.dy_px
    assert np.all(np.diff(y_in) > 0)


def test_rejects_bad_rotation():
    cfg = DriftConfig(frame_time_s=4.0, fov_nm=10.0)
    with pytest.raises(ValueError, match="rotation"):
        build_drift_field(bank_from(np.zeros(5), np.zeros(5)), np.random.default_rng(0), cfg, height=5, width=10, severity=1.0, rotation_deg=45)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_drift_field.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `drift_field.py`**

```python
"""Build a per-scan-row drift field in pixel coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .configuration import DriftConfig
from .drift_bank import DriftBank


@dataclass(frozen=True)
class DriftField:
    dx_px: np.ndarray
    dy_px: np.ndarray
    protocol: str
    severity: float
    rotation_deg: int
    window_start_s: float

    @property
    def height(self) -> int:
        return int(self.dx_px.shape[0])


def _rotate(dx: np.ndarray, dy: np.ndarray, rotation_deg: int) -> Tuple[np.ndarray, np.ndarray]:
    if rotation_deg == 0:
        return dx, dy
    if rotation_deg == 90:
        return -dy, dx
    if rotation_deg == 180:
        return -dx, -dy
    if rotation_deg == 270:
        return dy, -dx
    raise ValueError("rotation_deg must be one of 0, 90, 180, 270")


def build_drift_field(
    bank: DriftBank,
    rng: np.random.Generator,
    config: DriftConfig,
    height: int,
    width: int,
    severity: Optional[float] = None,
    rotation_deg: Optional[int] = None,
) -> DriftField:
    height = int(height)
    width = int(width)
    if height < 2 or width < 2:
        raise ValueError("Image height and width must be at least 2 pixels")
    if severity is None:
        low, high = config.train_severity
        severity = float(rng.uniform(low, high))
    severity = float(severity)
    if not np.isfinite(severity) or severity < 0:
        raise ValueError("severity must be a finite non-negative number")
    if rotation_deg is None:
        if config.rotate_multiples_of_90:
            rotation_deg = int(rng.choice([0, 90, 180, 270]))
        else:
            rotation_deg = 0
    if rotation_deg not in (0, 90, 180, 270):
        raise ValueError("rotation_deg must be one of 0, 90, 180, 270")

    dx_nm, dy_nm, protocol, start = bank.sample_row_drift(rng, config.frame_time_s, height)
    dx_rot, dy_rot = _rotate(dx_nm, dy_nm, rotation_deg)
    px_per_nm = float(width) / float(config.fov_nm)
    dx_px = np.asarray(dx_rot, dtype=float) * severity * px_per_nm
    dy_px = np.asarray(dy_rot, dtype=float) * severity * px_per_nm

    y_out = np.arange(height, dtype=float)
    y_in = y_out + dy_px
    if np.any(np.diff(y_in) <= 0.0):
        y_in = np.maximum.accumulate(y_in)
        y_in = y_in + np.arange(height, dtype=float) * 1e-6
        dy_px = y_in - y_out
    return DriftField(
        dx_px=dx_px,
        dy_px=dy_px,
        protocol=protocol,
        severity=severity,
        rotation_deg=rotation_deg,
        window_start_s=float(start),
    )
```

- [ ] **Step 4: Run the field test to verify it passes**

Run: `pytest tests/test_drift_field.py -q`
Expected: PASS (3 passed).

---

## Task 4: Image warping

**Files:**
- Create: `simuscan_drift/simuscan_drift/warping.py`
- Create: `simuscan_drift/tests/test_warping.py`

- [ ] **Step 1: Write the failing warp test**

```python
import numpy as np
import pytest

from simuscan_drift.drift_field import DriftField
from simuscan_drift.warping import warp_image


def make_field(height, dx=0.0, dy=0.0):
    return DriftField(
        dx_px=np.full(height, float(dx)),
        dy_px=np.full(height, float(dy)),
        protocol="test",
        severity=1.0,
        rotation_deg=0,
        window_start_s=0.0,
    )


def test_identity_is_exact():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    np.testing.assert_array_equal(warp_image(image, make_field(8)), image)


def test_x_shift_moves_content_left():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[10, 10] = 255
    out = warp_image(image, make_field(20, dx=3.0))
    assert out[10, 7] == 255
    assert out[10, 10] == 0


def test_y_shift_moves_content_up():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[10, 10] = 255
    out = warp_image(image, make_field(20, dy=2.0))
    assert out[8, 10] == 255


def test_rgb_and_dtype_guard():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[4, 4] = [10, 20, 30]
    out = warp_image(image, make_field(8))
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    with pytest.raises(ValueError, match="uint8"):
        warp_image(image.astype(np.float32), make_field(8))
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_warping.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `warping.py`**

```python
"""Warp AFM images with a per-row drift field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .drift_field import DriftField


def warp_image(image: np.ndarray, field: DriftField) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError("warp_image expects an 8-bit uint8 image")
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2-D grayscale or 3-D color")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("color image must have 3 or 4 channels")
    height, width = image.shape[:2]
    if height != field.height:
        raise ValueError("field height does not match image height")

    grid_y, grid_x = np.mgrid[0:height, 0:width]
    x_in = grid_x.astype(np.float64) + field.dx_px[:, None]
    y_in = grid_y.astype(np.float64) + field.dy_px[:, None]
    coordinates = np.stack([y_in, x_in], axis=0)

    if image.ndim == 2:
        warped = ndimage.map_coordinates(
            image.astype(np.float32), coordinates, order=1, mode="nearest", prefilter=False
        )
        return np.clip(np.rint(warped), 0, 255).astype(np.uint8)

    channels = []
    for channel in range(image.shape[2]):
        warped = ndimage.map_coordinates(
            image[..., channel].astype(np.float32),
            coordinates,
            order=1,
            mode="nearest",
            prefilter=False,
        )
        channels.append(np.clip(np.rint(warped), 0, 255).astype(np.uint8))
    return np.stack(channels, axis=2)
```

- [ ] **Step 4: Run the warp test to verify it passes**

Run: `pytest tests/test_warping.py -q`
Expected: PASS (4 passed).

---

## Task 5: YOLO-seg label parsing and transformation

**Files:**
- Create: `simuscan_drift/simuscan_drift/labels.py`
- Create: `simuscan_drift/tests/test_labels.py`

- [ ] **Step 1: Write the failing label test**

```python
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


def test_identity_transform_preserves_square_area():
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
    transformed, stats = transform_labels([YoloObject(0, outside / 32.0)], make_field(32), 32, 32)
    assert len(transformed) == 0
    assert stats.dropped == 1


def test_read_write_roundtrip_and_invalid_lines(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("1 0.1 0.1 0.2 0.1 0.1 0.2\nnot-a-line\n0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    result = read_label_file(path, num_classes=4)
    assert result.invalid_lines == 1
    assert len(result.objects) == 2
    output = tmp_path / "out.txt"
    write_label_file(output, result.objects)
    reread = read_label_file(output, num_classes=4)
    assert len(reread.objects) == 2
    assert reread.objects[0].class_id == 1


def test_bbox_only_line_is_converted():
    obj = parse_yolo_line("3 0.5 0.5 0.2 0.2")
    assert obj.class_id == 3
    assert obj.polygon.shape == (4, 2)
    assert densify_polygon(obj.polygon * 100.0, 10.0).shape[0] >= 4
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_labels.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `labels.py`**

```python
"""YOLO-seg label parsing, polygon transformation, clipping, and writing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .drift_field import DriftField


@dataclass
class YoloObject:
    class_id: int
    polygon: np.ndarray


@dataclass
class LabelReadResult:
    objects: List[YoloObject]
    errors: List[str]
    invalid_lines: int
    missing_file: bool = False


@dataclass
class LabelTransformStats:
    total: int = 0
    kept: int = 0
    dropped: int = 0
    clipped: int = 0


def parse_yolo_line(line: str) -> YoloObject:
    parts = line.split()
    if len(parts) < 5:
        raise ValueError("label line must contain a class and at least 4 coordinates")
    try:
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError("class id must be an integer") from exc
    try:
        values = np.asarray([float(part) for part in parts[1:]], dtype=float)
    except ValueError as exc:
        raise ValueError("coordinates must be numeric") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("coordinates must be finite")
    if class_id < 0:
        raise ValueError("class id must be non-negative")
    if values.size == 4:
        cx, cy, w, h = values
        if w <= 0 or h <= 0:
            raise ValueError("box width and height must be positive")
        polygon = np.asarray(
            [
                [cx - w / 2.0, cy - h / 2.0],
                [cx + w / 2.0, cy - h / 2.0],
                [cx + w / 2.0, cy + h / 2.0],
                [cx - w / 2.0, cy + h / 2.0],
            ],
            dtype=float,
        )
    else:
        if values.size % 2 != 0 or values.size < 6:
            raise ValueError("segmentation polygon must have at least 3 points")
        polygon = values.reshape(-1, 2)
    return YoloObject(class_id=class_id, polygon=polygon)


def read_label_file(path: Path, num_classes: Optional[int] = None) -> LabelReadResult:
    path = Path(path)
    if not path.is_file():
        return LabelReadResult(objects=[], errors=[], invalid_lines=0, missing_file=True)
    objects = []
    errors = []
    invalid = 0
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = parse_yolo_line(line)
        except ValueError as exc:
            errors.append(f"{path}:{line_number}: {exc}")
            invalid += 1
            continue
        if num_classes is not None and obj.class_id >= num_classes:
            errors.append(
                f"{path}:{line_number}: class id {obj.class_id} is outside 0..{num_classes - 1}"
            )
            invalid += 1
            continue
        objects.append(obj)
    return LabelReadResult(objects=objects, errors=errors, invalid_lines=invalid)


def write_label_file(path: Path, objects: Sequence[YoloObject]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for obj in objects:
        polygon = np.asarray(obj.polygon, dtype=float)
        if polygon.ndim != 2 or polygon.shape[1] != 2:
            raise ValueError("object polygon must have shape (N, 2)")
        coordinates = np.clip(polygon, 0.0, 1.0).reshape(-1)
        coordinate_text = " ".join(f"{value:.6f}" for value in coordinates)
        lines.append(f"{int(obj.class_id)} {coordinate_text}".strip())
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def densify_polygon(polygon: np.ndarray, max_step_px: float) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 2:
        raise ValueError("polygon must have shape (N, 2) with N >= 2")
    if max_step_px <= 0:
        raise ValueError("max_step_px must be positive")
    points = []
    count = polygon.shape[0]
    for index in range(count):
        start = polygon[index]
        end = polygon[(index + 1) % count]
        length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        segments = max(1, int(np.ceil(length / max_step_px)))
        for step in range(segments):
            fraction = step / segments
            points.append(start + fraction * (end - start))
    if not points:
        return polygon.copy()
    return np.asarray(points, dtype=float)


def _deduplicate_points(points: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    if points.size == 0:
        return points.reshape(0, 2)
    keep = [0]
    for index in range(1, len(points)):
        distance = np.hypot(
            points[index, 0] - points[keep[-1], 0],
            points[index, 1] - points[keep[-1], 1],
        )
        if distance > tolerance:
            keep.append(index)
    if len(keep) > 1:
        closing = np.hypot(
            points[keep[0], 0] - points[keep[-1], 0],
            points[keep[0], 1] - points[keep[-1], 1],
        )
        if closing <= tolerance:
            keep.pop()
    return points[keep]


def _clip_edge(points: np.ndarray, inside, intersect) -> np.ndarray:
    if points.size == 0:
        return points
    result = []
    previous = points[-1]
    previous_inside = inside(previous)
    for current in points:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                result.append(intersect(previous, current))
            result.append(current)
        elif previous_inside:
            result.append(intersect(previous, current))
        previous = current
        previous_inside = current_inside
    if not result:
        return np.empty((0, 2), dtype=float)
    return np.asarray(result, dtype=float)


def _intersect_x(first: np.ndarray, second: np.ndarray, value: float) -> np.ndarray:
    denominator = second[0] - first[0]
    if denominator == 0:
        return np.asarray([value, first[1]], dtype=float)
    fraction = (value - first[0]) / denominator
    return np.asarray([value, first[1] + fraction * (second[1] - first[1])], dtype=float)


def _intersect_y(first: np.ndarray, second: np.ndarray, value: float) -> np.ndarray:
    denominator = second[1] - first[1]
    if denominator == 0:
        return np.asarray([first[0], value], dtype=float)
    fraction = (value - first[1]) / denominator
    return np.asarray([first[0] + fraction * (second[0] - first[0]), value], dtype=float)


def clip_polygon_to_rect(polygon: np.ndarray, width: float, height: float) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("polygon must have shape (N, 2)")
    tolerance = 1e-9
    edges = (
        (lambda point: point[0] >= -tolerance, lambda first, second: _intersect_x(first, second, 0.0)),
        (lambda point: point[0] <= width + tolerance, lambda first, second: _intersect_x(first, second, float(width))),
        (lambda point: point[1] >= -tolerance, lambda first, second: _intersect_y(first, second, 0.0)),
        (lambda point: point[1] <= height + tolerance, lambda first, second: _intersect_y(first, second, float(height))),
    )
    for inside, intersect in edges:
        points = _clip_edge(points, inside, intersect)
        if points.size == 0:
            return np.empty((0, 2), dtype=float)
    return _deduplicate_points(points)


def polygon_area(polygon: np.ndarray) -> float:
    polygon = np.asarray(polygon, dtype=float)
    if polygon.shape[0] < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2.0)


def map_points_to_output(points: np.ndarray, field: DriftField, height: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if field.height != height:
        raise ValueError("field height does not match image height")
    y_out_grid = np.arange(height, dtype=float)
    y_in_of_out = y_out_grid + field.dy_px
    y_out = np.interp(points[:, 1], y_in_of_out, y_out_grid)
    dx_at_y = np.interp(y_out, y_out_grid, field.dx_px)
    x_out = points[:, 0] - dx_at_y
    return np.column_stack([x_out, y_out])


def transform_polygon(
    polygon_px: np.ndarray,
    field: DriftField,
    width: int,
    height: int,
    *,
    max_edge_step_px: float = 2.0,
    min_polygon_area_px2: float = 1.0,
) -> Tuple[Optional[np.ndarray], bool]:
    polygon = np.asarray(polygon_px, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        return None, False
    dense = densify_polygon(polygon, max_edge_step_px)
    if dense.shape[0] < 3:
        return None, False
    mapped = map_points_to_output(dense, field, height)
    tolerance = 1e-9
    was_clipped = bool(
        np.any(
            (mapped[:, 0] < -tolerance)
            | (mapped[:, 0] > width + tolerance)
            | (mapped[:, 1] < -tolerance)
            | (mapped[:, 1] > height + tolerance)
        )
    )
    clipped = clip_polygon_to_rect(mapped, width, height)
    if clipped.shape[0] < 3:
        return None, was_clipped
    if polygon_area(clipped) < min_polygon_area_px2:
        return None, was_clipped
    return clipped, was_clipped


def transform_labels(
    objects: Sequence[YoloObject],
    field: DriftField,
    width: int,
    height: int,
    *,
    max_edge_step_px: float = 2.0,
    min_polygon_area_px2: float = 1.0,
) -> Tuple[List[YoloObject], LabelTransformStats]:
    if field.height != height:
        raise ValueError("field height does not match image height")
    stats = LabelTransformStats(total=len(objects))
    output = []
    for obj in objects:
        polygon_px = np.asarray(obj.polygon, dtype=float) * np.asarray([width, height], dtype=float)
        transformed, was_clipped = transform_polygon(
            polygon_px,
            field,
            width,
            height,
            max_edge_step_px=max_edge_step_px,
            min_polygon_area_px2=min_polygon_area_px2,
        )
        if transformed is None:
            stats.dropped += 1
            continue
        stats.kept += 1
        if was_clipped:
            stats.clipped += 1
        normalized = np.clip(transformed / np.asarray([width, height], dtype=float), 0.0, 1.0)
        output.append(YoloObject(class_id=obj.class_id, polygon=normalized))
    return output, stats
```

- [ ] **Step 4: Run the label test to verify it passes**

Run: `pytest tests/test_labels.py -q`
Expected: PASS (6 passed).

---

## Task 6: Dataset builder

**Files:**
- Create: `simuscan_drift/simuscan_drift/dataset_builder.py`
- Create: `simuscan_drift/tests/test_dataset_builder.py`

- [ ] **Step 1: Write the failing builder test**

```python
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from simuscan_drift.configuration import DriftConfig
from simuscan_drift.dataset_builder import build_dataset, read_dataset_names
from simuscan_drift.drift_bank import DriftBank, ProtocolTrajectory
from simuscan_drift.labels import YoloObject, read_label_file, write_label_file

NAMES = ["ellipse", "hexagon", "square", "triangle"]


def make_source(root: Path):
    names = ["ellipse", "hexagon", "square", "triangle"]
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
            write_label_file(label_dir / f"{split}_{index}.txt", [YoloObject(2, polygon)])
    (root / "dataset.yaml").write_text(yaml.safe_dump({"names": names}), encoding="utf-8")


def make_bank():
    t = np.linspace(0.0, 20.0, 21)
    return DriftBank({"test": ProtocolTrajectory("test", t, 0.5 * t, 0.2 * np.sin(t), 0.0, 20.0)})


def make_config():
    return DriftConfig(
        frame_time_s=5.0,
        fov_nm=64.0,
        variants_train=1,
        variants_val=1,
        variants_test=1,
        seed=7,
    )


def test_read_names():
    root = Path(__file__).parent / "_names_fixture"
    root.mkdir(exist_ok=True)
    (root / "dataset.yaml").write_text(yaml.safe_dump({"names": NAMES}), encoding="utf-8")
    assert read_dataset_names(root / "dataset.yaml") == NAMES


def test_build_structure_and_counts(tmp_path):
    source = tmp_path / "source"
    make_source(source)
    out = tmp_path / "out"
    result = build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config())
    assert (out / "train_dataset" / "dataset.yaml").is_file()
    assert len(list((out / "train_dataset" / "images" / "train").glob("*.png"))) == 4
    assert len(list((out / "train_dataset" / "images" / "val").glob("*.png"))) == 4
    assert len(list((out / "test_clean" / "images" / "test").glob("*.png"))) == 2
    assert len(list((out / "test_drift_medium" / "images" / "test").glob("*.png"))) == 2
    assert result.manifest["counts"]["test_clean"]["total"] == 2
    for split in ("train", "test_drift_medium"):
        for label_path in (out / split).rglob("*.txt"):
            result = read_label_file(label_path)
            for obj in result.objects:
                assert np.all(obj.polygon >= 0.0)
                assert np.all(obj.polygon <= 1.0)


def test_build_is_deterministic(tmp_path):
    source = tmp_path / "source"
    make_source(source)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    build_dataset(source_dir=source, output_dir=out1, bank=make_bank(), config=make_config())
    build_dataset(source_dir=source, output_dir=out2, bank=make_bank(), config=make_config())
    for path in out1.rglob("*"):
        if path.is_file() and path.name != "manifest.json":
            relative = path.relative_to(out1)
            assert path.read_bytes() == (out2 / relative).read_bytes()


def test_overwrite_guard(tmp_path):
    source = tmp_path / "source"
    make_source(source)
    out = tmp_path / "out"
    build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config())
    with pytest.raises(FileExistsError):
        build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config())
    build_dataset(source_dir=source, output_dir=out, bank=make_bank(), config=make_config(), overwrite=True)


def test_rejects_output_inside_source(tmp_path):
    source = tmp_path / "source"
    make_source(source)
    with pytest.raises(ValueError, match="nested"):
        build_dataset(source_dir=source, output_dir=source / "out", bank=make_bank(), config=make_config())
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_dataset_builder.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `dataset_builder.py`**

Use the implementation from Task 6 in the working tree (the complete file is written during execution). Key contract:

- `build_dataset(*, source_dir, output_dir, bank, config, bank_path=None, overwrite=False) -> DatasetBuildResult`
- Outputs `train_dataset`, `test_clean`, and `test_drift_<severity>` folders.
- Copies/sanitizes source labels; drift polygons transformed with `transform_labels`.
- Deterministic RNG via `blake2b(seed|split|stem|variant)`.
- Writes `manifest.json` last.
- Rejects non-empty output without `overwrite`; rejects nested source/output.

- [ ] **Step 4: Run the builder test to verify it passes**

Run: `pytest tests/test_dataset_builder.py -q`
Expected: PASS.

---

## Task 7: Reporting and evaluation adapters

**Files:**
- Create: `simuscan_drift/simuscan_drift/reporting.py`
- Create: `simuscan_drift/simuscan_drift/evaluation.py`
- Create: `simuscan_drift/tests/test_reporting.py`

- [ ] **Step 1: Write the failing reporting test**

```python
import json

from simuscan_drift.reporting import write_reports


def test_write_reports(tmp_path):
    payload = {
        "generated_at": "2026-12-17T00:00:00+00:00",
        "data_dir": "dataset",
        "imgsz": 256,
        "device": "cpu",
        "weights": {
            "base": {
                "path": "base.pt",
                "subsets": {
                    "test_clean": {"metrics": {"metrics/mAP50-95(M)": 0.5}},
                    "test_drift_medium": {"metrics": {"metrics/mAP50-95(M)": 0.3}},
                },
            },
            "tuned": {
                "path": "tuned.pt",
                "subsets": {
                    "test_clean": {"metrics": {"metrics/mAP50-95(M)": 0.52}},
                    "test_drift_medium": {"metrics": {"metrics/mAP50-95(M)": 0.41}},
                },
            },
        },
    }
    paths = write_reports(payload, tmp_path)
    assert paths["json"].is_file()
    assert paths["csv"].is_file()
    assert paths["markdown"].is_file()
    report = paths["markdown"].read_text(encoding="utf-8")
    assert "base" in report and "tuned" in report
    assert "0.4100" in report
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["weights"]["tuned"]["subsets"]["test_drift_medium"]["metrics"]["metrics/mAP50-95(M)"] == 0.41
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_reporting.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `reporting.py` and `evaluation.py`**

`reporting.py` must expose:

```python
METRIC_COLUMNS = (
    ("mAP50-95 (B)", "metrics/mAP50-95(B)"),
    ("mAP50-95 (M)", "metrics/mAP50-95(M)"),
    ("mAP50 (B)", "metrics/mAP50(B)"),
    ("mAP50 (M)", "metrics/mAP50(M)"),
    ("Precision (M)", "metrics/precision(M)"),
    ("Recall (M)", "metrics/recall(M)"),
)

def build_rows(payload): ...
def write_reports(payload, out_dir): ...
```

`evaluation.py` must expose:

```python
def discover_test_subsets(data_dir): ...
def parse_weight_arguments(values): ...
def evaluate_weights(data_dir, weight_args, out_dir, *, imgsz=256, batch=8, device="cpu"): ...
```

`evaluate_weights` lazy-imports `ultralytics.YOLO`, runs `model.val(data=..., split="test", ...)` for `test_clean` and each `test_drift_*`, stores `results.results_dict` metrics (only mAP/precision/recall/fitness keys), per-class `maps` if available, catches per-subset errors into `{"error": ...}`, then calls `write_reports`.

- [ ] **Step 4: Run the reporting test to verify it passes**

Run: `pytest tests/test_reporting.py -q`
Expected: PASS.

---

## Task 8: Training adapter

**Files:**
- Create: `simuscan_drift/simuscan_drift/training.py`

- [ ] **Step 1: Add smoke/static test**

In `tests/test_cli.py` or a new `tests/test_training.py`, test `PRESETS` values and that missing `ultralytics` produces a clear RuntimeError (skip if ultralytics is installed):

```python
from simuscan_drift.training import PRESETS


def test_presets():
    assert PRESETS["quick"]["epochs"] == 3
    assert PRESETS["quick"]["imgsz"] == 256
    assert PRESETS["standard"]["epochs"] == 5
```

- [ ] **Step 2: Implement `training.py`**

- `PRESETS` = quick/standard as in the spec.
- `train_yolo(...)` lazy-imports Ultralytics YOLO.
- Validate data yaml and weights.
- Compare dataset names vs model.names; raise unless `allow_class_mismatch`.
- Call `model.train(data=..., epochs=..., imgsz=..., batch=..., freeze=..., device=device, amp=False, workers=0, mosaic=0.0, mixup=0.0, project=..., name=..., exist_ok=True, seed=..., deterministic=True, cache=False, plots=True, verbose=True)`.
- Write `simuscan_drift_train_manifest.json` into the Ultralytics run directory with args, paths, env versions.
- Return `TrainResult(save_dir, best_weights, last_weights, manifest_path)`.
- No GPU required; default `device="cpu"`.

---

## Task 9: CLI

**Files:**
- Create: `simuscan_drift/simuscan_drift/cli.py`
- Create: `simuscan_drift/tests/test_cli.py`

- [ ] **Step 1: Write the failing CLI test**

```python
import subprocess
import sys
from pathlib import Path

from simuscan_drift.cli import main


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


def test_missing_bank_prints_error(tmp_path):
    result = main(
        [
            "build-dataset",
            "--source",
            str(tmp_path / "source"),
            "--out",
            str(tmp_path / "out"),
            "--bank",
            str(tmp_path / "missing.npz"),
        ]
    )
    assert result == 2
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_cli.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `cli.py`**

Subcommands:

- `make-bank --twin-root --out --protocols --force`
- `build-dataset --source --out --bank --config --variants-train --variants-val --variants-test --seed --overwrite`
- `train --data --weights --out --preset {quick,standard} --epochs --imgsz --batch --freeze --seed --run-name --device --allow-class-mismatch`
- `evaluate --data --weights (repeatable, label=path) --out --imgsz --batch --device`
- `demo --out --seed`

`main(argv=None) -> int` catches `FileNotFoundError`, `FileExistsError`, `ValueError`, `RuntimeError` and prints `error: ...` to stderr with return code 2.

`PROJECT_ROOT = Path(__file__).resolve().parent.parent`; default config `configs/default.yaml`; default bank `data/drift_bank.npz`; default twin root `../afm_thermal_digital_twin` relative to project root.

- [ ] **Step 4: Run the CLI test to verify it passes**

Run: `pytest tests/test_cli.py -q`
Expected: PASS.

---

## Task 10: Demo command

**Files:**
- Create: `simuscan_drift/simuscan_drift/demo.py`
- Create: `simuscan_drift/tests/test_demo.py`

- [ ] **Step 1: Write the failing demo test**

```python
from pathlib import Path

from simuscan_drift.demo import run_demo


def test_demo_outputs(tmp_path: Path):
    out = run_demo(tmp_path / "demo", seed=2025)
    assert (out / "overlay_comparison.png").is_file()
    assert (out / "dataset" / "test_drift_medium" / "images" / "test").is_dir()
    assert (out / "demo_manifest.json").is_file()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_demo.py -q`
Expected: FAIL with import error.

- [ ] **Step 3: Implement `demo.py`**

- Generate a 4-class synthetic YOLO source (2 train / 2 val / 2 test images, 128×128, clean shapes with noise background).
- Create and save a demo bank (`dx = 0.6*t`, hold 0–20 s), build a dataset with `frame_time_s=15`, `fov_nm=256`, variants 2/1/1.
- Draw label polygons on `test_clean` and `test_drift_medium` images, save `overlay_clean.png`, `overlay_drift_medium.png`, `overlay_comparison.png`.
- Write `demo_manifest.json` with counts and paths.
- No torch/ultralytics dependency.

- [ ] **Step 4: Run the demo test to verify it passes**

Run: `pytest tests/test_demo.py -q`
Expected: PASS.

---

## Task 11: Docs, real bank, and verification

**Files:**
- Create: `simuscan_drift/README.md`
- Create: `simuscan_drift/ATTRIBUTION.md`
- Generate: `simuscan_drift/data/drift_bank.npz`

- [ ] **Step 1: Generate the real bank**

Run from `simuscan_drift/` with the current Python that can import the twin:

```powershell
python -m simuscan_drift make-bank --twin-root ..\afm_thermal_digital_twin --out data\drift_bank.npz --force
```

Expected: bank with `fast_heating` and `slow_heating`, each with hold 180–660 s or 600–1080 s.

- [ ] **Step 2: Run the full core test suite**

Run: `pytest -q`
Expected: all tests pass; no network required.

- [ ] **Step 3: Run the demo**

Run: `python -m simuscan_drift demo --out runs\demo`
Expected: `overlay_comparison.png` created and visually aligned.

- [ ] **Step 4: Document the real SimuScan workflow**

README must include:

```powershell
# 1. Install into afm_drift env (once)
C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe -m pip install -r requirements.txt -r requirements-dl.txt

# 2. Build drift-augmented dataset from a cloned SimuScan repo
...\afm_drift\python.exe -m simuscan_drift build-dataset `
  --source <SimuScan>\datasets\20250922_174657_YOLO `
  --out runs\simuscan\dataset

# 3. CPU fine-tune from SimuScan weights
...\afm_drift\python.exe -m simuscan_drift train `
  --data runs\simuscan\dataset\train_dataset\dataset.yaml `
  --weights <SimuScan>\AppAutomatitation\models\geometric.pt `
  --out runs\simuscan\finetune --preset quick

# 4. Evaluate base vs tuned
...\afm_drift\python.exe -m simuscan_drift evaluate `
  --data runs\simuscan\dataset `
  --weights base=<SimuScan>\AppAutomatitation\models\geometric.pt tuned=runs\simuscan\finetune\quick\weights\best.pt `
  --out runs\simuscan\eval
```

Also note limitations: row-wise drift approximation, CPU-only, small synthetic dataset, no hardware GUI in v1.

- [ ] **Step 5: Final check**

Run: `python -m py_compile` on all package files and `pytest -q`; under the `afm_drift` Python run `python -m simuscan_drift --help`. If `ultralytics` is installed, run the real quick fine-tune as a smoke test; otherwise report the environment prerequisite clearly.

---

## Self-review checklist

- Spec coverage: drift bank, image/label transform, dataset builder, training, evaluation, reporting, demo, docs all have tasks.
- No placeholders: each task names exact files and commands; code is concrete.
- Type consistency: `DriftField` fields (`dx_px`, `dy_px`, `height`) match warping/labels usage; `YoloObject.polygon` is normalized; `transform_labels` returns `(objects, stats)`.
- No git commits because workspace has no git repository.
