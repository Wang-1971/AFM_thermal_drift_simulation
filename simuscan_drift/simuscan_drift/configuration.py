"""Typed configuration for drift augmentation and dataset generation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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
    label_format: str = "seg"
    source_label_format: str = "seg"
    class_map: Dict[int, int] = field(default_factory=dict)
    target_names: List[str] = field(default_factory=list)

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
    if "label_format" in raw:
        label_format = str(raw["label_format"]).lower()
        if label_format not in ("seg", "detect"):
            raise ValueError("label_format must be 'seg' or 'detect'")
        config.label_format = label_format
    if "source_label_format" in raw:
        source_label_format = str(raw["source_label_format"]).lower()
        if source_label_format not in ("seg", "detect", "hybrid"):
            raise ValueError("source_label_format must be 'seg', 'detect' or 'hybrid'")
        config.source_label_format = source_label_format
    if "class_map" in raw:
        mapping = raw["class_map"]
        if not isinstance(mapping, Mapping) or not mapping:
            raise ValueError("class_map must be a non-empty mapping")
        parsed = {}
        for source_id, target_id in mapping.items():
            try:
                source_int = int(source_id)
                target_int = int(target_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("class_map keys and values must be integers") from exc
            if source_int < 0 or target_int < 0:
                raise ValueError("class_map keys and values must be non-negative")
            if source_int in parsed:
                raise ValueError(f"Duplicate class_map key: {source_int}")
            parsed[source_int] = target_int
        config.class_map = parsed
    if "target_names" in raw:
        target_names = raw["target_names"]
        if not isinstance(target_names, (list, tuple)) or not target_names:
            raise ValueError("target_names must be a non-empty list")
        config.target_names = [str(name) for name in target_names]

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
    if config.label_format not in ("seg", "detect"):
        raise ValueError("label_format must be 'seg' or 'detect'")
    if config.source_label_format not in ("seg", "detect", "hybrid"):
        raise ValueError("source_label_format must be 'seg', 'detect' or 'hybrid'")
    if config.class_map and not config.target_names:
        raise ValueError("target_names is required when class_map is provided")
    if config.target_names and len(set(config.target_names)) != len(config.target_names):
        raise ValueError("target_names must be unique")
    return config
