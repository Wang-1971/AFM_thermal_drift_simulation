"""Checkpoint, class-mapping, and split metadata for the detector experiment."""

from __future__ import annotations

import sys
from collections.abc import Mapping as MappingABC
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from .config import BridgeConfig
from .utils import (
    environment_snapshot,
    read_yaml,
    relative_path,
    sha256_file,
    utc_now,
    write_json,
)

EXPECTED_SEMANTIC_PAIRS = {
    "ellipse": "circle",
    "hexagon": "hexagon",
    "square": "rectangle",
    "triangle": "triangle",
}


def clean_weights_path(config: BridgeConfig, run_id: str) -> Path:
    run_dir = config.run_dir(run_id)
    return (
        run_dir
        / "clean_control"
        / "train"
        / str(config.training["run_name"])
        / "weights"
        / "best.pt"
    )


def _simuscan_dataset_path(config: BridgeConfig) -> Path:
    return config.simuscan_root / config.raw["assets"]["dataset_dir"]


def _add_simuscan_drift_path(config: BridgeConfig) -> None:
    root = str(config.simuscan_drift_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _model_names(model: Any) -> List[str]:
    names = getattr(model, "names", None)
    if isinstance(names, MappingABC):
        return [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    raise ValueError("Model does not expose class names")


def _safe_train_args(train_args: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "epochs",
        "imgsz",
        "batch",
        "freeze",
        "device",
        "seed",
        "mosaic",
        "amp",
        "workers",
        "deterministic",
        "task",
        "plots",
        "cache",
    )
    result = {key: train_args.get(key) for key in keys if key in train_args}
    if "model" in train_args:
        result["model_name"] = Path(str(train_args["model"])).name
    if "data" in train_args:
        data_value = str(train_args["data"])
        if not Path(data_value).is_absolute():
            result["data_identifier"] = data_value
        else:
            result["data_identifier"] = "<absolute training path omitted>"
    if "project" in train_args:
        project_value = str(train_args["project"])
        if not Path(project_value).is_absolute():
            result["project"] = project_value
    if "name" in train_args:
        result["name"] = train_args["name"]
    return result


def inspect_checkpoint(path: Path) -> Dict[str, Any]:
    import torch
    from ultralytics import YOLO

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = YOLO(str(path))
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    train_args = checkpoint.get("train_args") or {}
    return {
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
        "task": getattr(model, "task", None),
        "names": _model_names(model),
        "checkpoint_date": checkpoint.get("date"),
        "checkpoint_ultralytics_version": checkpoint.get("version"),
        "checkpoint_license_field": checkpoint.get("license"),
        "train_args": _safe_train_args(train_args),
    }


def verify_class_mapping(
    config: BridgeConfig,
    *,
    base_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    dataset_yaml = _simuscan_dataset_path(config) / "dataset.yaml"
    raw = read_yaml(dataset_yaml)
    names = raw.get("names")
    if isinstance(names, MappingABC):
        source_names = [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
    elif isinstance(names, (list, tuple)):
        source_names = [str(value) for value in names]
    else:
        raise ValueError("Source dataset YAML does not define a usable names list")

    source_names_expected = config.source_names
    target_names = config.target_names
    class_map = config.class_map
    semantic_pairs = {str(key): str(value) for key, value in config.raw["dataset"]["semantic_pairs"].items()}

    source_index = {name: index for index, name in enumerate(source_names)}
    target_index = {name: index for index, name in enumerate(target_names)}
    mapping_from_names = {
        source_index[source]: target_index[target]
        for source, target in semantic_pairs.items()
        if source in source_index and target in target_index
    }
    bijective = (
        sorted(class_map.keys()) == sorted(range(len(source_names)))
        and sorted(class_map.values()) == sorted(range(len(target_names)))
    )
    return {
        "source_dataset_yaml": config.relative_to_project(dataset_yaml),
        "source_dataset_yaml_sha256": sha256_file(dataset_yaml),
        "source_names_from_yaml": source_names,
        "source_names_expected": source_names_expected,
        "source_names_match": source_names == source_names_expected,
        "target_names_configured": target_names,
        "target_names_match_base_checkpoint": (
            None if base_names is None else list(base_names) == list(target_names)
        ),
        "base_checkpoint_names": None if base_names is None else list(base_names),
        "class_map": {str(key): int(value) for key, value in class_map.items()},
        "class_map_is_bijection": bool(bijective),
        "semantic_pairs": semantic_pairs,
        "class_map_matches_semantic_pairs": class_map == mapping_from_names,
        "verified": bool(
            source_names == source_names_expected
            and bijective
            and class_map == mapping_from_names
            and (base_names is None or list(base_names) == list(target_names))
        ),
    }


def _source_dataset_counts(config: BridgeConfig) -> Dict[str, Any]:
    _add_simuscan_drift_path(config)
    from simuscan_drift.labels import read_label_file

    data_dir = _simuscan_dataset_path(config)
    counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        image_dir = data_dir / "images" / split
        counts[split] = len([p for p in image_dir.iterdir() if p.is_file()]) if image_dir.is_dir() else 0
    clean_objects = 0
    for label_path in sorted((data_dir / "labels" / "test").glob("*.txt")):
        clean_objects += len(
            read_label_file(
                label_path,
                num_classes=len(config.source_names),
                label_format=str(config.raw["dataset"]["source_label_format"]),
            ).objects
        )
    return {
        "dataset_dir": config.relative_to_project(data_dir),
        "split_image_counts": counts,
        "expected_split_image_counts": config.expected_split_counts,
        "test_label_objects": clean_objects,
        "expected_test_label_objects": config.expected_test_objects,
        "split_counts_match": counts == config.expected_split_counts,
        "test_object_count_matches": clean_objects == config.expected_test_objects,
    }


def inspect_assets(config: BridgeConfig, run_id: str) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    arms: Dict[str, Any] = {}
    base = inspect_checkpoint(config.base_weights_path)
    base.update(
        {
            "label": "base",
            "logical_path": config.relative_to_project(config.base_weights_path),
            "origin": "upstream_original_checkpoint",
            "origin_note": (
                "Original SimuScan-AFMtools geometric.pt. The checkpoint records training "
                "data './synthetic/dataset.yaml'; that training set is not present locally "
                "and no itemized image list is available, so overlap with the evaluation "
                "test split is unknown."
            ),
            "test_split_overlap": "unknown; not documented in the local upstream repository",
        }
    )
    arms["base"] = base

    drift = inspect_checkpoint(config.existing_drift_weights)
    drift.update(
        {
            "label": "drift_ft",
            "logical_path": config.relative_to_project(config.existing_drift_weights),
            "origin": "historical_simuscan_drift_quick_checkpoint",
            "origin_note": (
                "Existing quick fine-tuned checkpoint from the SimuScan-Drift run. "
                "Training data was the 56-image train split with two random drift variants "
                "per image; the 16 test images were not used for training."
            ),
            "test_split_overlap": "none by source split (train-only source IDs)",
        }
    )
    arms["drift_ft"] = drift

    clean_path = clean_weights_path(config, run_id)
    if clean_path.is_file():
        clean = inspect_checkpoint(clean_path)
        clean.update(
            {
                "label": "clean_ft",
                "logical_path": config.relative_to_project(clean_path),
                "origin": "new_clean_control_checkpoint_in_this_run",
                "origin_note": (
                    "Clean-only control trained in this run from geometric.pt with the same "
                    "quick budget as the historical drift arm. The 16 test images were not "
                    "used for training."
                ),
                "test_split_overlap": "none by source split (train-only source IDs)",
            }
        )
        arms["clean_ft"] = clean

    mapping = verify_class_mapping(config, base_names=base["names"])
    dataset_summary = _source_dataset_counts(config)
    payload = {
        "generated_at": utc_now(),
        "run_id": run_id,
        "available_arms": list(arms.keys()),
        "arms": arms,
        "class_mapping": mapping,
        "source_dataset": dataset_summary,
        "upstream_repository": {
            "name": "SimuScan-AFMtools",
            "local_commit": _git_head(config.simuscan_root),
            "license_file": config.relative_to_project(config.simuscan_root / "LICENSE")
            if (config.simuscan_root / "LICENSE").is_file()
            else None,
            "license_note": (
                "The upstream repository is distributed under CC BY 4.0. Ultralytics "
                "checkpoint metadata internally reports AGPL-3.0. Check upstream terms "
                "before redistributing any checkpoint or derived data."
            ),
        },
        "notes": {
            "unknown_overlap": (
                "The original geometric.pt training overlap with the 20250922_174657_YOLO "
                "test split is not documented locally and remains unknown."
            ),
            "preprocessing": (
                "Input images are read as 8-bit grayscale, resized by the evaluator to the "
                "configured inference size, and no extra color conversion is applied."
            ),
        },
        "environment": environment_snapshot(),
    }
    write_json(run_dir / "assets.json", payload)
    return payload


def _git_head(path: Path) -> Optional[str]:
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except Exception:
        return None
    return completed.stdout.strip() or None


def load_verified_mapping(
    config: BridgeConfig,
    run_id: str,
) -> Dict[str, Any]:
    path = config.run_dir(run_id) / "assets.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Asset metadata not found: {path}. Run the 'assets' command first."
        )
    payload = read_json_any(path)
    mapping = payload.get("class_mapping", {})
    if not mapping.get("verified", False):
        raise RuntimeError(
            "Class mapping verification failed or base checkpoint names were not checked; "
            "run the 'assets' command with the base checkpoint available."
        )
    return mapping


def read_json_any(path: Path) -> Dict[str, Any]:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_dataset_path(config: BridgeConfig, run_id: str) -> Path:
    return config.run_dir(run_id) / "clean_control" / "dataset"
