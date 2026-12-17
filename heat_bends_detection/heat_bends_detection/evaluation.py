"""Evaluate available detector arms on paired and severity benchmarks."""

from __future__ import annotations

import csv
import importlib
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import assets, metrics
from .config import BridgeConfig
from .utils import (
    environment_snapshot,
    read_json,
    read_yaml,
    relative_path,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)

PAIRED_CONDITIONS = (
    ("clean", "test_clean"),
    ("program_A", "test_drift_program_A"),
    ("program_B", "test_drift_program_B"),
)
SEVERITY_CONDITIONS = (
    ("clean", "test_clean"),
    ("mild", "test_drift_mild"),
    ("medium", "test_drift_medium"),
    ("severe", "test_drift_severe"),
)


def _add_simuscan_drift_path(config: BridgeConfig) -> None:
    root = str(config.simuscan_drift_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _import_yolo():
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "ultralytics is required for detection evaluation. Install the detection "
            "requirements into the active environment."
        ) from exc
    try:
        compat = importlib.import_module("simuscan_drift.compat")
        compat.enable_serial_ultralytics()
    except Exception:
        pass
    return YOLO


def _portable_dataset_yaml(path: Path, names: Sequence[str]) -> None:
    import yaml

    payload = {
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": len(names),
        "names": list(names),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _copy_test_subset(source_dir: Path, destination_dir: Path) -> int:
    source_images = source_dir / "images" / "test"
    source_labels = source_dir / "labels" / "test"
    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(f"Expected images/test and labels/test under {source_dir}")
    dest_images = destination_dir / "images" / "test"
    dest_labels = destination_dir / "labels" / "test"
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)
    image_files = sorted(path for path in source_images.iterdir() if path.is_file())
    for image_path in image_files:
        shutil.copy2(image_path, dest_images / image_path.name)
    for label_path in sorted(source_labels.glob("*.txt")):
        shutil.copy2(label_path, dest_labels / label_path.name)
    return len(image_files)


def _relativize_paths(value: Any, config: BridgeConfig) -> Any:
    if isinstance(value, Mapping):
        return {key: _relativize_paths(item, config) for key, item in value.items()}
    if isinstance(value, list):
        return [_relativize_paths(item, config) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            return config.relative_to_project(path)
    return value


def _count_objects(config: BridgeConfig, labels_dir: Path) -> int:
    _add_simuscan_drift_path(config)
    labels = importlib.import_module("simuscan_drift.labels")
    total = 0
    for label_path in sorted(labels_dir.glob("*.txt")):
        result = labels.read_label_file(
            label_path,
            num_classes=len(config.target_names),
            label_format="detect",
        )
        total += len(result.objects)
    return total


def prepare_severity_dataset(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = True,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    severity_root = run_dir / "severity"
    if severity_root.exists() and overwrite:
        shutil.rmtree(severity_root)
    severity_root.mkdir(parents=True, exist_ok=True)
    source_manifest_path = config.existing_severity_dataset / "manifest.json"
    source_manifest = read_json(source_manifest_path) if source_manifest_path.is_file() else {}
    conditions: Dict[str, Any] = {}
    for condition, source_name in SEVERITY_CONDITIONS:
        source_dir = config.existing_severity_dataset / source_name
        destination_dir = severity_root / source_name
        count = _copy_test_subset(source_dir, destination_dir)
        if count != int(config.expected_split_counts["test"]):
            raise ValueError(
                f"Severity condition {condition} has {count} images; expected "
                f"{config.expected_split_counts['test']}"
            )
        _portable_dataset_yaml(destination_dir / "dataset.yaml", config.target_names)
        objects = _count_objects(config, destination_dir / "labels" / "test")
        conditions[condition] = {
            "directory": config.relative_to_project(destination_dir),
            "source_condition": source_name,
            "images": count,
            "objects": objects,
        }

    paired_clean = run_dir / "paired_ab" / "test_clean"
    clean_consistency = None
    if paired_clean.is_dir():
        missing = []
        mismatched = []
        for name in ("images/test", "labels/test"):
            paired_dir = paired_clean / name
            severity_dir = severity_root / "test_clean" / name
            for paired_file in sorted(paired_dir.iterdir()):
                if not paired_file.is_file():
                    continue
                severity_file = severity_dir / paired_file.name
                if not severity_file.is_file():
                    missing.append(f"{name}/{paired_file.name}")
                elif sha256_file(paired_file) != sha256_file(severity_file):
                    mismatched.append(f"{name}/{paired_file.name}")
        clean_consistency = {
            "paired_clean_compared_to_severity_clean": True,
            "missing_files": missing,
            "mismatched_files": mismatched,
            "consistent": not missing and not mismatched,
        }

    manifest = {
        "origin": "copy_of_existing_randomized_severity_test_benchmark",
        "run_id": run_id,
        "generated_at": utc_now(),
        "source_dataset": config.relative_to_project(config.existing_severity_dataset),
        "source_manifest_sha256": sha256_file(source_manifest_path)
        if source_manifest_path.is_file()
        else None,
        "source_bank": _relativize_paths(source_manifest.get("bank"), config),
        "conditions": conditions,
        "clean_consistency": clean_consistency,
        "note": (
            "This is the separate randomized severity benchmark. It is not the controlled "
            "A/B program replay."
        ),
    }
    write_json(severity_root / "manifest.json", manifest)
    return manifest


def _validation_result(result: Any, images: int, objects: int) -> Dict[str, Any]:
    results_dict = getattr(result, "results_dict", {}) or {}
    entry: Dict[str, Any] = {
        "images": int(images),
        "instances": int(objects),
        "mAP50_95_box": float(results_dict["metrics/mAP50-95(B)"]),
        "mAP50_box": float(results_dict["metrics/mAP50(B)"]),
        "precision_box": float(results_dict["metrics/precision(B)"]),
        "recall_box": float(results_dict["metrics/recall(B)"]),
        "fitness": float(results_dict.get("fitness", np.nan)),
    }
    try:
        entry["per_class_mAP50_95_box"] = [float(value) for value in result.box.maps]
    except Exception:
        pass
    try:
        entry["class_names"] = [
            str(result.names[key]) for key in sorted(result.names, key=lambda key: int(key))
        ]
    except Exception:
        pass
    return entry


def _run_validation(
    model: Any,
    dataset_yaml: Path,
    project_dir: Path,
    name: str,
    settings: Mapping[str, Any],
) -> Any:
    return model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=int(settings["imgsz"]),
        batch=int(settings["batch"]),
        device=str(settings["device"]),
        workers=int(settings["workers"]),
        conf=float(settings["conf"]),
        iou=float(settings["iou"]),
        max_det=int(settings["max_det"]),
        half=bool(settings["half"]),
        rect=bool(settings["rect"]),
        plots=False,
        verbose=False,
        save_json=False,
        project=str(project_dir),
        name=name,
        exist_ok=True,
    )


def _predict_selected_image(
    model: Any,
    image_path: Path,
    class_names: Sequence[str],
    settings: Mapping[str, Any],
    display_conf: float,
) -> List[Dict[str, Any]]:
    result = model.predict(
        source=str(image_path),
        imgsz=int(settings["imgsz"]),
        device=str(settings["device"]),
        conf=float(display_conf),
        iou=float(settings["iou"]),
        max_det=int(settings["max_det"]),
        half=False,
        verbose=False,
    )[0]
    predictions = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        predictions.append(
            {
                "class_id": class_id,
                "class_name": str(class_names[class_id]) if class_id < len(class_names) else str(class_id),
                "confidence": float(box.conf[0]),
                "xyxy": [float(value) for value in box.xyxy[0]],
            }
        )
    return predictions


def _historical_crosscheck(
    config: BridgeConfig,
    run_id: str,
    evaluation_payload: Mapping[str, Any],
) -> Dict[str, Any]:
    historical_path = config.existing_severity_eval
    if not historical_path.is_file():
        return {"available": False, "reason": "historical metrics file not found"}
    historical = read_json(historical_path)
    arm_map = {"base": "base", "drift_ft": "tuned"}
    condition_map = {
        "clean": "test_clean",
        "mild": "test_drift_mild",
        "medium": "test_drift_medium",
        "severe": "test_drift_severe",
    }
    rows = []
    user_values = {
        (item["condition"], "base"): item["base"]
        for item in metrics.historical_retention_reference()
    }
    user_values.update(
        {
            (item["condition"], "drift_ft"): item["drift_ft"]
            for item in metrics.historical_retention_reference()
        }
    )
    for arm, historical_arm in arm_map.items():
        for condition, historical_condition in condition_map.items():
            new_entry = (
                evaluation_payload.get("results", {})
                .get("severity", {})
                .get(arm, {})
                .get(condition, {})
            )
            try:
                historical_value = float(
                    historical["weights"][historical_arm]["subsets"][historical_condition][
                        "metrics"
                    ]["metrics/mAP50-95(B)"]
                )
            except Exception:
                continue
            new_value = new_entry.get("mAP50_95_box")
            rows.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "new_value": new_value,
                    "historical_value": historical_value,
                    "absolute_difference": None
                    if new_value is None
                    else abs(float(new_value) - historical_value),
                    "user_reported_rounded": user_values.get((condition, arm)),
                    "historical_arm_label": historical_arm,
                    "historical_subset": historical_condition,
                }
            )
    path = config.run_dir(run_id) / "evaluation" / "historical_crosscheck.csv"
    write_csv(
        path,
        rows,
        (
            "arm",
            "condition",
            "new_value",
            "historical_value",
            "absolute_difference",
            "user_reported_rounded",
            "historical_arm_label",
            "historical_subset",
        ),
    )
    payload = {
        "available": True,
        "origin": "newly_computed_values_compared_to_imported_and_user_reported_records",
        "historical_source": config.relative_to_project(historical_path),
        "historical_source_sha256": sha256_file(historical_path),
        "historical_arm_mapping": arm_map,
        "historical_condition_mapping": condition_map,
        "rows": rows,
        "note": (
            "The user_reported_rounded column is the rounded value quoted in the task prompt. "
            "It is a cross-check only and is not used as a computed result."
        ),
    }
    write_json(config.run_dir(run_id) / "evaluation" / "historical_crosscheck.json", payload)
    return payload


def evaluate_arms(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = True,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    paired_root = run_dir / "paired_ab"
    paired_manifest_path = paired_root / "manifest.json"
    if not paired_manifest_path.is_file():
        raise FileNotFoundError(
            f"Paired replay manifest not found: {paired_manifest_path}. Run the replay command first."
        )
    paired_manifest = read_json(paired_manifest_path)
    asset_payload = assets.inspect_assets(config, run_id)
    severity_manifest = prepare_severity_dataset(config, run_id, overwrite=True)
    _add_simuscan_drift_path(config)
    YOLO = _import_yolo()

    settings = {
        "imgsz": int(config.inference["imgsz"]),
        "batch": int(config.inference["batch"]),
        "device": str(config.inference["device"]),
        "workers": int(config.inference["workers"]),
        "conf": float(config.inference["conf"]),
        "iou": float(config.inference["iou"]),
        "max_det": int(config.inference["max_det"]),
        "half": bool(config.inference["half"]),
        "rect": bool(config.inference["rect"]),
        "plots": False,
        "verbose": False,
        "split": "test",
    }
    evaluation_dir = run_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    val_project = evaluation_dir / "ultralytics_val"
    if val_project.exists():
        shutil.rmtree(val_project)
    val_project.mkdir(parents=True, exist_ok=True)

    arm_specs = {
        "base": config.base_weights_path,
        "drift_ft": config.existing_drift_weights,
    }
    clean_path = assets.clean_weights_path(config, run_id)
    if clean_path.is_file():
        arm_specs["clean_ft"] = clean_path

    models: Dict[str, Any] = {}
    results: Dict[str, Any] = {"paired": {}, "severity": {}}
    for arm, weights in arm_specs.items():
        model = YOLO(str(weights))
        class_names = assets._model_names(model)
        if class_names != config.target_names:
            raise RuntimeError(
                f"Arm {arm!r} class names {class_names} do not match configured target names "
                f"{config.target_names}"
            )
        if getattr(model, "task", None) != "detect":
            raise RuntimeError(f"Arm {arm!r} is not a detection model")
        models[arm] = model
        results["paired"][arm] = {}
        results["severity"][arm] = {}
        for dataset_name, root, conditions in (
            ("paired", paired_root, PAIRED_CONDITIONS),
            ("severity", run_dir / "severity", SEVERITY_CONDITIONS),
        ):
            for condition, subset_name in conditions:
                subset_dir = root / subset_name
                result = _run_validation(
                    model,
                    subset_dir / "dataset.yaml",
                    val_project,
                    f"{arm}_{dataset_name}_{condition}",
                    settings,
                )
                if dataset_name == "paired":
                    instances = int(paired_manifest["condition_diagnostics"][condition]["total_objects"])
                else:
                    instances = int(severity_manifest["conditions"][condition]["objects"])
                results[dataset_name][arm][condition] = _validation_result(
                    result, int(config.expected_split_counts["test"]), instances
                )

    predictions = {
        "selected_source_id": paired_manifest["selected_display_source_id"],
        "display_conf": float(config.replay["display_conf"]),
        "imgsz": settings["imgsz"],
        "conditions": {},
        "predictions": {},
    }
    display_conditions = (
        ("clean", "test_clean"),
        ("program_A", "test_drift_program_A"),
        ("program_B", "test_drift_program_B"),
    )
    for condition, subset_name in display_conditions:
        image_path = paired_root / subset_name / "images" / "test" / (
            paired_manifest["selected_display_source_id"] + ".png"
        )
        label_path = paired_root / subset_name / "labels" / "test" / (
            paired_manifest["selected_display_source_id"] + ".txt"
        )
        predictions["conditions"][condition] = {
            "image": config.relative_to_project(image_path),
            "labels": config.relative_to_project(label_path),
        }
    for arm, model in models.items():
        predictions["predictions"][arm] = {}
        class_names = assets._model_names(model)
        for condition, subset_name in display_conditions:
            image_path = paired_root / subset_name / "images" / "test" / (
                paired_manifest["selected_display_source_id"] + ".png"
            )
            predictions["predictions"][arm][condition] = _predict_selected_image(
                model,
                image_path,
                class_names,
                settings,
                float(config.replay["display_conf"]),
            )

    evaluation = {
        "origin": "newly_computed_in_this_run",
        "run_id": run_id,
        "generated_at": utc_now(),
        "settings": {
            **settings,
            "metric_definitions": {
                "mAP50_95_box": "Dataset-level box mAP at IoU 0.50:0.95 on the 0-1 scale.",
                "mAP50_box": "Dataset-level box AP at IoU 0.50 averaged over classes on the 0-1 scale.",
            },
            "ultralytics": environment_snapshot()["packages"].get("ultralytics"),
            "torch": environment_snapshot()["packages"].get("torch"),
            "explanation": (
                "Ultralytics 8.4.244 YOLO.val method defaults are rect=True; the historical "
                "evaluator omitted rect and therefore used that default. We pass rect=True "
                "explicitly. The historical evaluator also used the validation defaults "
                "conf=0.001, iou=0.7, max_det=300; we pass those explicitly as well. No "
                "confidence threshold was selected on the test sets. Rectangular validation "
                "batching is an evaluator setting, not a test-set-tuned inference threshold."
            ),
        },
        "datasets": {
            "paired": {
                "root": config.relative_to_project(paired_root),
                "manifest_sha256": sha256_file(paired_manifest_path),
                "conditions": [item[0] for item in PAIRED_CONDITIONS],
            },
            "severity": {
                "root": config.relative_to_project(run_dir / "severity"),
                "manifest_sha256": sha256_file(run_dir / "severity" / "manifest.json"),
                "conditions": [item[0] for item in SEVERITY_CONDITIONS],
                "note": "Historical randomized severity benchmark; not the controlled A/B replay.",
            },
        },
        "arms": asset_payload,
        "results": results,
        "predictions_file": config.relative_to_project(evaluation_dir / "predictions.json"),
        "notes": {
            "test_set_used_for_selection": False,
            "test_set_used_for_threshold_tuning": False,
            "baseline_test_overlap": (
                "The original geometric.pt training overlap with the 20250922_174657_YOLO "
                "test split is unknown and is disclosed as such in assets.json."
            ),
        },
    }
    write_json(evaluation_dir / "detection_metrics.json", evaluation)
    write_json(evaluation_dir / "predictions.json", predictions)
    historical = _historical_crosscheck(config, run_id, evaluation)
    evaluation["historical_crosscheck"] = historical
    write_json(evaluation_dir / "detection_metrics.json", evaluation)

    if val_project.exists():
        shutil.rmtree(val_project)
    for root in [paired_root, run_dir / "severity"]:
        for cache_path in root.rglob("*.cache"):
            try:
                cache_path.unlink()
            except OSError:
                pass
    return evaluation
