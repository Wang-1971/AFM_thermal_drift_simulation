"""Clean-only fine-tuning control and its matched-budget dataset."""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

from . import assets
from .config import BridgeConfig
from .utils import (
    environment_snapshot,
    read_json,
    read_yaml,
    relative_path,
    sha256_file,
    utc_now,
    write_json,
)


def _add_simuscan_drift_path(config: BridgeConfig) -> None:
    root = str(config.simuscan_drift_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _portable_dataset_yaml(path: Path, names: Sequence[str]) -> None:
    payload = {
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": list(names),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _hash_strings(values: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _prune_training_output(save_dir: Path) -> None:
    """Keep only the checkpoints and the per-epoch results table.

    Ultralytics also writes ``args.yaml`` (with resolved trainer paths),
    training curves, label mosaics, and validation mosaics. The run's own
    training record and artifact manifest contain the auditable settings; the
    raw auxiliary plots are not required for the minimal extension.
    """
    for child in save_dir.iterdir():
        if child.name in {"weights", "results.csv"}:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _prune_dataset_caches(dataset_dir: Path) -> None:
    for cache_path in Path(dataset_dir).rglob("*.cache"):
        try:
            cache_path.unlink()
        except OSError:
            pass


def _source_train_ids(config: BridgeConfig) -> List[str]:
    image_dir = assets._simuscan_dataset_path(config) / "images" / "train"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Source train image directory not found: {image_dir}")
    return sorted(path.stem for path in image_dir.iterdir() if path.is_file())


def _val_signature(val_images_dir: Path, val_labels_dir: Path) -> Dict[str, Any]:
    import hashlib

    digest = hashlib.sha256()
    names = []
    for image_path in sorted(val_images_dir.iterdir()):
        if not image_path.is_file():
            continue
        label_path = val_labels_dir / (image_path.stem + ".txt")
        names.append(image_path.name)
        digest.update(image_path.name.encode("utf-8"))
        digest.update(sha256_file(image_path).encode("utf-8"))
        if label_path.is_file():
            digest.update(sha256_file(label_path).encode("utf-8"))
    return {"image_count": len(names), "sample_names": names[:20], "sha256": digest.hexdigest()}


def build_clean_control_dataset(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    dataset_dir = run_dir / "clean_control" / "dataset"
    if dataset_dir.exists() and any(dataset_dir.iterdir()) and not overwrite:
        manifest_path = dataset_dir / "manifest.json"
        if manifest_path.is_file():
            return read_json(manifest_path)
        raise FileExistsError(
            f"Clean control dataset already exists: {dataset_dir}. Use --overwrite to replace it."
        )
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    existing_train_root = config.existing_severity_dataset / "train_dataset"
    existing_train_images = existing_train_root / "images" / "train"
    existing_train_labels = existing_train_root / "labels" / "train"
    existing_val_images = existing_train_root / "images" / "val"
    existing_val_labels = existing_train_root / "labels" / "val"
    for directory in (
        existing_train_images,
        existing_train_labels,
        existing_val_images,
        existing_val_labels,
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"Required historical training dataset directory not found: {directory}")

    source_train_ids = _source_train_ids(config)
    if len(source_train_ids) != int(config.expected_split_counts["train"]):
        raise ValueError(
            f"Expected {config.expected_split_counts['train']} source train ids, "
            f"found {len(source_train_ids)}"
        )
    exposures = int(config.training["clean_exposures_per_source_per_epoch"])
    if exposures < 1:
        raise ValueError("clean_exposures_per_source_per_epoch must be positive")

    images_out = dataset_dir / "images" / "train"
    labels_out = dataset_dir / "labels" / "train"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    source_train_dir = assets._simuscan_dataset_path(config) / "images" / "train"
    train_file_names = []
    for source_id in source_train_ids:
        clean_image = existing_train_images / f"{source_id}.png"
        clean_label = existing_train_labels / f"{source_id}.txt"
        source_image = source_train_dir / f"{source_id}.png"
        if not clean_image.is_file() or not clean_label.is_file():
            raise FileNotFoundError(
                f"Historical clean training pair not found for source id {source_id}: "
                f"{clean_image}, {clean_label}"
            )
        if not source_image.is_file():
            raise FileNotFoundError(f"Source train image not found: {source_image}")
        if sha256_file(clean_image) != sha256_file(source_image):
            raise ValueError(
                f"Historical clean image {clean_image} does not match the source image {source_image}"
            )
        for repeat in range(exposures):
            stem = f"{source_id}__clean_{repeat:03d}"
            shutil.copy2(clean_image, images_out / f"{stem}.png")
            shutil.copy2(clean_label, labels_out / f"{stem}.txt")
            train_file_names.append(stem)
    for prefix, source_dir, destination_dir, suffix in (
        ("image", existing_val_images, dataset_dir / "images" / "val", ".png"),
        ("label", existing_val_labels, dataset_dir / "labels" / "val", ".txt"),
    ):
        destination_dir.mkdir(parents=True, exist_ok=True)
        for source_file in sorted(source_dir.iterdir()):
            if source_file.is_file() and source_file.suffix == suffix:
                shutil.copy2(source_file, destination_dir / source_file.name)

    _portable_dataset_yaml(dataset_dir / "dataset.yaml", config.target_names)
    val_signature = _val_signature(dataset_dir / "images" / "val", dataset_dir / "labels" / "val")
    manifest = {
        "origin": "newly_computed_clean_control_dataset_in_this_run",
        "run_id": run_id,
        "generated_at": utc_now(),
        "dataset_dir": config.relative_to_project(dataset_dir),
        "source_train_split": config.relative_to_project(
            assets._simuscan_dataset_path(config) / "images" / "train"
        ),
        "historical_training_dataset": config.relative_to_project(existing_train_root),
        "source_train_ids": source_train_ids,
        "source_image_count": len(source_train_ids),
        "clean_exposures_per_source_per_epoch": exposures,
        "train_images": len(train_file_names),
        "train_labels": len(list(labels_out.glob("*.txt"))),
        "val_images": val_signature["image_count"],
        "val_signature": val_signature,
        "train_file_names": train_file_names[:50],
        "class_names": config.target_names,
        "sampling_pattern": (
            "Each source train id appears exactly three times in the 168-image training "
            "split; source images are repeated clean exposures."
        ),
        "validation_set": "Copied from the same historical training dataset used for the drift arm.",
        "test_images_used": False,
        "source_train_ids_hash": _hash_strings(source_train_ids),
    }
    write_json(dataset_dir / "manifest.json", manifest)
    return manifest


def run_clean_control_training(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    dataset_manifest = build_clean_control_dataset(config, run_id, overwrite=overwrite)
    run_dir = config.run_dir(run_id)
    train_root = run_dir / "clean_control" / "train"
    if assets.clean_weights_path(config, run_id).is_file() and not overwrite:
        raise FileExistsError(
            "Clean-control weights already exist. Use --overwrite to retrain the control."
        )
    _add_simuscan_drift_path(config)
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "ultralytics is required for the clean-control training. Install the detection "
            "requirements into the active environment."
        ) from exc
    try:
        compat = importlib.import_module("simuscan_drift.compat")
        compat.enable_serial_ultralytics()
    except Exception:
        pass

    base_path = config.base_weights_path
    base_relative = config.relative_to_project(base_path)
    data_yaml_relative = config.relative_to_project(
        run_dir / "clean_control" / "dataset" / "dataset.yaml"
    )
    run_name = str(config.training["run_name"])
    # Ultralytics resolves a relative ``project`` beneath SETTINGS['runs_dir']/<task>.
    # Supply a relative path from that base so the saved run lands under this run
    # directory without an absolute environment-specific project path.
    try:
        from ultralytics import settings as ultralytics_settings

        runs_dir = Path(ultralytics_settings.SETTINGS["runs_dir"])
        if not runs_dir.is_absolute():
            runs_dir = config.project_root / runs_dir
    except Exception:
        runs_dir = config.project_root / "runs"
    default_project_base = (runs_dir / "detect").resolve()
    project_relative = os.path.relpath(train_root.resolve(), default_project_base).replace("\\", "/")
    old_cwd = Path.cwd()
    try:
        os.chdir(config.project_root)
        model = YOLO(base_relative)
        class_names = assets._model_names(model)
        if class_names != config.target_names:
            raise RuntimeError(
                f"Base model class names {class_names} do not match {config.target_names}"
            )
        if getattr(model, "task", None) != "detect":
            raise RuntimeError("The base checkpoint is not a detection model")
        model.train(
            data=data_yaml_relative,
            epochs=int(config.training["epochs"]),
            imgsz=int(config.training["imgsz"]),
            batch=int(config.training["batch"]),
            freeze=int(config.training["freeze"]),
            device=str(config.training["device"]),
            amp=bool(config.training["amp"]),
            workers=int(config.training["workers"]),
            mosaic=float(config.training["mosaic"]),
            mixup=float(config.training["mixup"]),
            project=project_relative,
            name=run_name,
            exist_ok=True,
            seed=int(config.training["seed"]),
            deterministic=bool(config.training["deterministic"]),
            cache=bool(config.training["cache"]),
            plots=bool(config.training["plots"]),
            verbose=True,
        )
        trainer = getattr(model, "trainer", None)
        save_dir = Path(getattr(trainer, "save_dir", train_root / run_name))
    finally:
        os.chdir(old_cwd)

    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"
    results_csv = save_dir / "results.csv"
    final_metrics = None
    if results_csv.is_file():
        try:
            import pandas as pd

            frame = pd.read_csv(results_csv)
            if not frame.empty:
                final_metrics = {
                    str(key): (
                        float(value)
                        if isinstance(value, (int, float)) and not pd.isna(value)
                        else str(value)
                    )
                    for key, value in frame.iloc[-1].items()
                }
        except Exception:
            final_metrics = None
    _prune_training_output(save_dir)
    _prune_dataset_caches(run_dir / "clean_control" / "dataset")
    training_record = {
        "origin": "newly_computed_clean_control_training_in_this_run",
        "run_id": run_id,
        "generated_at": utc_now(),
        "initialization": config.relative_to_project(base_path),
        "initialization_sha256": sha256_file(base_path),
        "dataset_manifest": config.relative_to_project(
            run_dir / "clean_control" / "dataset" / "manifest.json"
        ),
        "dataset_manifest_sha256": sha256_file(
            run_dir / "clean_control" / "dataset" / "manifest.json"
        ),
        "training_data": data_yaml_relative,
        "training_exposure": {
            "train_images": dataset_manifest["train_images"],
            "val_images": dataset_manifest["val_images"],
            "clean_exposures_per_source_per_epoch": dataset_manifest[
                "clean_exposures_per_source_per_epoch"
            ],
            "source_image_count": dataset_manifest["source_image_count"],
            "epochs": int(config.training["epochs"]),
            "batch": int(config.training["batch"]),
            "optimizer_updates_per_epoch": int(
                dataset_manifest["train_images"] / int(config.training["batch"])
            ),
        },
        "arguments": {
            "epochs": int(config.training["epochs"]),
            "imgsz": int(config.training["imgsz"]),
            "batch": int(config.training["batch"]),
            "freeze": int(config.training["freeze"]),
            "seed": int(config.training["seed"]),
            "device": str(config.training["device"]),
            "amp": bool(config.training["amp"]),
            "workers": int(config.training["workers"]),
            "mosaic": float(config.training["mosaic"]),
            "mixup": float(config.training["mixup"]),
            "deterministic": bool(config.training["deterministic"]),
            "cache": bool(config.training["cache"]),
            "plots": bool(config.training["plots"]),
        },
        "save_dir": config.relative_to_project(save_dir),
        "best_weights": config.relative_to_project(best_weights),
        "best_weights_sha256": sha256_file(best_weights) if best_weights.is_file() else None,
        "last_weights": config.relative_to_project(last_weights),
        "last_weights_sha256": sha256_file(last_weights) if last_weights.is_file() else None,
        "results_csv": config.relative_to_project(results_csv)
        if results_csv.is_file()
        else None,
        "final_epoch_metrics": final_metrics,
        "selection": "Ultralytics best.pt on the same validation set used by the drift arm",
        "matched_to_drift_arm": {
            "initialization": config.relative_to_project(config.base_weights_path),
            "epochs": 3,
            "imgsz": 256,
            "batch": 8,
            "freeze": 10,
            "seed": 2025,
            "device": "cpu",
            "amp": False,
            "workers": 0,
            "mosaic": 0.0,
            "validation_set": "same historical 16-image validation set",
        },
        "environment": environment_snapshot(),
    }
    write_json(run_dir / "clean_control" / "training_record.json", training_record)
    assets.inspect_assets(config, run_id)
    return training_record
