"""Build YOLO datasets containing clean and thermally drifted variants."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

from . import __version__
from .configuration import DriftConfig
from .drift_bank import DriftBank
from .labels import (
    LabelTransformStats,
    YoloObject,
    read_label_file,
    transform_labels,
    write_label_file,
)
from .drift_field import build_drift_field
from .warping import warp_image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class DatasetBuildResult:
    output_dir: Path
    manifest: Dict[str, Any]


def read_dataset_names(path: Path) -> List[str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset yaml not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Dataset yaml must be a mapping: {path}")
    names = data.get("names")
    if names is None:
        raise ValueError(f"Dataset yaml has no 'names': {path}")
    if isinstance(names, Mapping):
        try:
            return [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dataset names mapping keys must be integers: {path}") from exc
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    raise ValueError(f"Dataset names must be a list or mapping: {path}")


def write_dataset_yaml(
    path: Path,
    names: Sequence[str],
    root: Path,
    train: str = "images/train",
    val: str = "images/val",
    test: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        "path": Path(root).resolve().as_posix(),
        "train": train,
        "val": val,
    }
    if test is not None:
        payload["test"] = test
    payload["nc"] = len(names)
    payload["names"] = list(names)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _derive_rng(seed: int, *parts: Any) -> np.random.Generator:
    text = "|".join([str(seed)] + [str(part) for part in parts])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _list_split(source_dir: Path, split: str) -> Tuple[List[Path], Path]:
    images_dir = source_dir / "images" / split
    labels_dir = source_dir / "labels" / split
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Source images directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Source labels directory not found: {labels_dir}")
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images in split {split!r}: {images_dir}")
    return images, labels_dir


def _remove_tree(path: Path, attempts: int = 5) -> None:
    last_error = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.1 * (attempt + 1))
    if last_error is not None:
        raise last_error


def _prepare_output(output_dir: Path, source_dir: Path, overwrite: bool) -> Path:
    output = Path(output_dir).resolve()
    source = Path(source_dir).resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError("output_dir must not be the source directory or nested with it")
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output}")
        if any(output.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory is not empty: {output}. Use --overwrite to replace it."
                )
            _remove_tree(output)
    output.mkdir(parents=True, exist_ok=True)
    return output


def _load_image_array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in ("L", "RGB"):
            raise ValueError(
                f"Unsupported image mode {image.mode!r} for {path}; 8-bit L or RGB required"
            )
        array = np.array(image)
    if array.dtype != np.uint8:
        raise ValueError(f"Unsupported image dtype {array.dtype} for {path}")
    return array


def _save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _copy_clean(
    image_path: Path,
    objects: Sequence[YoloObject],
    dest_images: Path,
    dest_labels: Path,
    *,
    label_format: str,
    class_map: Mapping[int, int],
) -> None:
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, dest_images / image_path.name)
    write_label_file(
        dest_labels / (image_path.stem + ".txt"),
        objects,
        label_format=label_format,
        class_map=class_map,
    )


def _add_stats(target: LabelTransformStats, value: LabelTransformStats) -> None:
    target.total += value.total
    target.kept += value.kept
    target.dropped += value.dropped
    target.clipped += value.clipped


def _stats_dict(stats: LabelTransformStats) -> Dict[str, int]:
    return {
        "total": stats.total,
        "kept": stats.kept,
        "dropped": stats.dropped,
        "clipped": stats.clipped,
    }


def _write_variant(
    image_array: np.ndarray,
    objects: Sequence[YoloObject],
    field: Any,
    width: int,
    height: int,
    config: DriftConfig,
    dest_images: Path,
    dest_labels: Path,
    stem: str,
    *,
    label_format: str,
    class_map: Mapping[int, int],
) -> LabelTransformStats:
    warped = warp_image(image_array, field)
    transformed, stats = transform_labels(
        objects,
        field,
        width,
        height,
        max_edge_step_px=config.max_edge_step_px,
        min_polygon_area_px2=config.min_polygon_area_px2,
    )
    _save_image(dest_images / f"{stem}.png", warped)
    write_label_file(
        dest_labels / f"{stem}.txt",
        transformed,
        label_format=label_format,
        class_map=class_map,
    )
    return stats


def build_dataset(
    *,
    source_dir: Path,
    output_dir: Path,
    bank: DriftBank,
    config: DriftConfig,
    bank_path: Optional[Path] = None,
    overwrite: bool = False,
) -> DatasetBuildResult:
    source_dir = Path(source_dir).resolve()
    source_names = read_dataset_names(source_dir / "dataset.yaml")
    if not source_names:
        raise ValueError("Dataset yaml defines no class names")
    target_names = list(config.target_names) if config.target_names else list(source_names)
    if config.label_format not in ("seg", "detect"):
        raise ValueError("label_format must be 'seg' or 'detect'")
    if config.source_label_format not in ("seg", "detect", "hybrid"):
        raise ValueError("source_label_format must be 'seg', 'detect' or 'hybrid'")
    if config.class_map:
        missing = [index for index in range(len(source_names)) if index not in config.class_map]
        if missing:
            raise ValueError(f"class_map does not cover source class ids: {missing}")
        class_map = dict(config.class_map)
    else:
        if len(target_names) != len(source_names):
            raise ValueError(
                "target_names length must match the source class count when class_map is not provided"
            )
        class_map = {index: index for index in range(len(source_names))}
    for source_id, target_id in class_map.items():
        if target_id < 0 or target_id >= len(target_names):
            raise ValueError(
                f"class_map target id {target_id} for source class {source_id} is outside "
                f"0..{len(target_names) - 1}"
            )
    num_classes = len(source_names)
    if "medium" not in config.severity_levels:
        raise ValueError("severity_levels must contain 'medium'")
    if not bank.protocols:
        raise ValueError("Drift bank contains no protocols")
    longest_hold = max(
        protocol.hold_end_s - protocol.hold_start_s
        for protocol in bank.protocols.values()
    )
    if config.frame_time_s > longest_hold + 1e-9:
        raise ValueError(
            f"frame_time_s ({config.frame_time_s}) is longer than the longest hold "
            f"duration in the drift bank ({longest_hold})"
        )

    split_files = {
        split: _list_split(source_dir, split) for split in ("train", "val", "test")
    }
    output = _prepare_output(output_dir, source_dir, overwrite)

    train_root = output / "train_dataset"
    test_clean_root = output / "test_clean"
    test_roots = {
        name: output / f"test_drift_{name}" for name in config.severity_levels
    }
    for root in [train_root, test_clean_root] + list(test_roots.values()):
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "labels").mkdir(parents=True, exist_ok=True)

    source_stats: Dict[str, Dict[str, Any]] = {
        split: {"missing_label_files": 0, "invalid_lines": 0, "errors": []}
        for split in ("train", "val", "test")
    }
    drift_stats: Dict[str, LabelTransformStats] = {
        "train": LabelTransformStats(),
        "val": LabelTransformStats(),
    }
    for severity_name in config.severity_levels:
        drift_stats[f"test_{severity_name}"] = LabelTransformStats()

    def load_source_labels(
        image_path: Path, labels_dir: Path, split: str
    ) -> List[YoloObject]:
        label_path = labels_dir / (image_path.stem + ".txt")
        result = read_label_file(
            label_path, num_classes, label_format=config.source_label_format
        )
        stats = source_stats[split]
        if result.missing_file:
            stats["missing_label_files"] += 1
        stats["invalid_lines"] += result.invalid_lines
        if result.errors:
            stats["errors"].extend(result.errors)
        return result.objects

    train_images, train_labels_dir = split_files["train"]
    train_images_out = train_root / "images" / "train"
    train_labels_out = train_root / "labels" / "train"
    for image_path in train_images:
        objects = load_source_labels(image_path, train_labels_dir, "train")
        _copy_clean(
            image_path,
            objects,
            train_images_out,
            train_labels_out,
            label_format=config.label_format,
            class_map=class_map,
        )
        if config.variants_train <= 0:
            continue
        image_array = _load_image_array(image_path)
        height, width = image_array.shape[:2]
        for index in range(config.variants_train):
            rng = _derive_rng(config.seed, "train", image_path.stem, index)
            field = build_drift_field(bank, rng, config, height, width)
            stats = _write_variant(
                image_array,
                objects,
                field,
                width,
                height,
                config,
                train_images_out,
                train_labels_out,
                f"{image_path.stem}__d{index:03d}",
                label_format=config.label_format,
                class_map=class_map,
            )
            _add_stats(drift_stats["train"], stats)

    val_images, val_labels_dir = split_files["val"]
    val_images_out = train_root / "images" / "val"
    val_labels_out = train_root / "labels" / "val"
    medium = float(config.severity_levels["medium"])
    for image_path in val_images:
        objects = load_source_labels(image_path, val_labels_dir, "val")
        _copy_clean(
            image_path,
            objects,
            val_images_out,
            val_labels_out,
            label_format=config.label_format,
            class_map=class_map,
        )
        if config.variants_val <= 0:
            continue
        image_array = _load_image_array(image_path)
        height, width = image_array.shape[:2]
        for index in range(config.variants_val):
            rng = _derive_rng(config.seed, "val", image_path.stem, index)
            field = build_drift_field(
                bank, rng, config, height, width, severity=medium
            )
            stats = _write_variant(
                image_array,
                objects,
                field,
                width,
                height,
                config,
                val_images_out,
                val_labels_out,
                f"{image_path.stem}__d{index:03d}",
                label_format=config.label_format,
                class_map=class_map,
            )
            _add_stats(drift_stats["val"], stats)

    test_images, test_labels_dir = split_files["test"]
    test_clean_images = test_clean_root / "images" / "test"
    test_clean_labels = test_clean_root / "labels" / "test"
    test_objects = {}
    for image_path in test_images:
        objects = load_source_labels(image_path, test_labels_dir, "test")
        test_objects[image_path] = objects
        _copy_clean(
            image_path,
            objects,
            test_clean_images,
            test_clean_labels,
            label_format=config.label_format,
            class_map=class_map,
        )
    if config.variants_test > 0:
        for image_path in test_images:
            objects = test_objects[image_path]
            image_array = _load_image_array(image_path)
            height, width = image_array.shape[:2]
            for severity_name, severity in config.severity_levels.items():
                root = test_roots[severity_name]
                dest_images = root / "images" / "test"
                dest_labels = root / "labels" / "test"
                for index in range(config.variants_test):
                    rng = _derive_rng(
                        config.seed, "test", severity_name, image_path.stem, index
                    )
                    field = build_drift_field(
                        bank,
                        rng,
                        config,
                        height,
                        width,
                        severity=float(severity),
                    )
                    suffix = (
                        severity_name
                        if config.variants_test == 1
                        else f"{severity_name}_d{index:03d}"
                    )
                    stats = _write_variant(
                        image_array,
                        objects,
                        field,
                        width,
                        height,
                        config,
                        dest_images,
                        dest_labels,
                        f"{image_path.stem}__{suffix}",
                        label_format=config.label_format,
                        class_map=class_map,
                    )
                    _add_stats(drift_stats[f"test_{severity_name}"], stats)

    write_dataset_yaml(
        train_root / "dataset.yaml",
        target_names,
        train_root,
        train="images/train",
        val="images/val",
    )
    write_dataset_yaml(
        test_clean_root / "dataset.yaml",
        target_names,
        test_clean_root,
        train="images/test",
        val="images/test",
        test="images/test",
    )
    for severity_name, root in test_roots.items():
        write_dataset_yaml(
            root / "dataset.yaml",
            target_names,
            root,
            train="images/test",
            val="images/test",
            test="images/test",
        )

    for split, stats in source_stats.items():
        errors = stats["errors"]
        stats["errors_sample"] = errors[:20]
        stats["errors_count"] = len(errors)
        del stats["errors"]

    train_count = len(train_images)
    val_count = len(val_images)
    test_count = len(test_images)
    counts = {
        "train": {
            "source_images": train_count,
            "clean": train_count,
            "drift_variants": train_count * config.variants_train,
            "total": train_count * (1 + config.variants_train),
        },
        "val": {
            "source_images": val_count,
            "clean": val_count,
            "drift_variants": val_count * config.variants_val,
            "total": val_count * (1 + config.variants_val),
        },
        "test_clean": {
            "source_images": test_count,
            "clean": test_count,
            "total": test_count,
        },
    }
    for severity_name in config.severity_levels:
        counts[f"test_drift_{severity_name}"] = {
            "source_images": test_count,
            "variants_per_image": config.variants_test,
            "total": test_count * config.variants_test,
        }

    manifest: Dict[str, Any] = {
        "package": "simuscan-drift",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "output_dir": str(output),
        "seed": config.seed,
        "config": config.as_dict(),
        "source_names": source_names,
        "target_names": target_names,
        "class_map": {str(key): value for key, value in class_map.items()},
        "label_format": config.label_format,
        "source_label_format": config.source_label_format,
        "bank": {
            "path": str(Path(bank_path).resolve()) if bank_path is not None else None,
            "sha256": _file_sha256(bank_path)
            if bank_path is not None and Path(bank_path).is_file()
            else None,
        },
        "counts": counts,
        "source_label_stats": source_stats,
        "drift_label_stats": {
            key: _stats_dict(value) for key, value in drift_stats.items()
        },
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return DatasetBuildResult(output_dir=output, manifest=manifest)
