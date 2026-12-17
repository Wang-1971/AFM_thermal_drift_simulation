"""Deterministic paired clean/program-A/program-B detector replay."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

from . import assets
from .config import BridgeConfig
from .rows import (
    detector_row_coordinates,
    detector_row_times,
    drift_to_pixels,
    validate_strict_row_map,
)
from .utils import (
    read_json,
    relative_path,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class TrajectoryProgram:
    program_id: str
    time_s: np.ndarray
    displacement_nm: np.ndarray
    scan_start_s: float
    scan_end_s: float
    hold_start_s: float
    hold_end_s: float
    metadata: Mapping[str, Any]


@dataclass
class TrajectoryInterface:
    metadata: Mapping[str, Any]
    programs: Mapping[str, TrajectoryProgram]
    scan_geometry: Mapping[str, Any]
    drift_model: Any

    @property
    def detector_height(self) -> int:
        return int(self.scan_geometry["n_y"])


@dataclass
class RowSchedule:
    detector_height: int
    physical_height: int
    normalized_row_centers: np.ndarray
    physical_row_coordinates: np.ndarray
    time_abs: Mapping[str, np.ndarray]
    time_from_hold_onset: Mapping[str, np.ndarray]
    dx_nm: Mapping[str, np.ndarray]
    dy_nm: Mapping[str, np.ndarray]
    dx_px: Mapping[str, np.ndarray]
    dy_px: Mapping[str, np.ndarray]
    pixel_pitch_x_nm: float
    pixel_pitch_y_nm: float


def _add_simuscan_drift_path(config: BridgeConfig) -> None:
    root = str(config.simuscan_drift_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _simuscan_drift_modules(config: BridgeConfig) -> SimpleNamespace:
    _add_simuscan_drift_path(config)
    import importlib

    return SimpleNamespace(
        labels=importlib.import_module("simuscan_drift.labels"),
        drift_field=importlib.import_module("simuscan_drift.drift_field"),
        warping=importlib.import_module("simuscan_drift.warping"),
    )


def load_trajectory_interface(config: BridgeConfig, run_id: str) -> TrajectoryInterface:
    run_dir = config.run_dir(run_id)
    metadata_path = run_dir / "trajectories" / "trajectory_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Trajectory metadata not found: {metadata_path}. Run the physics command first."
        )
    metadata = read_json(metadata_path)
    programs: Dict[str, TrajectoryProgram] = {}
    for program_id in ("A", "B"):
        program_meta = metadata["programs"][program_id]
        trajectory_path = config.project_root / program_meta["trajectory_file"]
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"Trajectory table not found: {trajectory_path}")
        with trajectory_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Trajectory table is empty: {trajectory_path}")
        times = np.asarray([float(row["time_s_abs"]) for row in rows], dtype=float)
        displacement = np.asarray(
            [
                [
                    float(row["x_nm"]),
                    float(row["y_nm"]),
                    float(row["z_nm"]),
                ]
                for row in rows
            ],
            dtype=float,
        )
        if np.any(np.diff(times) <= 0.0):
            raise ValueError(f"Trajectory times are not strictly increasing for program {program_id}")
        programs[program_id] = TrajectoryProgram(
            program_id=program_id,
            time_s=times,
            displacement_nm=displacement,
            scan_start_s=float(program_meta["scan_start_s"]),
            scan_end_s=float(program_meta["scan_end_s"]),
            hold_start_s=float(program_meta["hold_start_s"]),
            hold_end_s=float(program_meta["hold_end_s"]),
            metadata=program_meta,
        )
    from .forward import _presentation_modules

    modules = _presentation_modules(config.presentation_root)
    return TrajectoryInterface(
        metadata=metadata,
        programs=programs,
        scan_geometry=metadata["scan_geometry"],
        drift_model=modules.drift_model,
    )


def _drift_at_program_times(
    interface: TrajectoryInterface, program: TrajectoryProgram, times: np.ndarray
) -> np.ndarray:
    stub = SimpleNamespace(time_s=program.time_s, displacement_nm=program.displacement_nm)
    return np.asarray(interface.drift_model.drift_at_times(stub, np.asarray(times, dtype=float)), dtype=float)


def build_row_schedule(
    config: BridgeConfig,
    interface: TrajectoryInterface,
) -> RowSchedule:
    geometry = interface.scan_geometry
    physical_height = int(geometry["n_y"])
    detector_height = int(config.replay["detector_image_height_px"])
    detector_width = int(config.replay["detector_image_width_px"])
    line_time_s = float(geometry["line_time_s"])
    trace_time_s = float(geometry["trace_time_per_line_s"])
    physical_time_base = np.arange(physical_height, dtype=float) * line_time_s + 0.5 * trace_time_s
    physical_coordinates = detector_row_coordinates(detector_height, physical_height)
    normalized_centres = (np.arange(detector_height, dtype=float) + 0.5) / detector_height

    time_abs: Dict[str, np.ndarray] = {}
    time_relative: Dict[str, np.ndarray] = {}
    dx_nm: Dict[str, np.ndarray] = {}
    dy_nm: Dict[str, np.ndarray] = {}
    dx_px: Dict[str, np.ndarray] = {}
    dy_px: Dict[str, np.ndarray] = {}
    pitch_x = float(config.replay["fov_width_nm"]) / float(detector_width)
    pitch_y = float(config.replay["fov_height_nm"]) / float(detector_height)

    relative_reference: Optional[np.ndarray] = None
    for program_id in ("A", "B"):
        program = interface.programs[program_id]
        row_times = detector_row_times(program.scan_start_s + physical_time_base, detector_height)
        if row_times[0] < program.time_s[0] or row_times[-1] > program.time_s[-1]:
            raise ValueError(f"Detector row times for program {program_id} leave trajectory coverage")
        relative = row_times - program.scan_start_s
        if relative_reference is None:
            relative_reference = relative
        elif not np.allclose(relative, relative_reference, rtol=0.0, atol=1.0e-9):
            raise ValueError("Programs A and B do not share the same detector row schedule")
        absolute = _drift_at_program_times(interface, program, row_times)
        scan_start_absolute = _drift_at_program_times(
            interface, program, np.asarray([program.scan_start_s], dtype=float)
        )[0]
        new_relative = absolute - scan_start_absolute[None, :]
        dx, dy = drift_to_pixels(
            new_relative[:, 0],
            new_relative[:, 1],
            fov_width_nm=float(config.replay["fov_width_nm"]),
            fov_height_nm=float(config.replay["fov_height_nm"]),
            image_width_px=detector_width,
            image_height_px=detector_height,
        )
        validate_strict_row_map(dy, detector_height)
        time_abs[program_id] = row_times
        time_relative[program_id] = relative
        dx_nm[program_id] = new_relative[:, 0]
        dy_nm[program_id] = new_relative[:, 1]
        dx_px[program_id] = dx
        dy_px[program_id] = dy
    return RowSchedule(
        detector_height=detector_height,
        physical_height=physical_height,
        normalized_row_centers=normalized_centres,
        physical_row_coordinates=physical_coordinates,
        time_abs=time_abs,
        time_from_hold_onset=time_relative,
        dx_nm=dx_nm,
        dy_nm=dy_nm,
        dx_px=dx_px,
        dy_px=dy_px,
        pixel_pitch_x_nm=pitch_x,
        pixel_pitch_y_nm=pitch_y,
    )


def write_row_schedule_csv(
    config: BridgeConfig, interface: TrajectoryInterface, schedule: RowSchedule, path: Path
) -> Path:
    fields = (
        "row_index",
        "normalized_row_center",
        "physical_row_coordinate",
        "time_s_abs_A",
        "time_s_abs_B",
        "time_s_from_hold_onset_A",
        "time_s_from_hold_onset_B",
        "dx_nm_A",
        "dy_nm_A",
        "dx_nm_B",
        "dy_nm_B",
        "dx_px_A",
        "dy_px_A",
        "dx_px_B",
        "dy_px_B",
    )
    rows = []
    for index in range(schedule.detector_height):
        rows.append(
            {
                "row_index": index,
                "normalized_row_center": float(schedule.normalized_row_centers[index]),
                "physical_row_coordinate": float(schedule.physical_row_coordinates[index]),
                "time_s_abs_A": float(schedule.time_abs["A"][index]),
                "time_s_abs_B": float(schedule.time_abs["B"][index]),
                "time_s_from_hold_onset_A": float(schedule.time_from_hold_onset["A"][index]),
                "time_s_from_hold_onset_B": float(schedule.time_from_hold_onset["B"][index]),
                "dx_nm_A": float(schedule.dx_nm["A"][index]),
                "dy_nm_A": float(schedule.dy_nm["A"][index]),
                "dx_nm_B": float(schedule.dx_nm["B"][index]),
                "dy_nm_B": float(schedule.dy_nm["B"][index]),
                "dx_px_A": float(schedule.dx_px["A"][index]),
                "dy_px_A": float(schedule.dy_px["A"][index]),
                "dx_px_B": float(schedule.dx_px["B"][index]),
                "dy_px_B": float(schedule.dy_px["B"][index]),
            }
        )
    return write_csv(path, rows, fields)


def _load_image_array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in ("L", "RGB"):
            raise ValueError(f"Unsupported image mode {image.mode!r}: {path}")
        array = np.array(image)
    if array.dtype != np.uint8:
        raise ValueError(f"Unsupported image dtype {array.dtype}: {path}")
    return array


def _load_source_label(config: BridgeConfig, label_path: Path) -> List[Any]:
    modules = _simuscan_drift_modules(config)
    result = modules.labels.read_label_file(
        label_path,
        num_classes=len(config.source_names),
        label_format=str(config.raw["dataset"]["source_label_format"]),
    )
    if result.missing_file:
        raise FileNotFoundError(f"Missing source label file: {label_path}")
    if result.errors:
        raise ValueError(
            f"Invalid source label lines in {label_path}: {result.errors[:3]}"
        )
    return result.objects


def _portable_dataset_yaml(path: Path, names: Sequence[str]) -> None:
    payload = {
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": len(names),
        "names": list(names),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _out_of_domain_fraction(dx_px: np.ndarray, dy_px: np.ndarray, width: int, height: int) -> float:
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    x_in = x_grid.astype(float) + dx_px[:, None]
    y_in = y_grid.astype(float) + dy_px[:, None]
    valid = (x_in >= 0.0) & (x_in <= width - 1) & (y_in >= 0.0) & (y_in <= height - 1)
    return float(1.0 - np.mean(valid))


def _bbox_margin_ok(objects: Sequence[Any], margin: float, modules: SimpleNamespace) -> bool:
    for obj in objects:
        polygon = np.clip(np.asarray(obj.polygon, dtype=float), 0.0, 1.0)
        bbox = modules.labels.polygon_to_bbox(polygon)
        cx, cy, w, h = [float(value) for value in bbox]
        if cx - w / 2.0 < margin or cy - h / 2.0 < margin:
            return False
        if cx + w / 2.0 > 1.0 - margin or cy + h / 2.0 > 1.0 - margin:
            return False
    return True


def _select_display_source(
    config: BridgeConfig,
    image_paths: Sequence[Path],
    labels_by_image: Mapping[Path, Sequence[Any]],
    mapping: Mapping[str, Any],
    modules: SimpleNamespace,
) -> Path:
    expected_classes = set(mapping["class_map"].values())
    for image_path in sorted(image_paths, key=lambda path: path.stem):
        objects = labels_by_image[image_path]
        if len(objects) != 8:
            continue
        counts = Counter(int(mapping["class_map"][str(int(obj.class_id))]) for obj in objects)
        if set(counts) != expected_classes or any(counts[class_id] != 2 for class_id in expected_classes):
            continue
        if _bbox_margin_ok(objects, 0.05, modules):
            return image_path
    raise ValueError(
        "No test image satisfies the deterministic display-source rule "
        "(8 objects, 2 per class, 5% border margin)"
    )


def _copy_clean_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def execute_replay(
    config: BridgeConfig,
    run_id: str,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    paired_dir = run_dir / "paired_ab"
    if paired_dir.exists() and any(paired_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Paired replay output already exists: {paired_dir}. Use --overwrite to replace it."
        )
    mapping = assets.load_verified_mapping(config, run_id)
    interface = load_trajectory_interface(config, run_id)
    modules = _simuscan_drift_modules(config)
    schedule = build_row_schedule(config, interface)

    source_images_dir = assets._simuscan_dataset_path(config) / "images" / "test"
    source_labels_dir = assets._simuscan_dataset_path(config) / "labels" / "test"
    source_images = sorted(
        path for path in source_images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(source_images) != int(config.expected_split_counts["test"]):
        raise ValueError(
            f"Expected {config.expected_split_counts['test']} test images, found {len(source_images)}"
        )
    target_names = config.target_names
    source_names = config.source_names
    class_map = config.class_map

    paired_dir.mkdir(parents=True, exist_ok=True)
    conditions = {
        "clean": paired_dir / "test_clean",
        "program_A": paired_dir / "test_drift_program_A",
        "program_B": paired_dir / "test_drift_program_B",
    }
    for condition_dir in conditions.values():
        (condition_dir / "images" / "test").mkdir(parents=True, exist_ok=True)
        (condition_dir / "labels" / "test").mkdir(parents=True, exist_ok=True)
        (condition_dir / "labels_seg" / "test").mkdir(parents=True, exist_ok=True)

    labels_by_image: Dict[Path, List[Any]] = {}
    for image_path in source_images:
        labels_by_image[image_path] = _load_source_label(
            config, source_labels_dir / (image_path.stem + ".txt")
        )
    total_objects = sum(len(objects) for objects in labels_by_image.values())
    if total_objects != int(config.expected_test_objects):
        raise ValueError(
            f"Expected {config.expected_test_objects} clean test objects, found {total_objects}"
        )

    display_source = _select_display_source(
        config, source_images, labels_by_image, mapping, modules
    )

    condition_diagnostics: Dict[str, Dict[str, Any]] = {}
    for condition_name, condition_dir in conditions.items():
        total = kept = dropped = clipped = 0
        if condition_name == "clean":
            field = None
            out_of_domain = 0.0
            for image_path in source_images:
                objects = labels_by_image[image_path]
                _copy_clean_image(image_path, condition_dir / "images" / "test" / image_path.name)
                modules.labels.write_label_file(
                    condition_dir / "labels" / "test" / (image_path.stem + ".txt"),
                    objects,
                    label_format="detect",
                    class_map=class_map,
                )
                modules.labels.write_label_file(
                    condition_dir / "labels_seg" / "test" / (image_path.stem + ".txt"),
                    objects,
                    label_format="seg",
                    class_map=class_map,
                )
                total += len(objects)
                kept += len(objects)
            max_shift_x = max_shift_y = 0.0
        else:
            program_id = "A" if condition_name == "program_A" else "B"
            dx_px = schedule.dx_px[program_id]
            dy_px = schedule.dy_px[program_id]
            validate_strict_row_map(dy_px, schedule.detector_height)
            out_of_domain = _out_of_domain_fraction(
                dx_px,
                dy_px,
                int(config.replay["detector_image_width_px"]),
                int(config.replay["detector_image_height_px"]),
            )
            max_shift_x = float(np.max(np.abs(dx_px)))
            max_shift_y = float(np.max(np.abs(dy_px)))
            field = modules.drift_field.DriftField(
                dx_px=dx_px,
                dy_px=dy_px,
                protocol=condition_name,
                severity=1.0,
                rotation_deg=0,
                window_start_s=0.0,
            )
            for image_path in source_images:
                image_array = _load_image_array(image_path)
                height, width = image_array.shape[:2]
                if width != int(config.replay["detector_image_width_px"]) or height != int(
                    config.replay["detector_image_height_px"]
                ):
                    raise ValueError(
                        f"Image {image_path} has size {width}x{height}; expected the configured "
                        "detector image size"
                    )
                objects = labels_by_image[image_path]
                warped = modules.warping.warp_image(image_array, field)
                transformed, stats = modules.labels.transform_labels(
                    objects,
                    field,
                    width,
                    height,
                    max_edge_step_px=float(config.raw["dataset"]["max_edge_step_px"]),
                    min_polygon_area_px2=float(config.raw["dataset"]["min_polygon_area_px2"]),
                )
                modules.labels.write_label_file(
                    condition_dir / "labels" / "test" / (image_path.stem + ".txt"),
                    transformed,
                    label_format="detect",
                    class_map=class_map,
                )
                modules.labels.write_label_file(
                    condition_dir / "labels_seg" / "test" / (image_path.stem + ".txt"),
                    transformed,
                    label_format="seg",
                    class_map=class_map,
                )
                Image.fromarray(warped).save(condition_dir / "images" / "test" / image_path.name)
                total += int(stats.total)
                kept += int(stats.kept)
                dropped += int(stats.dropped)
                clipped += int(stats.clipped)
        _portable_dataset_yaml(condition_dir / "dataset.yaml", target_names)
        condition_diagnostics[condition_name] = {
            "images": len(source_images),
            "total_objects": total,
            "kept_objects": kept,
            "dropped_objects": dropped,
            "clipped_objects": clipped,
            "out_of_domain_sampling_fraction": out_of_domain,
            "valid_sampling_fraction": 1.0 - out_of_domain,
            "max_abs_dx_px": max_shift_x,
            "max_abs_dy_px": max_shift_y,
            "segmentation_label_files": len(source_images),
        }

    row_schedule_path = write_row_schedule_csv(
        config, interface, schedule, paired_dir / "row_schedule.csv"
    )

    diagnostic_fields = (
        "condition",
        "images",
        "total_objects",
        "kept_objects",
        "dropped_objects",
        "clipped_objects",
        "out_of_domain_sampling_fraction",
        "valid_sampling_fraction",
        "max_abs_dx_px",
        "max_abs_dy_px",
        "segmentation_label_files",
    )
    write_csv(
        paired_dir / "condition_diagnostics.csv",
        [
            {"condition": key, **value}
            for key, value in condition_diagnostics.items()
        ],
        diagnostic_fields,
    )

    trajectory_metadata_path = run_dir / "trajectories" / "trajectory_metadata.json"
    assets_path = run_dir / "assets.json"
    manifest = {
        "origin": "newly_computed_in_this_run",
        "run_id": run_id,
        "generated_at": utc_now(),
        "source_dataset_dir": config.relative_to_project(assets._simuscan_dataset_path(config)),
        "source_split": "test",
        "source_image_ids": [path.stem for path in source_images],
        "source_image_count": len(source_images),
        "source_clean_object_count": total_objects,
        "target_names": target_names,
        "source_names": source_names,
        "class_map": {str(key): value for key, value in class_map.items()},
        "class_mapping_verification": mapping,
        "segmentation_labels": {
            "clean": config.relative_to_project(conditions["clean"] / "labels_seg" / "test"),
            "program_A": config.relative_to_project(conditions["program_A"] / "labels_seg" / "test"),
            "program_B": config.relative_to_project(conditions["program_B"] / "labels_seg" / "test"),
            "note": (
                "Additional segmentation-format copies of the transformed SimuScan hybrid "
                "polygons for visualization. The evaluator uses the detection labels under "
                "labels/test."
            ),
        },
        "conditions": {
            "clean": config.relative_to_project(conditions["clean"]),
            "program_A": config.relative_to_project(conditions["program_A"]),
            "program_B": config.relative_to_project(conditions["program_B"]),
        },
        "condition_diagnostics": condition_diagnostics,
        "selected_display_source_id": display_source.stem,
        "display_source_selection_rule": str(config.replay["display_source_rule"]),
        "trajectory_interface": {
            "metadata_file": config.relative_to_project(trajectory_metadata_path),
            "metadata_sha256": sha256_file(trajectory_metadata_path),
            "row_schedule_file": config.relative_to_project(row_schedule_path),
            "row_schedule_sha256": sha256_file(row_schedule_path),
            "programs": {
                "A": config.relative_to_project(run_dir / "trajectories" / "program_A_trajectory.csv"),
                "B": config.relative_to_project(run_dir / "trajectories" / "program_B_trajectory.csv"),
            },
        },
        "asset_metadata_file": config.relative_to_project(assets_path),
        "asset_metadata_sha256": sha256_file(assets_path),
        "warp": {
            "pullback": "I_out[y, x] = I_ref[y + dy[y], x + dx[y]]",
            "detector_image_width_px": int(config.replay["detector_image_width_px"]),
            "detector_image_height_px": int(config.replay["detector_image_height_px"]),
            "fov_width_nm": float(config.replay["fov_width_nm"]),
            "fov_height_nm": float(config.replay["fov_height_nm"]),
            "pixel_pitch_x_nm": schedule.pixel_pitch_x_nm,
            "pixel_pitch_y_nm": schedule.pixel_pitch_y_nm,
            "row_time_mapping": str(config.replay["row_time_mapping"]),
            "detector_rows": schedule.detector_height,
            "physical_rows": schedule.physical_height,
            "interpolation": str(config.replay["interpolation"]),
            "boundary": str(config.replay["boundary"]),
            "constant_scan_start_offset_removed": True,
            "absolute_offset_retained_in_trajectory": True,
            "random_window": False,
            "random_rotation": False,
            "severity_multiplier": 1.0,
            "axis_convention": (
                "Array row 0 is the first slow-axis line and column 0 is the first fast-axis "
                "sample. No vertical flip is applied. Dy is applied with the same sign as the "
                "row coordinate."
            ),
        },
        "training_exposure": {
            "paired_replay_images_used_for_training": False,
            "paired_replay_images_used_for_model_selection": False,
            "note": (
                "The A/B paired replay was generated for evaluation only. The historical drift "
                "fine-tuning arm was trained on the separate randomized severity training "
                "mixture; the clean control uses clean train images only."
            ),
        },
    }
    write_json(paired_dir / "manifest.json", manifest)
    return manifest
