"""Render Figure 5 with segmentation-label masks and a zoomed drift region.

The main Figure 5 now uses a deterministic zoom crop of the preselected source
image. The top row shows the SimuScan hybrid-label polygons as masks; Program A
and Program B additionally show the clean reference outlines, so the thermal
drift is visible as a displacement rather than only as a box translation. The
full-frame version of the previous figure is retained as a backup.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from PIL import Image

from . import metrics
from .config import BridgeConfig
from .utils import read_json, write_json


CLASS_COLORS = {
    0: (0.0, 0.447, 0.698),
    1: (0.835, 0.369, 0.0),
    2: (0.0, 0.620, 0.451),
    3: (0.800, 0.475, 0.655),
}
CLASS_NAMES = ("rectangle", "circle", "triangle", "hexagon")
ARM_COLORS = {"base": "#7f7f7f", "clean_ft": "#1f77b4", "drift_ft": "#d62728"}
ARM_LABELS = {"base": "Base", "clean_ft": "Clean FT", "drift_ft": "Drift FT"}


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _read_detection_labels(path: Path, width: int, height: int) -> List[Dict[str, Any]]:
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        cx, cy, w, h = [float(value) for value in parts[1:5]]
        boxes.append(
            {
                "class_id": class_id,
                "xyxy": [
                    (cx - w / 2.0) * width,
                    (cy - h / 2.0) * height,
                    (cx + w / 2.0) * width,
                    (cy + h / 2.0) * height,
                ],
            }
        )
    return boxes


def _read_segmentation_labels(path: Path, width: int, height: int) -> List[Dict[str, Any]]:
    objects = []
    if not path.is_file():
        return objects
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        class_id = int(parts[0])
        coordinates = np.asarray([float(value) for value in parts[1:]], dtype=float).reshape(-1, 2)
        objects.append(
            {
                "class_id": class_id,
                "polygon": coordinates * np.asarray([width, height], dtype=float),
            }
        )
    return objects


def _object_bbox(polygon: np.ndarray) -> Tuple[float, float, float, float]:
    return (
        float(polygon[:, 0].min()),
        float(polygon[:, 1].min()),
        float(polygon[:, 0].max()),
        float(polygon[:, 1].max()),
    )


def _select_zoom_crop(
    config: BridgeConfig,
    run_dir: Path,
    clean_objects: Sequence[Mapping[str, Any]],
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    """Choose a deterministic crop that maximizes visible drift and objects.

    The rule is independent of model predictions and scores. Candidate crops
    are placed on a fixed grid. A candidate must fully contain at least
    ``zoom_min_objects`` clean reference objects with the configured pixel
    margin. Candidates are scored by object count and the mean XY drift
    magnitude over their rows; ties are broken by the top-left position.
    """
    crop_width = int(config.replay["zoom_width_px"])
    crop_height = int(config.replay["zoom_height_px"])
    minimum_objects = int(config.replay["zoom_min_objects"])
    margin = float(config.replay["zoom_object_margin_px"])
    grid = int(config.replay["zoom_grid_px"])
    if crop_width >= image_width or crop_height >= image_height:
        crop_width = min(crop_width, image_width)
        crop_height = min(crop_height, image_height)
    schedule_path = run_dir / "paired_ab" / "row_schedule.csv"
    with schedule_path.open("r", newline="", encoding="utf-8") as handle:
        schedule = list(csv.DictReader(handle))
    row_values = {}
    for condition, suffix in (("program_A", "A"), ("program_B", "B")):
        dx = np.asarray([float(row[f"dx_px_{suffix}"]) for row in schedule], dtype=float)
        dy = np.asarray([float(row[f"dy_px_{suffix}"]) for row in schedule], dtype=float)
        row_values[condition] = np.hypot(dx, dy)
    boxes = [(str(index), obj["class_id"], _object_bbox(obj["polygon"])) for index, obj in enumerate(clean_objects)]
    best: Optional[Dict[str, Any]] = None
    for y0 in range(0, image_height - crop_height + 1, grid):
        for x0 in range(0, image_width - crop_width + 1, grid):
            inside = [
                entry
                for entry in boxes
                if entry[2][0] >= x0 + margin
                and entry[2][1] >= y0 + margin
                and entry[2][2] <= x0 + crop_width - margin
                and entry[2][3] <= y0 + crop_height - margin
            ]
            if len(inside) < minimum_objects:
                continue
            mean_a = float(np.mean(row_values["program_A"][y0 : y0 + crop_height]))
            mean_b = float(np.mean(row_values["program_B"][y0 : y0 + crop_height]))
            score = len(inside) * 100.0 + mean_a + mean_b
            candidate = {
                "score": score,
                "x0": x0,
                "y0": y0,
                "n_objects": len(inside),
                "object_indices": [entry[0] for entry in inside],
                "object_class_ids": [int(entry[1]) for entry in inside],
                "mean_drift_A_px": mean_a,
                "mean_drift_B_px": mean_b,
            }
            if (
                best is None
                or candidate["score"] > best["score"]
                or (
                    candidate["score"] == best["score"]
                    and (candidate["x0"], candidate["y0"]) < (best["x0"], best["y0"])
                )
            ):
                best = candidate
    if best is None:
        raise ValueError(
            "No zoom crop contains the configured minimum number of fully visible objects"
        )
    return {
        "crop_xyxy_px": [best["x0"], best["y0"], best["x0"] + crop_width, best["y0"] + crop_height],
        "crop_width_px": crop_width,
        "crop_height_px": crop_height,
        "score": best["score"],
        "n_objects": best["n_objects"],
        "object_indices": best["object_indices"],
        "object_class_ids": best["object_class_ids"],
        "mean_drift_A_px": best["mean_drift_A_px"],
        "mean_drift_B_px": best["mean_drift_B_px"],
        "rule": (
            "Candidate crops on a fixed grid; require fully contained clean reference objects "
            "with the configured margin; maximize object count and mean XY drift magnitude; "
            "break ties by top-left position. Model predictions are not used."
        ),
        "candidate_grid_px": grid,
        "object_margin_px": margin,
        "min_objects": minimum_objects,
        "source_image_id": None,
    }


def _draw_boxes(
    axis: Any,
    boxes: Sequence[Mapping[str, Any]],
    *,
    predictions: bool,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> None:
    for box in boxes:
        class_id = int(box["class_id"])
        x1, y1, x2, y2 = [float(value) for value in box["xyxy"]]
        x1 -= offset_x
        x2 -= offset_x
        y1 -= offset_y
        y2 -= offset_y
        color = CLASS_COLORS.get(class_id, (1.0, 1.0, 1.0))
        axis.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linewidth=1.4,
                linestyle="--" if predictions else "-",
                alpha=0.95,
            )
        )
        name = box.get("class_name", CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id))
        if predictions:
            label = f"{name} {float(box.get('confidence', 0.0)):.2f}"
        else:
            label = str(name)
        axis.text(
            x1,
            max(0.0, y1 - 2.0),
            label,
            color=color,
            fontsize=5.4,
            ha="left",
            va="bottom",
            clip_on=True,
        )


def _draw_polygons(
    axis: Any,
    objects: Sequence[Mapping[str, Any]],
    *,
    offset_x: float,
    offset_y: float,
    reference: bool = False,
) -> None:
    for obj in objects:
        class_id = int(obj["class_id"])
        color = CLASS_COLORS.get(class_id, (1.0, 1.0, 1.0))
        polygon = np.asarray(obj["polygon"], dtype=float) - np.asarray([offset_x, offset_y], dtype=float)
        axis.add_patch(
            Polygon(
                polygon,
                closed=True,
                fill=not reference,
                facecolor=color if not reference else "none",
                edgecolor=color,
                alpha=0.25 if not reference else 0.95,
                linewidth=1.2 if not reference else 1.0,
                linestyle=":" if reference else "-",
                zorder=3 if reference else 2,
            )
        )


def _image_panel(
    axis: Any,
    image: np.ndarray,
    boxes: Sequence[Mapping[str, Any]],
    title: str,
    *,
    predictions: bool,
) -> None:
    axis.imshow(image)
    _draw_boxes(axis, boxes, predictions=predictions)
    axis.set_title(title, fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _zoom_panel(
    axis: Any,
    image: np.ndarray,
    objects: Sequence[Mapping[str, Any]],
    reference_objects: Optional[Sequence[Mapping[str, Any]]],
    crop: Mapping[str, Any],
    title: str,
    *,
    clean_locator: Optional[np.ndarray] = None,
) -> None:
    x0, y0, x1, y1 = [int(value) for value in crop["crop_xyxy_px"]]
    axis.imshow(image[y0:y1, x0:x1])
    _draw_polygons(axis, objects, offset_x=x0, offset_y=y0, reference=False)
    if reference_objects:
        _draw_polygons(axis, reference_objects, offset_x=x0, offset_y=y0, reference=True)
    axis.set_title(title, fontsize=9.5)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    if clean_locator is not None:
        inset = axis.inset_axes([0.72, 0.02, 0.26, 0.26])
        inset.imshow(clean_locator)
        inset.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="white",
                linewidth=1.0,
            )
        )
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("full frame", color="white", fontsize=5, pad=1.0)
        for spine in inset.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(0.6)


def _zoom_prediction_panel(
    axis: Any,
    image: np.ndarray,
    boxes: Sequence[Mapping[str, Any]],
    crop: Mapping[str, Any],
    title: str,
) -> None:
    x0, y0, x1, y1 = [int(value) for value in crop["crop_xyxy_px"]]
    axis.imshow(image[y0:y1, x0:x1])
    _draw_boxes(axis, boxes, predictions=True, offset_x=x0, offset_y=y0)
    axis.set_title(title, fontsize=9.5)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _performance_panel(
    subplot_spec: Any,
    retention_rows: Sequence[Mapping[str, Any]],
    arms: Sequence[str],
) -> None:
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=subplot_spec, height_ratios=[1.15, 0.85], hspace=0.55)
    absolute_axis = plt.subplot(inner[0])
    change_axis = plt.subplot(inner[1])
    conditions = ("clean", "program_A", "program_B")
    labels = {"clean": "Clean", "program_A": "A", "program_B": "B"}
    x = np.arange(len(conditions))
    width = 0.8 / max(1, len(arms))
    for arm_index, arm in enumerate(arms):
        values = []
        for condition in conditions:
            entry = next((row for row in retention_rows if row["condition"] == condition), None)
            values.append(np.nan if entry is None or entry.get(f"M_{arm}") is None else float(entry[f"M_{arm}"]))
        positions = x - 0.4 + width / 2.0 + arm_index * width
        absolute_axis.bar(
            positions,
            values,
            width=width,
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
            alpha=0.9,
        )
    absolute_axis.set_xticks(x)
    absolute_axis.set_xticklabels([labels[item] for item in conditions], fontsize=8)
    absolute_axis.set_ylim(0.0, 1.0)
    absolute_axis.set_ylabel("mAP@0.50:0.95", fontsize=8)
    absolute_axis.tick_params(axis="y", labelsize=7)
    absolute_axis.grid(axis="y", alpha=0.25)
    absolute_axis.set_title("(f) Detector performance", fontsize=10)
    absolute_axis.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
    absolute_axis.set_xlabel("Replay condition", fontsize=8)

    conditions_change = ("program_A", "program_B")
    x_change = np.arange(len(conditions_change))
    for arm_index, arm in enumerate(arms):
        values = []
        for condition in conditions_change:
            entry = next((row for row in retention_rows if row["condition"] == condition), None)
            values.append(
                np.nan if entry is None or entry.get(f"G_{arm}") is None else float(entry[f"G_{arm}"])
            )
        positions = x_change - 0.4 + width / 2.0 + arm_index * width
        change_axis.bar(
            positions,
            values,
            width=width,
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
            alpha=0.9,
        )
    change_axis.axhline(0.0, color="black", linewidth=0.7)
    change_axis.set_xticks(x_change)
    change_axis.set_xticklabels([labels[item] for item in conditions_change], fontsize=8)
    change_axis.set_ylabel("G = change from clean", fontsize=7.5)
    change_axis.tick_params(axis="y", labelsize=7)
    change_axis.grid(axis="y", alpha=0.25)
    all_g = []
    for arm in arms:
        for condition in conditions_change:
            entry = next((row for row in retention_rows if row["condition"] == condition), None)
            if entry is not None and entry.get(f"G_{arm}") is not None:
                all_g.append(float(entry[f"G_{arm}"]))
    lower = min(-0.05, min(all_g, default=0.0) - 0.02)
    upper = max(0.05, max(all_g, default=0.0) + 0.02)
    change_axis.set_ylim(lower, upper)
    change_axis.set_xlabel("Replay condition", fontsize=8)


def _load_common(run_dir: Path, source_id: str, condition_dirs: Mapping[str, str]) -> Tuple[
    Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, np.ndarray],
    Mapping[str, Sequence[Mapping[str, Any]]], Mapping[str, Sequence[Mapping[str, Any]]]
]:
    manifest = read_json(run_dir / "paired_ab" / "manifest.json")
    evaluation = read_json(run_dir / "evaluation" / "detection_metrics.json")
    predictions = read_json(run_dir / "evaluation" / "predictions.json")
    images: Dict[str, np.ndarray] = {}
    detections: Dict[str, List[Mapping[str, Any]]] = {}
    segmentations: Dict[str, List[Mapping[str, Any]]] = {}
    for condition, dirname in condition_dirs.items():
        condition_dir = run_dir / "paired_ab" / dirname
        image = _read_rgb(condition_dir / "images" / "test" / (source_id + ".png"))
        height, width = image.shape[:2]
        images[condition] = image
        detections[condition] = _read_detection_labels(
            condition_dir / "labels" / "test" / (source_id + ".txt"), width, height
        )
        segmentations[condition] = _read_segmentation_labels(
            condition_dir / "labels_seg" / "test" / (source_id + ".txt"), width, height
        )
    return manifest, evaluation, predictions, images, detections, segmentations


def render_figure5_full(
    config: BridgeConfig,
    run_id: str,
    *,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Render the full-frame backup of the original six-panel Figure 5."""
    run_dir = config.run_dir(run_id)
    output_dir = Path(output_dir) if output_dir else (run_dir / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "paired_ab" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Paired replay manifest not found: {manifest_path}")
    evaluation_path = run_dir / "evaluation" / "detection_metrics.json"
    predictions_path = run_dir / "evaluation" / "predictions.json"
    for path in (evaluation_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required validated output not found: {path}")
    manifest = read_json(manifest_path)
    evaluation = read_json(evaluation_path)
    predictions = read_json(predictions_path)
    source_id = str(manifest["selected_display_source_id"])
    available_arms = list(evaluation["arms"].get("available_arms", []))
    arms = [arm for arm in ("base", "clean_ft", "drift_ft") if arm in available_arms]
    if "base" not in arms:
        raise ValueError("Base arm is required for Figure 5")
    fine_arm = "drift_ft" if "drift_ft" in arms else ("clean_ft" if "clean_ft" in arms else None)
    condition_order = ("clean", "program_A", "program_B")
    condition_dirs = {
        "clean": "test_clean",
        "program_A": "test_drift_program_A",
        "program_B": "test_drift_program_B",
    }
    condition_titles = {
        "clean": "(a) Clean reference",
        "program_A": "(b) Program A (180 s heating)",
        "program_B": "(c) Program B (257 s heating)",
    }
    images = {}
    ground_truth = {}
    for condition in condition_order:
        condition_dir = run_dir / "paired_ab" / condition_dirs[condition]
        image_path = condition_dir / "images" / "test" / (source_id + ".png")
        label_path = condition_dir / "labels" / "test" / (source_id + ".txt")
        image = _read_rgb(image_path)
        height, width = image.shape[:2]
        images[condition] = image
        ground_truth[condition] = _read_detection_labels(label_path, width, height)

    retention_rows = metrics.build_retention_rows(evaluation, "paired", condition_order)
    figure = plt.figure(figsize=(13.2, 8.9), constrained_layout=False)
    grid = GridSpec(2, 3, figure=figure, height_ratios=[1.0, 1.0], hspace=0.10, wspace=0.06)
    figure.suptitle(
        "Figure 5 (full-frame backup). Detector response to controlled thermal-drift replay",
        fontsize=12,
        y=0.985,
    )
    for column, condition in enumerate(condition_order):
        axis = figure.add_subplot(grid[0, column])
        _image_panel(
            axis,
            images[condition],
            ground_truth[condition],
            condition_titles[condition],
            predictions=False,
        )
    prediction_condition = "program_A"
    prediction_image = images[prediction_condition]
    for column, (arm, panel_label) in enumerate(
        (
            ("base", "(d) Base detector on program A"),
            (fine_arm, f"(e) {ARM_LABELS.get(fine_arm, fine_arm)} detector on program A"
             if fine_arm else "(e) No fine-tuned arm available"),
        )
    ):
        axis = figure.add_subplot(grid[1, column])
        if arm is None:
            axis.imshow(prediction_image)
            axis.set_title(panel_label, fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.5,
                0.5,
                "Clean fine-tuned arm not available\nin this run",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="white",
                fontsize=9,
                bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
            )
        else:
            arm_predictions = predictions["predictions"].get(arm, {}).get(prediction_condition, [])
            _image_panel(
                axis,
                prediction_image,
                arm_predictions,
                panel_label,
                predictions=True,
            )
    performance_spec = grid[1, 2]
    _performance_panel(performance_spec, retention_rows, arms)

    class_handles = [
        Patch(
            facecolor=CLASS_COLORS[index],
            edgecolor="none",
            label=name,
        )
        for index, name in enumerate(CLASS_NAMES)
    ]
    style_handles = [
        Line2D([0], [0], color="black", linewidth=1.2, linestyle="-", label="ground truth boxes (top row)"),
        Line2D([0], [0], color="black", linewidth=1.2, linestyle="--", label="predictions at conf >= 0.50 (bottom row)"),
    ]
    figure.legend(
        handles=class_handles + style_handles,
        loc="lower center",
        ncol=6,
        fontsize=7.4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.095)
    png_path = output_dir / "Figure5_full.png"
    pdf_path = output_dir / "Figure5_full.pdf"
    figure.savefig(png_path, dpi=300)
    figure.savefig(pdf_path)
    plt.close(figure)
    return {"png": png_path, "pdf": pdf_path}


def _render_figure5_zoom(
    config: BridgeConfig,
    run_id: str,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    condition_order = ("clean", "program_A", "program_B")
    condition_dirs = {
        "clean": "test_clean",
        "program_A": "test_drift_program_A",
        "program_B": "test_drift_program_B",
    }
    manifest = read_json(run_dir / "paired_ab" / "manifest.json")
    source_id = str(manifest["selected_display_source_id"])
    manifest, evaluation, predictions, images, detections, segmentations = _load_common(
        run_dir, source_id, condition_dirs
    )
    available_arms = list(evaluation["arms"].get("available_arms", []))
    arms = [arm for arm in ("base", "clean_ft", "drift_ft") if arm in available_arms]
    if "base" not in arms:
        raise ValueError("Base arm is required for Figure 5")
    fine_arm = "drift_ft" if "drift_ft" in arms else ("clean_ft" if "clean_ft" in arms else None)
    clean_image = images["clean"]
    height, width = clean_image.shape[:2]
    crop = _select_zoom_crop(config, run_dir, segmentations["clean"], width, height)
    crop["source_image_id"] = source_id
    retention_rows = metrics.build_retention_rows(evaluation, "paired", condition_order)

    figure = plt.figure(figsize=(13.2, 10.2), constrained_layout=False)
    grid = GridSpec(2, 3, figure=figure, height_ratios=[1.0, 1.0], hspace=0.12, wspace=0.06)
    x0, y0, x1, y1 = crop["crop_xyxy_px"]
    figure.suptitle(
        "Figure 5. Detector response to controlled thermal-drift replay "
        f"(zoom [{x0}:{x1}, {y0}:{y1}]; XY-only, row-wise)",
        fontsize=12,
        y=0.985,
    )
    titles = {
        "clean": "(a) Clean reference (zoom)",
        "program_A": "(b) Program A (180 s heating; zoom)",
        "program_B": "(c) Program B (257 s heating; zoom)",
    }
    for column, condition in enumerate(condition_order):
        axis = figure.add_subplot(grid[0, column])
        _zoom_panel(
            axis,
            images[condition],
            segmentations[condition],
            segmentations["clean"] if condition != "clean" else None,
            crop,
            titles[condition],
            clean_locator=clean_image if condition == "clean" else None,
        )
    prediction_condition = "program_A"
    for column, (arm, panel_label) in enumerate(
        (
            ("base", "(d) Base detector on program A (zoom)"),
            (fine_arm, f"(e) {ARM_LABELS.get(fine_arm, fine_arm)} detector on program A (zoom)"
             if fine_arm else "(e) No fine-tuned arm available"),
        )
    ):
        axis = figure.add_subplot(grid[1, column])
        if arm is None:
            axis.imshow(images[prediction_condition][y0:y1, x0:x1])
            axis.set_title(panel_label, fontsize=9.5)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.5,
                0.5,
                "Clean fine-tuned arm not available\nin this run",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="white",
                fontsize=9,
                bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
            )
        else:
            arm_predictions = predictions["predictions"].get(arm, {}).get(prediction_condition, [])
            _zoom_prediction_panel(
                axis,
                images[prediction_condition],
                arm_predictions,
                crop,
                panel_label,
            )
    performance_spec = grid[1, 2]
    _performance_panel(performance_spec, retention_rows, arms)

    class_handles = [
        Patch(facecolor=CLASS_COLORS[index], edgecolor="none", label=name)
        for index, name in enumerate(CLASS_NAMES)
    ]
    style_handles = [
        Line2D([0], [0], color="black", linewidth=1.2, linestyle="-", label="GT mask: transformed hybrid-label polygon (top)"),
        Line2D([0], [0], color="black", linewidth=1.2, linestyle=":", label="clean reference outline (top, on A/B)"),
        Line2D([0], [0], color="black", linewidth=1.2, linestyle="--", label="predictions at conf >= 0.50 (bottom)"),
    ]
    figure.legend(
        handles=class_handles + style_handles,
        loc="lower center",
        ncol=7,
        fontsize=7.0,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.10)
    png_path = output_dir / "Figure5.png"
    pdf_path = output_dir / "Figure5.pdf"
    figure.savefig(png_path, dpi=300)
    figure.savefig(pdf_path)
    plt.close(figure)
    crop_metadata = {
        "origin": "newly_computed_zoom_crop_for_visualization_only",
        "source_image_id": source_id,
        "crop_xyxy_px": crop["crop_xyxy_px"],
        "crop_width_px": crop["crop_width_px"],
        "crop_height_px": crop["crop_height_px"],
        "n_fully_contained_clean_objects": crop["n_objects"],
        "object_indices": crop["object_indices"],
        "object_class_ids": crop["object_class_ids"],
        "mean_drift_A_px": crop["mean_drift_A_px"],
        "mean_drift_B_px": crop["mean_drift_B_px"],
        "rule": crop["rule"],
        "candidate_grid_px": crop["candidate_grid_px"],
        "object_margin_px": crop["object_margin_px"],
        "min_objects": crop["min_objects"],
        "display_conf": float(config.replay["display_conf"]),
        "used_for_metrics": False,
    }
    metadata_path = output_dir / "Figure5_zoom_metadata.json"
    write_json(metadata_path, crop_metadata)
    return {"png": png_path, "pdf": pdf_path, "zoom_metadata": metadata_path}


def render_figure5(
    config: BridgeConfig,
    run_id: str,
    *,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render the main zoomed/mask Figure 5 and the full-frame backup."""
    output_dir = Path(output_dir) if output_dir else (config.run_dir(run_id) / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    zoom = _render_figure5_zoom(config, run_id, output_dir=output_dir)
    full = render_figure5_full(config, run_id, output_dir=output_dir)
    return {
        "png": zoom["png"],
        "pdf": zoom["pdf"],
        "full_png": full["png"],
        "full_pdf": full["pdf"],
        "zoom_metadata": zoom["zoom_metadata"],
    }
