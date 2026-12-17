"""Visualization-only check of the public SimuScan segmentation checkpoints.

The detection study uses ``geometric.pt`` (detect) and the two fine-tuned
detection checkpoints.  The local SimuScan repository also ships segmentation
checkpoints, including a combined geometric + biological model.  This module
runs that public segmentation checkpoint on the selected clean/A/B images as a
diagnostic only.  It does not alter the detection arms, metrics, or figure 5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from .config import BridgeConfig
from .utils import environment_snapshot, read_json, relative_path, sha256_file, utc_now, write_json

BIO_COLORS = {
    "bacillus": (0.55, 0.1, 0.55),
    "cocos": (0.1, 0.55, 0.55),
    "linearDNA": (0.9, 0.35, 0.1),
    "circularDNA": (0.75, 0.1, 0.1),
}
GEO_COLORS = {
    "rectangle": (0.0, 0.447, 0.698),
    "circle": (0.835, 0.369, 0.0),
    "triangle": (0.0, 0.620, 0.451),
    "hexagon": (0.800, 0.475, 0.655),
}
GEO_CLASSES = {"rectangle", "circle", "triangle", "hexagon"}


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _color(name: str) -> tuple:
    return GEO_COLORS.get(name, BIO_COLORS.get(name, (1.0, 1.0, 1.0)))


def _model_summary(config: BridgeConfig, path: Path, model: Any) -> Dict[str, Any]:
    return {
        "logical_path": relative_path(path, config.project_root),
        "sha256": sha256_file(path),
        "task": getattr(model, "task", None),
        "names": {
            str(key): str(value)
            for key, value in sorted(getattr(model, "names", {}).items(), key=lambda item: int(item[0]))
        },
    }


def _condition_prediction(model: Any, image_path: Path, conf: float) -> Dict[str, Any]:
    result = model.predict(
        source=str(image_path),
        imgsz=256,
        device="cpu",
        conf=conf,
        iou=0.7,
        verbose=False,
    )[0]
    predictions = []
    if result.boxes is not None:
        for box, class_id, confidence in zip(
            result.boxes.xyxy, result.boxes.cls, result.boxes.conf
        ):
            class_index = int(class_id)
            predictions.append(
                {
                    "class_id": class_index,
                    "class_name": str(result.names[class_index]),
                    "confidence": float(confidence),
                    "xyxy": [float(value) for value in box],
                }
            )
    class_counts: Dict[str, int] = {}
    for item in predictions:
        class_counts[item["class_name"]] = class_counts.get(item["class_name"], 0) + 1
    geometry_predictions = [item for item in predictions if item["class_name"] in GEO_CLASSES]
    non_geometry = [item for item in predictions if item["class_name"] not in GEO_CLASSES]
    return {
        "image": image_path.name,
        "n_predictions": len(predictions),
        "n_geometry_predictions": len(geometry_predictions),
        "n_non_geometry_predictions": len(non_geometry),
        "class_counts": class_counts,
        "missing_expected_classes": sorted(GEO_CLASSES - set(class_counts)),
        "predictions": predictions,
        "mask_shape": None if result.masks is None else [int(value) for value in result.masks.data.shape],
        "mask_binary": None if result.masks is None else result.masks.data.cpu().numpy().astype(bool),
    }


def _write_diagnostic_figure(
    condition_payloads: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, np.ndarray],
    output_path: Path,
    selected_source_id: str,
    conf: float,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)
    for axis, condition in zip(axes, ("clean", "program_A", "program_B")):
        image = images[condition]
        payload = condition_payloads[condition]
        axis.imshow(image)
        masks = payload["mask_binary"]
        if masks is not None:
            for mask, prediction in zip(masks, payload["predictions"]):
                color = np.asarray(_color(prediction["class_name"]))
                overlay = np.zeros((*mask.shape, 4), dtype=float)
                overlay[mask, :3] = color
                overlay[mask, 3] = 0.30
                axis.imshow(overlay)
        for prediction in payload["predictions"]:
            x1, y1, x2, y2 = prediction["xyxy"]
            color = _color(prediction["class_name"])
            axis.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.1,
                    linestyle="--",
                )
            )
            axis.text(
                x1,
                max(0.0, y1 - 3.0),
                f"{prediction['class_name']} {prediction['confidence']:.2f}",
                color=color,
                fontsize=5.2,
                clip_on=True,
                va="bottom",
            )
        axis.set_title(
            {
                "clean": "(a) Clean",
                "program_A": "(b) Program A",
                "program_B": "(c) Program B",
            }[condition],
            fontsize=10,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle(
        f"Public SimuScan segmentation checkpoint check -- source {selected_source_id} "
        f"(display conf {conf:.2f}; visualization only; not used for detection metrics)",
        fontsize=10,
    )
    figure.savefig(output_path, dpi=250)
    plt.close(figure)


def run_public_segmentation_check(
    config: BridgeConfig,
    run_id: str,
    *,
    conf: float = 0.25,
) -> Dict[str, Any]:
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "ultralytics is required for the public segmentation checkpoint check."
        ) from exc
    run_dir = config.run_dir(run_id)
    paired_manifest = read_json(run_dir / "paired_ab" / "manifest.json")
    source_id = str(paired_manifest["selected_display_source_id"])
    condition_dirs = {
        "clean": "test_clean",
        "program_A": "test_drift_program_A",
        "program_B": "test_drift_program_B",
    }
    images = {}
    image_paths = {}
    for condition, dirname in condition_dirs.items():
        path = run_dir / "paired_ab" / dirname / "images" / "test" / (source_id + ".png")
        images[condition] = _read_rgb(path)
        image_paths[condition] = path

    segmentation_path = config.simuscan_root / config.raw["assets"]["segmentation_weights"]
    biological_path = config.simuscan_root / config.raw["assets"]["biological_segmentation_weights"]
    segmentation_model = YOLO(str(segmentation_path))
    biological_model = YOLO(str(biological_path))
    conditions = {}
    for condition in ("clean", "program_A", "program_B"):
        payload = _condition_prediction(segmentation_model, image_paths[condition], conf)
        conditions[condition] = payload
    figure_path = run_dir / "figures" / "Segmentation_model_check.png"
    _write_diagnostic_figure(
        conditions,
        images,
        figure_path,
        source_id,
        conf,
    )
    summary = {
        "origin": "newly_computed_public_segmentation_check",
        "run_id": run_id,
        "generated_at": utc_now(),
        "selected_source_id": source_id,
        "segmentation_model": _model_summary(config, segmentation_path, segmentation_model),
        "biological_model": _model_summary(config, biological_path, biological_model),
        "settings": {
            "conf": conf,
            "iou": 0.7,
            "imgsz": 256,
            "device": "cpu",
        },
        "conditions": {
            condition: {
                key: value
                for key, value in payload.items()
                if key != "mask_binary"
            }
            for condition, payload in conditions.items()
        },
        "figure": relative_path(figure_path, config.project_root),
        "used_for_detection_metrics": False,
        "training_overlap": "unknown",
        "local_public_data": {
            "only_local_dataset": "datasets/20250922_174657_YOLO (geometric; 80 images)",
            "biological_public_data_present": False,
            "zenodo_status": "HTTP/API requests to Zenodo timed out or failed in this environment",
        },
        "notes": [
            "The local SimuScan-AFMtools repository has no module named sys; the public models are segmentation (seg) checkpoints.",
            "The combined geometric_bacillus_cocos_DNA checkpoint reports more than the eight geometric objects in the selected image, including duplicates/false positives and no rectangle class; it is not used for the main Figure 5 or the detection metrics.",
            "The Bacillus_cocos checkpoint has only bacillus/cocos classes and is not applicable to the local geometric dataset.",
            "The main Figure 5 uses the ground-truth SimuScan hybrid-label polygons, not this model's predictions.",
        ],
        "environment": environment_snapshot(),
    }
    write_json(run_dir / "segmentation_model_check.json", summary)
    markdown = [
        "# Public SimuScan segmentation checkpoint check",
        "",
        f"Source image: `{source_id}`. Settings: confidence {conf:.2f}, IoU 0.7, imgsz 256, CPU.",
        "",
        "This is a visualization-only check of the public combined segmentation checkpoint "
        f"`{summary['segmentation_model']['logical_path']}`. It is not one of the detection arms and is "
        "not used for any mAP value. Training overlap with the local geometric test split is unknown.",
        "",
        "| Condition | Predictions | Geometry-class predictions | Non-geometry | Class counts |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for condition, payload in summary["conditions"].items():
        markdown.append(
            f"| {condition} | {payload['n_predictions']} | {payload['n_geometry_predictions']} | "
            f"{payload['n_non_geometry_predictions']} | {payload['class_counts']} |"
        )
    markdown += [
        "",
        "The checkpoint misses the `rectangle` class, adds duplicates, and emits a `circularDNA` "
        "false positive on the geometric images. The main Figure 5 therefore uses the ground-truth "
        "SimuScan segmentation polygons. The local repository contains only the 20250922 geometric "
        "dataset; the real Bacillus/cocci/DNA public images are not present locally and Zenodo "
        "requests failed in this environment. No module named `sys` exists in the local repository; "
        "the public checkpoints use `seg`.",
        "",
        f"Diagnostic figure: [{relative_path(figure_path, config.project_root)}]"
        f"({relative_path(figure_path, config.project_root)})",
    ]
    (run_dir / "SEGMENTATION_MODEL_CHECK.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary
