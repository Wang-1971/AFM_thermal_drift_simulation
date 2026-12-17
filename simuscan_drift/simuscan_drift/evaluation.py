"""Evaluate YOLO weights on clean and drifted test sets."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .compat import enable_serial_ultralytics
from .reporting import write_reports


def discover_test_subsets(data_dir: Path) -> List[Tuple[str, Path]]:
    data_dir = Path(data_dir)
    subsets: List[Tuple[str, Path]] = []
    clean = data_dir / "test_clean"
    if (clean / "dataset.yaml").is_file():
        subsets.append(("test_clean", clean))
    for candidate in sorted(data_dir.glob("test_drift_*")):
        if candidate.is_dir() and (candidate / "dataset.yaml").is_file():
            subsets.append((candidate.name, candidate))
    if not subsets:
        raise FileNotFoundError(f"No test datasets found under {data_dir}")
    return subsets


def parse_weight_arguments(values: Sequence[str]) -> Dict[str, Path]:
    weights: Dict[str, Path] = {}
    for value in values:
        if "=" in value:
            label, path_text = value.split("=", 1)
            label = label.strip()
            if not label:
                raise ValueError(f"Invalid weight argument: {value!r}")
        else:
            path_text = value
            label = Path(value).stem
        path = Path(path_text).expanduser()
        if label in weights:
            raise ValueError(f"Duplicate weight label: {label!r}")
        weights[label] = path
    if not weights:
        raise ValueError("At least one weight must be provided")
    return weights


def _metric_subset(result: Any) -> Dict[str, Any]:
    entry: Dict[str, Any] = {}
    metrics: Dict[str, float] = {}
    for key, value in getattr(result, "results_dict", {}).items():
        if any(token in key for token in ("mAP", "precision", "recall", "fitness")):
            try:
                metrics[key] = float(value)
            except (TypeError, ValueError):
                continue
    entry["metrics"] = metrics
    try:
        entry["box_mAP50-95_per_class"] = [float(v) for v in result.box.maps]
    except Exception:
        pass
    try:
        entry["mask_mAP50-95_per_class"] = [float(v) for v in result.seg.maps]
    except Exception:
        pass
    return entry


def evaluate_weights(
    data_dir: Path,
    weight_args: Sequence[str],
    out_dir: Path,
    *,
    imgsz: int = 256,
    batch: int = 8,
    device: str = "cpu",
) -> Dict[str, Any]:
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "ultralytics is required for evaluation. Install it into the afm_drift "
            "environment, then rerun this command."
        ) from exc
    enable_serial_ultralytics()

    subsets = discover_test_subsets(data_dir)
    weights = parse_weight_arguments(weight_args)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_dir = out_dir / "val_runs"
    val_dir.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(Path(data_dir).resolve()),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": str(device),
        "weights": {},
    }

    for label, weight_path in weights.items():
        weight_entry: Dict[str, Any] = {
            "path": str(weight_path.resolve()),
            "subsets": {},
        }
        payload["weights"][label] = weight_entry
        if not weight_path.is_file():
            for subset_name, _ in subsets:
                weight_entry["subsets"][subset_name] = {
                    "error": f"Weight file not found: {weight_path}"
                }
            continue
        try:
            model = YOLO(str(weight_path))
        except Exception as exc:
            for subset_name, _ in subsets:
                weight_entry["subsets"][subset_name] = {
                    "error": f"Could not load model: {exc}"
                }
            continue

        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        for subset_name, subset_dir in subsets:
            try:
                result = model.val(
                    data=str(subset_dir / "dataset.yaml"),
                    split="test",
                    imgsz=int(imgsz),
                    batch=int(batch),
                    device=device,
                    workers=0,
                    plots=False,
                    verbose=False,
                    project=str(val_dir),
                    name=f"{safe_label}_{subset_name}",
                    exist_ok=True,
                )
                weight_entry["subsets"][subset_name] = _metric_subset(result)
            except Exception as exc:
                weight_entry["subsets"][subset_name] = {"error": str(exc)}

    write_reports(payload, out_dir)
    return payload
