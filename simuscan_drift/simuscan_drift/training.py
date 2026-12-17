"""CPU-friendly YOLO fine-tuning adapter."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .compat import enable_serial_ultralytics
from .dataset_builder import read_dataset_names

PRESETS: Dict[str, Dict[str, int]] = {
    "quick": {"epochs": 3, "imgsz": 256, "batch": 8, "freeze": 10},
    "standard": {"epochs": 5, "imgsz": 320, "batch": 8, "freeze": 10},
}


@dataclass
class TrainResult:
    save_dir: Path
    best_weights: Optional[Path]
    last_weights: Optional[Path]
    manifest_path: Path


def _model_names(model: Any) -> List[str]:
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        try:
            return [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
        except (TypeError, ValueError):
            return [str(value) for value in names.values()]
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    raise ValueError("The YOLO model does not expose class names")


def train_yolo(
    *,
    data_yaml: Path,
    weights: Path,
    out_dir: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    freeze: int,
    seed: int = 2025,
    device: str = "cpu",
    run_name: str = "quick",
    allow_class_mismatch: bool = False,
) -> TrainResult:
    data_yaml = Path(data_yaml)
    weights = Path(weights)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Training dataset yaml not found: {data_yaml}")
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "ultralytics is required for training. Install it into the afm_drift "
            "environment, then rerun this command."
        ) from exc
    enable_serial_ultralytics()

    dataset_names = read_dataset_names(data_yaml)
    model = YOLO(str(weights))
    model_names = _model_names(model)
    if dataset_names != model_names and not allow_class_mismatch:
        raise ValueError(
            "Dataset class names do not match the model class names. "
            f"dataset={dataset_names} model={model_names}. "
            "Use --allow-class-mismatch to continue anyway."
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train(
        data=str(data_yaml.resolve()),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        freeze=int(freeze),
        device=device,
        amp=False,
        workers=0,
        mosaic=0.0,
        mixup=0.0,
        project=str(out_dir.resolve()),
        name=str(run_name),
        exist_ok=True,
        seed=int(seed),
        deterministic=True,
        cache=False,
        plots=True,
        verbose=True,
    )

    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", out_dir / run_name))
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    import torch

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(data_yaml.resolve()),
        "source_weights": str(weights.resolve()),
        "save_dir": str(save_dir),
        "best_weights": str(best_weights) if best_weights.is_file() else None,
        "last_weights": str(last_weights) if last_weights.is_file() else None,
        "dataset_names": dataset_names,
        "model_names": model_names,
        "args": {
            "epochs": int(epochs),
            "imgsz": int(imgsz),
            "batch": int(batch),
            "freeze": int(freeze),
            "seed": int(seed),
            "device": str(device),
            "run_name": str(run_name),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": getattr(torch, "__version__", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "ultralytics": getattr(__import__("ultralytics"), "__version__", None),
        },
    }
    manifest_path = save_dir / "simuscan_drift_train_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return TrainResult(
        save_dir=save_dir,
        best_weights=best_weights if best_weights.is_file() else None,
        last_weights=last_weights if last_weights.is_file() else None,
        manifest_path=manifest_path,
    )
