"""Self-contained synthetic demo for the drift augmentation pipeline."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from . import __version__
from .configuration import DriftConfig
from .dataset_builder import build_dataset, write_dataset_yaml
from .drift_bank import DriftBank, ProtocolTrajectory, save_bank
from .labels import YoloObject, read_label_file, write_label_file

DEMO_NAMES = ["ellipse", "hexagon", "square", "triangle"]
CLASS_COLORS = {
    0: (0, 114, 178),
    1: (213, 94, 0),
    2: (0, 158, 115),
    3: (204, 121, 167),
}
IMAGE_SIZE = 128


def _shape_polygon(
    class_id: int, cx: float, cy: float, radius: float
) -> np.ndarray:
    if class_id == 0:
        angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        return np.column_stack(
            [cx + 1.3 * radius * np.cos(angles), cy + 0.9 * radius * np.sin(angles)]
        )
    if class_id == 1:
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False) + np.pi / 6.0
    elif class_id == 2:
        angles = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False) + np.pi / 4.0
    elif class_id == 3:
        angles = np.linspace(0.0, 2.0 * np.pi, 3, endpoint=False) - np.pi / 2.0
    else:
        raise ValueError("unknown class id")
    return np.column_stack(
        [cx + radius * np.cos(angles), cy + radius * np.sin(angles)]
    )


def _make_demo_image(seed: int) -> Tuple[np.ndarray, List[YoloObject]]:
    rng = np.random.default_rng(seed)
    width = height = IMAGE_SIZE
    yy, xx = np.mgrid[0:height, 0:width]
    base = 8.0 + 0.04 * xx + 0.03 * yy + rng.normal(0.0, 2.0, (height, width))
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    objects = []
    for class_id in range(4):
        column = class_id % 2
        row = class_id // 2
        cx = 32.0 + column * 64.0 + float(rng.uniform(-4.0, 4.0))
        cy = 32.0 + row * 64.0 + float(rng.uniform(-4.0, 4.0))
        radius = float(rng.uniform(11.0, 16.0))
        polygon = _shape_polygon(class_id, cx, cy, radius)
        draw.polygon([tuple(point) for point in polygon], fill=210)
        objects.append(
            YoloObject(
                class_id=class_id,
                polygon=polygon / np.asarray([width, height], dtype=float),
            )
        )
    return np.asarray(image), objects


def _make_demo_source(root: Path, seed: int) -> None:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    offsets = {"train": 0, "val": 1000, "test": 2000}
    counts = {"train": 2, "val": 2, "test": 2}
    for split, count in counts.items():
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image_array, objects = _make_demo_image(
                seed + offsets[split] + index * 17
            )
            stem = f"{split}_{index:02d}"
            Image.fromarray(image_array).save(image_dir / f"{stem}.png")
            write_label_file(label_dir / f"{stem}.txt", objects)
    write_dataset_yaml(root / "dataset.yaml", DEMO_NAMES, root)


def _make_demo_bank() -> DriftBank:
    t = np.linspace(0.0, 20.0, 21)
    dx = 0.6 * t
    dy = 1.5 * np.sin(t / 3.0)
    return DriftBank(
        {
            "demo": ProtocolTrajectory(
                name="demo",
                t_s=t,
                dx_nm=dx,
                dy_nm=dy,
                hold_start_s=0.0,
                hold_end_s=20.0,
            )
        }
    )


def _class_color(class_id: int) -> Tuple[int, int, int]:
    return CLASS_COLORS.get(class_id, (255, 255, 255))


def _draw_polygons(image_path: Path, label_path: Path) -> Image.Image:
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")
    draw = ImageDraw.Draw(image)
    result = read_label_file(label_path)
    for obj in result.objects:
        points = [
            (float(x), float(y))
            for x, y in obj.polygon * np.asarray([image.width, image.height])
        ]
        if len(points) < 3:
            continue
        draw.line(points + [points[0]], fill=_class_color(obj.class_id), width=2)
    return image


def _compose_comparison(
    clean: Image.Image, drift: Image.Image, output_path: Path
) -> None:
    gap = 12
    header = 28
    width, height = clean.size
    canvas = Image.new("RGB", (width * 2 + gap, height + header), (20, 20, 20))
    canvas.paste(clean, (0, header))
    canvas.paste(drift, (width + gap, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), "clean", fill=(255, 255, 255))
    draw.text((width + gap + 6, 6), "drift (medium)", fill=(255, 255, 255))
    canvas.save(output_path)


def run_demo(out_dir: Path, seed: int = 2025) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = out / "source"
    _make_demo_source(source, seed)

    bank = _make_demo_bank()
    bank_path = out / "demo_bank.npz"
    save_bank(bank, bank_path)

    config = DriftConfig(
        frame_time_s=15.0,
        fov_nm=256.0,
        variants_train=2,
        variants_val=1,
        variants_test=1,
        seed=seed,
    )
    dataset_dir = out / "dataset"
    result = build_dataset(
        source_dir=source,
        output_dir=dataset_dir,
        bank=bank,
        config=config,
        bank_path=bank_path,
        overwrite=True,
    )

    clean_image = dataset_dir / "test_clean" / "images" / "test" / "test_00.png"
    clean_label = dataset_dir / "test_clean" / "labels" / "test" / "test_00.txt"
    drift_image = (
        dataset_dir
        / "test_drift_medium"
        / "images"
        / "test"
        / "test_00__medium.png"
    )
    drift_label = (
        dataset_dir
        / "test_drift_medium"
        / "labels"
        / "test"
        / "test_00__medium.txt"
    )

    overlay_clean = _draw_polygons(clean_image, clean_label)
    overlay_drift = _draw_polygons(drift_image, drift_label)
    overlay_clean.save(out / "overlay_clean.png")
    overlay_drift.save(out / "overlay_drift_medium.png")
    _compose_comparison(
        overlay_clean, overlay_drift, out / "overlay_comparison.png"
    )

    manifest: Dict[str, Any] = {
        "package": "simuscan-drift",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "source": str(source),
        "dataset": str(dataset_dir),
        "bank": str(bank_path),
        "counts": result.manifest["counts"],
        "overlays": {
            "clean": str(out / "overlay_clean.png"),
            "drift_medium": str(out / "overlay_drift_medium.png"),
            "comparison": str(out / "overlay_comparison.png"),
        },
    }
    (out / "demo_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out
