"""YOLO-seg label parsing, polygon transformation, clipping, and writing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .drift_field import DriftField


@dataclass
class YoloObject:
    class_id: int
    polygon: np.ndarray


@dataclass
class LabelReadResult:
    objects: List[YoloObject]
    errors: List[str]
    invalid_lines: int
    missing_file: bool = False


@dataclass
class LabelTransformStats:
    total: int = 0
    kept: int = 0
    dropped: int = 0
    clipped: int = 0


def _bbox_to_polygon(bbox: np.ndarray) -> np.ndarray:
    cx, cy, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError("box width and height must be positive")
    return np.asarray(
        [
            [cx - w / 2.0, cy - h / 2.0],
            [cx + w / 2.0, cy - h / 2.0],
            [cx + w / 2.0, cy + h / 2.0],
            [cx - w / 2.0, cy + h / 2.0],
        ],
        dtype=float,
    )


def parse_yolo_line(line: str, label_format: str = "seg") -> YoloObject:
    parts = line.split()
    if len(parts) < 5:
        raise ValueError("label line must contain a class and at least 4 coordinates")
    if label_format not in ("seg", "detect", "hybrid"):
        raise ValueError("label_format must be 'seg', 'detect' or 'hybrid'")
    try:
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError("class id must be an integer") from exc
    try:
        values = np.asarray([float(part) for part in parts[1:]], dtype=float)
    except ValueError as exc:
        raise ValueError("coordinates must be numeric") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("coordinates must be finite")
    if class_id < 0:
        raise ValueError("class id must be non-negative")

    if label_format == "hybrid":
        if values.size < 4:
            raise ValueError("hybrid label must contain a bounding box")
        bbox = values[:4]
        if values.size == 4:
            polygon = _bbox_to_polygon(bbox)
        else:
            rest = values[4:]
            if rest.size < 6 or rest.size % 2 != 0:
                raise ValueError("hybrid label polygon must have at least 3 points")
            polygon = rest.reshape(-1, 2)
    elif label_format == "detect":
        if values.size != 4:
            raise ValueError("detect label must contain exactly a class and bbox")
        polygon = _bbox_to_polygon(values)
    else:
        if values.size == 4:
            polygon = _bbox_to_polygon(values)
        else:
            if values.size % 2 != 0 or values.size < 6:
                raise ValueError("segmentation polygon must have at least 3 points")
            polygon = values.reshape(-1, 2)
    return YoloObject(class_id=class_id, polygon=polygon)


def read_label_file(
    path: Path,
    num_classes: Optional[int] = None,
    label_format: str = "seg",
) -> LabelReadResult:
    path = Path(path)
    if not path.is_file():
        return LabelReadResult(objects=[], errors=[], invalid_lines=0, missing_file=True)
    objects = []
    errors = []
    invalid = 0
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = parse_yolo_line(line, label_format=label_format)
        except ValueError as exc:
            errors.append(f"{path}:{line_number}: {exc}")
            invalid += 1
            continue
        if num_classes is not None and obj.class_id >= num_classes:
            errors.append(
                f"{path}:{line_number}: class id {obj.class_id} is outside 0..{num_classes - 1}"
            )
            invalid += 1
            continue
        objects.append(obj)
    return LabelReadResult(objects=objects, errors=errors, invalid_lines=invalid)


def polygon_to_bbox(polygon: np.ndarray) -> np.ndarray:
    polygon = np.clip(np.asarray(polygon, dtype=float), 0.0, 1.0)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 1:
        raise ValueError("polygon must have shape (N, 2)")
    minimum = polygon.min(axis=0)
    maximum = polygon.max(axis=0)
    size = maximum - minimum
    if size[0] <= 0.0 or size[1] <= 0.0:
        raise ValueError("polygon has zero width or height")
    center = (maximum + minimum) / 2.0
    return np.concatenate([center, size])


def write_label_file(
    path: Path,
    objects: Sequence[YoloObject],
    *,
    label_format: str = "seg",
    class_map: Optional[Mapping[int, int]] = None,
) -> None:
    if label_format not in ("seg", "detect"):
        raise ValueError("label_format must be 'seg' or 'detect'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for obj in objects:
        polygon = np.asarray(obj.polygon, dtype=float)
        if polygon.ndim != 2 or polygon.shape[1] != 2:
            raise ValueError("object polygon must have shape (N, 2)")
        clipped = np.clip(polygon, 0.0, 1.0)
        if class_map is not None:
            if obj.class_id not in class_map:
                raise ValueError(
                    f"class id {obj.class_id} is not covered by the provided class mapping"
                )
            class_id = int(class_map[obj.class_id])
        else:
            class_id = int(obj.class_id)
        if label_format == "detect":
            coordinates = polygon_to_bbox(clipped)
        else:
            coordinates = clipped.reshape(-1)
        coordinate_text = " ".join(f"{value:.6f}" for value in coordinates)
        lines.append(f"{class_id} {coordinate_text}".strip())
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def densify_polygon(polygon: np.ndarray, max_step_px: float) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 2:
        raise ValueError("polygon must have shape (N, 2) with N >= 2")
    if max_step_px <= 0:
        raise ValueError("max_step_px must be positive")
    points = []
    count = polygon.shape[0]
    for index in range(count):
        start = polygon[index]
        end = polygon[(index + 1) % count]
        length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        segments = max(1, int(np.ceil(length / max_step_px)))
        for step in range(segments):
            fraction = step / segments
            points.append(start + fraction * (end - start))
    if not points:
        return polygon.copy()
    return np.asarray(points, dtype=float)


def _deduplicate_points(points: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    if points.size == 0:
        return points.reshape(0, 2)
    keep = [0]
    for index in range(1, len(points)):
        distance = np.hypot(
            points[index, 0] - points[keep[-1], 0],
            points[index, 1] - points[keep[-1], 1],
        )
        if distance > tolerance:
            keep.append(index)
    if len(keep) > 1:
        closing = np.hypot(
            points[keep[0], 0] - points[keep[-1], 0],
            points[keep[0], 1] - points[keep[-1], 1],
        )
        if closing <= tolerance:
            keep.pop()
    return points[keep]


def _clip_edge(points: np.ndarray, inside, intersect) -> np.ndarray:
    if points.size == 0:
        return points
    result = []
    previous = points[-1]
    previous_inside = inside(previous)
    for current in points:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                result.append(intersect(previous, current))
            result.append(current)
        elif previous_inside:
            result.append(intersect(previous, current))
        previous = current
        previous_inside = current_inside
    if not result:
        return np.empty((0, 2), dtype=float)
    return np.asarray(result, dtype=float)


def _intersect_x(first: np.ndarray, second: np.ndarray, value: float) -> np.ndarray:
    denominator = second[0] - first[0]
    if denominator == 0:
        return np.asarray([value, first[1]], dtype=float)
    fraction = (value - first[0]) / denominator
    return np.asarray([value, first[1] + fraction * (second[1] - first[1])], dtype=float)


def _intersect_y(first: np.ndarray, second: np.ndarray, value: float) -> np.ndarray:
    denominator = second[1] - first[1]
    if denominator == 0:
        return np.asarray([first[0], value], dtype=float)
    fraction = (value - first[1]) / denominator
    return np.asarray([first[0] + fraction * (second[0] - first[0]), value], dtype=float)


def clip_polygon_to_rect(polygon: np.ndarray, width: float, height: float) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("polygon must have shape (N, 2)")
    tolerance = 1e-9
    edges = (
        (
            lambda point: point[0] >= -tolerance,
            lambda first, second: _intersect_x(first, second, 0.0),
        ),
        (
            lambda point: point[0] <= width + tolerance,
            lambda first, second: _intersect_x(first, second, float(width)),
        ),
        (
            lambda point: point[1] >= -tolerance,
            lambda first, second: _intersect_y(first, second, 0.0),
        ),
        (
            lambda point: point[1] <= height + tolerance,
            lambda first, second: _intersect_y(first, second, float(height)),
        ),
    )
    for inside, intersect in edges:
        points = _clip_edge(points, inside, intersect)
        if points.size == 0:
            return np.empty((0, 2), dtype=float)
    return _deduplicate_points(points)


def polygon_area(polygon: np.ndarray) -> float:
    polygon = np.asarray(polygon, dtype=float)
    if polygon.shape[0] < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2.0)


def map_points_to_output(points: np.ndarray, field: DriftField, height: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if field.height != height:
        raise ValueError("field height does not match image height")
    y_out_grid = np.arange(height, dtype=float)
    y_in_of_out = y_out_grid + field.dy_px
    y_out = np.interp(points[:, 1], y_in_of_out, y_out_grid)
    dx_at_y = np.interp(y_out, y_out_grid, field.dx_px)
    x_out = points[:, 0] - dx_at_y
    return np.column_stack([x_out, y_out])


def transform_polygon(
    polygon_px: np.ndarray,
    field: DriftField,
    width: int,
    height: int,
    *,
    max_edge_step_px: float = 2.0,
    min_polygon_area_px2: float = 1.0,
) -> Tuple[Optional[np.ndarray], bool]:
    polygon = np.asarray(polygon_px, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        return None, False
    dense = densify_polygon(polygon, max_edge_step_px)
    if dense.shape[0] < 3:
        return None, False
    mapped = map_points_to_output(dense, field, height)
    tolerance = 1e-9
    was_clipped = bool(
        np.any(
            (mapped[:, 0] < -tolerance)
            | (mapped[:, 0] > width + tolerance)
            | (mapped[:, 1] < -tolerance)
            | (mapped[:, 1] > height + tolerance)
        )
    )
    clipped = clip_polygon_to_rect(mapped, width, height)
    if clipped.shape[0] < 3:
        return None, was_clipped
    if polygon_area(clipped) < min_polygon_area_px2:
        return None, was_clipped
    return clipped, was_clipped


def transform_labels(
    objects: Sequence[YoloObject],
    field: DriftField,
    width: int,
    height: int,
    *,
    max_edge_step_px: float = 2.0,
    min_polygon_area_px2: float = 1.0,
) -> Tuple[List[YoloObject], LabelTransformStats]:
    if field.height != height:
        raise ValueError("field height does not match image height")
    stats = LabelTransformStats(total=len(objects))
    output = []
    for obj in objects:
        polygon_px = np.asarray(obj.polygon, dtype=float) * np.asarray(
            [width, height], dtype=float
        )
        transformed, was_clipped = transform_polygon(
            polygon_px,
            field,
            width,
            height,
            max_edge_step_px=max_edge_step_px,
            min_polygon_area_px2=min_polygon_area_px2,
        )
        if transformed is None:
            stats.dropped += 1
            continue
        stats.kept += 1
        if was_clipped:
            stats.clipped += 1
        normalized = np.clip(
            transformed / np.asarray([width, height], dtype=float), 0.0, 1.0
        )
        output.append(YoloObject(class_id=obj.class_id, polygon=normalized))
    return output, stats
