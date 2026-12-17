"""Render evaluation metrics to JSON, CSV, and Markdown."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

METRIC_COLUMNS = (
    ("mAP50-95 (B)", "metrics/mAP50-95(B)"),
    ("mAP50-95 (M)", "metrics/mAP50-95(M)"),
    ("mAP50 (B)", "metrics/mAP50(B)"),
    ("mAP50 (M)", "metrics/mAP50(M)"),
    ("Precision (M)", "metrics/precision(M)"),
    ("Recall (M)", "metrics/recall(M)"),
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    return value


def build_rows(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    weights = payload.get("weights", {})
    if not isinstance(weights, Mapping):
        return rows
    for weight_name, weight_data in weights.items():
        subsets = weight_data.get("subsets", {}) if isinstance(weight_data, Mapping) else {}
        for subset, subset_data in subsets.items():
            if "error" in subset_data:
                continue
            metrics = subset_data.get("metrics", {}) or {}
            row: Dict[str, Any] = {"weight": weight_name, "subset": subset}
            for label, key in METRIC_COLUMNS:
                value = metrics.get(key)
                row[label] = float(value) if isinstance(value, (int, float)) else None
            rows.append(row)
    return rows


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def _md_table(rows: List[Dict[str, Any]]) -> str:
    headers = ["Weight", "Test set"] + [label for label, _ in METRIC_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        values = [row["weight"], row["subset"]] + [
            _fmt(row[label]) for label, _ in METRIC_COLUMNS
        ]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(lines)


def relative_to_clean(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    clean_by_weight = {
        row["weight"]: row for row in rows if row["subset"] == "test_clean"
    }
    result = []
    for row in rows:
        clean = clean_by_weight.get(row["weight"])
        if clean is None or row["subset"] == "test_clean":
            continue
        for label, _ in METRIC_COLUMNS:
            value = row.get(label)
            baseline = clean.get(label)
            if value is None or baseline is None:
                continue
            result.append(
                {
                    "weight": row["weight"],
                    "subset": row["subset"],
                    "metric": label,
                    "clean": baseline,
                    "value": value,
                    "delta": value - baseline,
                }
            )
    return result


def tuned_minus_base(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key = {(row["weight"], row["subset"]): row for row in rows}
    labels = {row["weight"] for row in rows}
    if "base" not in labels or "tuned" not in labels:
        return []
    result = []
    for (weight, subset), row in by_key.items():
        if weight != "tuned":
            continue
        base = by_key.get(("base", subset))
        if base is None:
            continue
        for label, _ in METRIC_COLUMNS:
            value = row.get(label)
            baseline = base.get(label)
            if value is None or baseline is None:
                continue
            result.append(
                {
                    "subset": subset,
                    "metric": label,
                    "base": baseline,
                    "tuned": value,
                    "delta": value - baseline,
                }
            )
    return result


def write_reports(payload: Mapping[str, Any], out_dir: Path) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(payload)
    rows = build_rows(payload)

    json_path = out_dir / "metrics.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = out_dir / "metrics.csv"
    headers = ["weight", "subset"] + [label for label, _ in METRIC_COLUMNS]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in headers})

    lines = [
        "# SimuScan-Drift Evaluation",
        "",
        f"- data: `{payload.get('data_dir')}`",
        f"- image size: {payload.get('imgsz')}",
        f"- device: {payload.get('device')}",
        f"- generated: {payload.get('generated_at')}",
        "",
    ]
    weights = payload.get("weights", {})
    if isinstance(weights, Mapping) and weights:
        lines += ["## Weights", "", "| Label | Path |", "|---|---|"]
        for label, weight_data in weights.items():
            path = weight_data.get("path") if isinstance(weight_data, Mapping) else None
            lines.append(f"| {label} | `{path}` |")
        lines.append("")

    lines += ["## Metrics", ""]
    lines.append(_md_table(rows) if rows else "_No successful evaluations._")
    lines.append("")

    relative = relative_to_clean(rows)
    if relative:
        lines += [
            "## Change relative to clean test set",
            "",
            "| Weight | Test set | Metric | Clean | Drift | Delta |",
            "|---|---|---|---:|---:|---:|",
        ]
        for item in relative:
            lines.append(
                f"| {item['weight']} | {item['subset']} | {item['metric']} "
                f"| {_fmt(item['clean'])} | {_fmt(item['value'])} "
                f"| {item['delta']:+.4f} |"
            )
        lines.append("")

    comparison = tuned_minus_base(rows)
    if comparison:
        lines += [
            "## Fine-tuned minus base",
            "",
            "| Test set | Metric | Base | Tuned | Delta |",
            "|---|---|---:|---:|---:|",
        ]
        for item in comparison:
            lines.append(
                f"| {item['subset']} | {item['metric']} "
                f"| {_fmt(item['base'])} | {_fmt(item['tuned'])} "
                f"| {item['delta']:+.4f} |"
            )
        lines.append("")

    errors = []
    if isinstance(weights, Mapping):
        for weight_name, weight_data in weights.items():
            subsets = weight_data.get("subsets", {}) if isinstance(weight_data, Mapping) else {}
            for subset, subset_data in subsets.items():
                if isinstance(subset_data, Mapping) and "error" in subset_data:
                    errors.append(f"- {weight_name}/{subset}: {subset_data['error']}")
    if errors:
        lines += ["## Errors", ""] + errors + [""]

    markdown_path = out_dir / "report.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}
