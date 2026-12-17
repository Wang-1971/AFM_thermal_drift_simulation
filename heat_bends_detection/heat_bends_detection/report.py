"""Generate the integrated report, tables, Figure 5, and run manifest.

This module deliberately avoids importing torch or ultralytics. It only reads
validated JSON/CSV outputs and regenerates downstream artifacts.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import metrics
from .config import BridgeConfig
from .plotting import render_figure5
from .utils import (
    read_json,
    read_yaml,
    relative_path,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)

TITLE = (
    "When Heat Bends the Image: From Thermal Drift to Object Detection in Atomic "
    "Force Microscopy"
)
CENTRAL_QUESTION = "Why can a fixed surface appear distorted after the stage reaches its temperature plateau?"
DOWNSTREAM_QUESTION = "Does a detector retain its accuracy when the same thermal model deforms labeled AFM images?"
REPORT_CONDITIONS = ("clean", "program_A", "program_B")
SEVERITY_CONDITIONS = ("clean", "mild", "medium", "severe")
KNOWN_NOTEBOOK_SHA256 = "557dfa50f1bf4101c1c742c117035af4bbb4f87f6004477e47f86c376cb56d16"
KNOWN_SIMUSCAN_COMMIT = "dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3"


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _signed(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):+.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "NA"
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(cell(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(item) for item in row) + " |")
    return "\n".join(lines)


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    write_csv(path, rows, fields)


def _code_snapshot_sha256(config: BridgeConfig) -> str:
    digest = hashlib.sha256()
    patterns = [
        "heat_bends_detection/*.py",
        "configs/*.yaml",
        "requirements*.txt",
        "pytest.ini",
    ]
    files = []
    for pattern in patterns:
        files.extend(sorted(config.project_root.glob(pattern)))
    for path in sorted(set(files)):
        digest.update(path.relative_to(config.project_root).as_posix().encode("utf-8"))
        digest.update(sha256_file(path).encode("utf-8"))
    return digest.hexdigest()


def _git_information(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {"path": relative_path(path, path.parent), "commit": None, "clean": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        status = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        result["commit"] = commit.stdout.strip() or None
        result["clean"] = status.stdout.strip() == ""
    except Exception:
        pass
    return result


def _verify_presentation_manifest(package_root: Path) -> Dict[str, Any]:
    manifest_path = package_root / "MANIFEST.json"
    manifest = read_json(manifest_path)
    mismatches = []
    checked = 0
    for entry in manifest.get("files", []):
        path = package_root / entry["path"]
        checked += 1
        if not path.is_file():
            mismatches.append({"path": entry["path"], "reason": "missing"})
            continue
        if int(path.stat().st_size) != int(entry["size_bytes"]):
            mismatches.append({"path": entry["path"], "reason": "size"})
            continue
        if sha256_file(path) != entry["sha256"]:
            mismatches.append({"path": entry["path"], "reason": "sha256"})
    return {
        "manifest_file": relative_path(manifest_path, package_root),
        "manifest_sha256": sha256_file(manifest_path),
        "files_checked": checked,
        "mismatches": mismatches,
        "all_listed_files_match": not mismatches,
    }


def build_preservation(config: BridgeConfig, run_id: str) -> Dict[str, Any]:
    presentation = _verify_presentation_manifest(config.presentation_root)
    simuscan_git = _git_information(config.simuscan_root)
    notebook_hash = sha256_file(config.original_notebook_path)
    original_metrics_hash = sha256_file(config.original_metrics_path)
    historical_root = config.simuscan_drift_root
    historical_files = {
        "drift_weights": config.existing_drift_weights,
        "historical_eval_metrics": config.existing_severity_eval,
        "severity_dataset_manifest": config.existing_severity_dataset / "manifest.json",
        "historical_training_manifest": config.simuscan_drift_root
        / "runs"
        / "simuscan_geometric"
        / "finetune"
        / "quick"
        / "simuscan_drift_train_manifest.json",
    }
    historical_hashes = {
        key: (
            sha256_file(path)
            if path.is_file()
            else None
        )
        for key, path in historical_files.items()
    }
    payload = {
        "origin": "newly_computed_verification_of_original_artifacts",
        "run_id": run_id,
        "generated_at": utc_now(),
        "known_before": {
            "presentation_notebook_sha256": KNOWN_NOTEBOOK_SHA256,
            "simuscan_commit": KNOWN_SIMUSCAN_COMMIT,
        },
        "presentation_package": {
            "root": config.relative_to_project(config.presentation_root),
            **presentation,
            "notebook_sha256": notebook_hash,
            "notebook_matches_known": notebook_hash == KNOWN_NOTEBOOK_SHA256,
            "original_a_b_metrics_sha256": original_metrics_hash,
        },
        "upstream_simuscan": {
            "commit": simuscan_git["commit"],
            "clean": simuscan_git["clean"],
            "commit_matches_known": simuscan_git["commit"] == KNOWN_SIMUSCAN_COMMIT,
        },
        "historical_simuscan_drift": {
            "root": config.relative_to_project(historical_root),
            "file_hashes": historical_hashes,
        },
        "known_after": {
            "base_weights_sha256": sha256_file(config.base_weights_path),
            "drift_weights_sha256": sha256_file(config.existing_drift_weights),
        },
        "cache_note": (
            "Ultralytics label cache files under historical benchmark directories are "
            "tool-generated caches and are excluded from the original-artifact preservation "
            "claim. The original notebook, package outputs, checkpoints, source splits, and "
            "the upstream repository were not written by the integration."
        ),
        "no_original_files_written": bool(
            presentation["all_listed_files_match"]
            and simuscan_git["clean"] is True
            and simuscan_git["commit"] == KNOWN_SIMUSCAN_COMMIT
        ),
    }
    write_json(config.run_dir(run_id) / "preservation.json", payload)
    return payload


def _percentage_map(path: Path) -> Dict[str, float]:
    rows = {}
    if not path.is_file():
        return rows
    import csv

    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["metric"]] = float(row["percent_change_B_vs_A"])
    return rows


def _load_outputs(config: BridgeConfig, run_id: str) -> Dict[str, Any]:
    run_dir = config.run_dir(run_id)
    required = {
        "physics": run_dir / "physics" / "ab_metrics.json",
        "verification": run_dir / "physics" / "verification.json",
        "assets": run_dir / "assets.json",
        "paired_manifest": run_dir / "paired_ab" / "manifest.json",
        "evaluation": run_dir / "evaluation" / "detection_metrics.json",
        "predictions": run_dir / "evaluation" / "predictions.json",
    }
    for label, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required output '{label}' not found: {path}")
    payload = {label: read_json(path) for label, path in required.items()}
    physics = payload["physics"]
    verification = payload["verification"]
    if not verification.get("matched", False):
        raise RuntimeError("Physical A/B verification did not match the imported reference metrics")
    if not payload["assets"].get("class_mapping", {}).get("verified", False):
        raise RuntimeError("Class mapping verification is not true")
    training_record = None
    training_path = run_dir / "clean_control" / "training_record.json"
    if training_path.is_file():
        training_record = read_json(training_path)
    severity_manifest = None
    severity_path = run_dir / "severity" / "manifest.json"
    if severity_path.is_file():
        severity_manifest = read_json(severity_path)
    historical = None
    historical_path = run_dir / "evaluation" / "historical_crosscheck.json"
    if historical_path.is_file():
        historical = read_json(historical_path)
    segmentation_check = None
    segmentation_check_path = run_dir / "segmentation_model_check.json"
    if segmentation_check_path.is_file():
        segmentation_check = read_json(segmentation_check_path)
    temperature_rows = []
    temperature_path = run_dir / "physics" / "temperature_sensor_summary.csv"
    if temperature_path.is_file():
        import csv

        with temperature_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                temperature_rows.append(
                    {
                        key: (value if key == "program_id" else float(value))
                        for key, value in row.items()
                    }
                )
    return {
        "run_dir": run_dir,
        "physics": physics,
        "verification": verification,
        "assets": payload["assets"],
        "paired_manifest": payload["paired_manifest"],
        "evaluation": payload["evaluation"],
        "predictions": payload["predictions"],
        "training_record": training_record,
        "severity_manifest": severity_manifest,
        "historical": historical,
        "segmentation_check": segmentation_check,
        "temperature_rows": temperature_rows,
    }


def _write_tables(
    config: BridgeConfig,
    run_id: str,
    outputs: Mapping[str, Any],
    tables_dir: Path,
) -> Dict[str, Any]:
    if tables_dir.exists():
        shutil.rmtree(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    run_dir = outputs["run_dir"]
    for source, name in (
        (run_dir / "physics" / "ab_metrics.csv", "physics_ab_metrics.csv"),
        (run_dir / "physics" / "percentage_changes.csv", "physics_percentage_changes.csv"),
        (run_dir / "physics" / "residual_decomposition.csv", "physics_residual_decomposition.csv"),
        (run_dir / "physics" / "temperature_sensor_summary.csv", "physics_temperature_sensor_summary.csv"),
        (run_dir / "physics" / "original_vs_recomputed.csv", "physics_original_vs_recomputed.csv"),
        (run_dir / "paired_ab" / "row_schedule.csv", "paired_row_schedule.csv"),
        (run_dir / "paired_ab" / "condition_diagnostics.csv", "paired_condition_diagnostics.csv"),
        (run_dir / "evaluation" / "historical_crosscheck.csv", "historical_crosscheck.csv"),
    ):
        if source.is_file():
            _copy(source, tables_dir / name)

    evaluation = outputs["evaluation"]
    paired_rows = metrics.build_detection_rows(evaluation, "paired", REPORT_CONDITIONS)
    severity_rows = metrics.build_detection_rows(evaluation, "severity", SEVERITY_CONDITIONS)
    paired_retention = metrics.build_retention_rows(evaluation, "paired", REPORT_CONDITIONS)
    severity_retention = metrics.build_retention_rows(evaluation, "severity", SEVERITY_CONDITIONS)
    detection_fields = (
        "dataset",
        "arm",
        "condition",
        "M_mAP50_95_box",
        "AP50_box",
        "precision_box",
        "recall_box",
    )
    retention_fields = (
        "dataset",
        "condition",
        "M_base",
        "G_base",
        "M_clean_ft",
        "G_clean_ft",
        "M_drift_ft",
        "G_drift_ft",
        "U",
        "R",
        "retention_identified",
    )
    _write_csv(tables_dir / "detection_metrics_paired.csv", paired_rows, detection_fields)
    _write_csv(tables_dir / "detection_metrics_severity.csv", severity_rows, detection_fields)
    _write_csv(tables_dir / "retention_metrics_paired.csv", paired_retention, retention_fields)
    _write_csv(tables_dir / "retention_metrics_severity.csv", severity_retention, retention_fields)
    _write_csv(
        tables_dir / "figure5_performance.csv",
        [
            {
                "condition": row["condition"],
                "M_base": row["M_base"],
                "G_base": row["G_base"],
                "M_clean_ft": row["M_clean_ft"],
                "G_clean_ft": row["G_clean_ft"],
                "M_drift_ft": row["M_drift_ft"],
                "G_drift_ft": row["G_drift_ft"],
            }
            for row in paired_retention
        ],
        (
            "condition",
            "M_base",
            "G_base",
            "M_clean_ft",
            "G_clean_ft",
            "M_drift_ft",
            "G_drift_ft",
        ),
    )

    within_line_rows = []
    for program_id in ("A", "B"):
        program = outputs["physics"]["programs"][program_id]
        within_line_rows.append(
            {
                "program_id": program_id,
                "max_within_line_xy_deviation_nm": program["max_within_line_xy_deviation_nm"],
                "max_within_line_xy_deviation_detector_px": program[
                    "max_within_line_xy_deviation_detector_px"
                ],
                "median_within_line_xy_deviation_detector_px": program[
                    "median_within_line_xy_deviation_detector_px"
                ],
            }
        )
    _write_csv(
        tables_dir / "within_line_summary.csv",
        within_line_rows,
        (
            "program_id",
            "max_within_line_xy_deviation_nm",
            "max_within_line_xy_deviation_detector_px",
            "median_within_line_xy_deviation_detector_px",
        ),
    )

    training = outputs.get("training_record")
    if training:
        exposure = training.get("training_exposure", {})
        arguments = training.get("arguments", {})
        _write_csv(
            tables_dir / "clean_control_training.csv",
            [
                {
                    "initialization": training.get("initialization"),
                    "train_images": exposure.get("train_images"),
                    "val_images": exposure.get("val_images"),
                    "clean_exposures_per_source_per_epoch": exposure.get(
                        "clean_exposures_per_source_per_epoch"
                    ),
                    "epochs": arguments.get("epochs"),
                    "batch": arguments.get("batch"),
                    "freeze": arguments.get("freeze"),
                    "seed": arguments.get("seed"),
                    "device": arguments.get("device"),
                    "amp": arguments.get("amp"),
                    "workers": arguments.get("workers"),
                    "mosaic": arguments.get("mosaic"),
                    "best_weights": training.get("best_weights"),
                    "best_weights_sha256": training.get("best_weights_sha256"),
                    "selection": training.get("selection"),
                }
            ],
            (
                "initialization",
                "train_images",
                "val_images",
                "clean_exposures_per_source_per_epoch",
                "epochs",
                "batch",
                "freeze",
                "seed",
                "device",
                "amp",
                "workers",
                "mosaic",
                "best_weights",
                "best_weights_sha256",
                "selection",
            ),
        )
    return {
        "paired_detection": paired_rows,
        "severity_detection": severity_rows,
        "paired_retention": paired_retention,
        "severity_retention": severity_retention,
    }


def _retention_table(rows: Sequence[Mapping[str, Any]], *, include_dataset: bool = False) -> str:
    headers = ["Condition"]
    if include_dataset:
        headers.append("Dataset")
    headers += [
        "M Base",
        "G Base",
        "M Clean FT",
        "G Clean FT",
        "M Drift FT",
        "G Drift FT",
        "U",
        "R",
    ]
    condition_labels = {
        "clean": "Clean",
        "program_A": "A",
        "program_B": "B",
        "mild": "Mild",
        "medium": "Medium",
        "severe": "Severe",
    }
    table_rows = []
    for row in rows:
        values = [
            condition_labels.get(row["condition"], row["condition"]),
        ]
        if include_dataset:
            values.append(row["dataset"])
        values += [
            _fmt(row["M_base"]),
            _signed(row["G_base"]),
            _fmt(row["M_clean_ft"]),
            _signed(row["G_clean_ft"]),
            _fmt(row["M_drift_ft"]),
            _signed(row["G_drift_ft"]),
            _signed(row["U"]),
            _signed(row["R"]),
        ]
        table_rows.append(values)
    return _md_table(headers, table_rows)


def _ap50_table(rows: Sequence[Mapping[str, Any]]) -> str:
    by_condition: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], {})[row["arm"]] = row
    headers = ["Condition", "Base", "Clean FT", "Drift FT"]
    table_rows = []
    for condition in REPORT_CONDITIONS:
        if condition not in by_condition:
            continue
        entries = by_condition[condition]
        table_rows.append(
            [
                {"clean": "Clean", "program_A": "A", "program_B": "B"}.get(condition, condition),
                _fmt(entries.get("base", {}).get("AP50_box")),
                _fmt(entries.get("clean_ft", {}).get("AP50_box")),
                _fmt(entries.get("drift_ft", {}).get("AP50_box")),
            ]
        )
    return _md_table(headers, table_rows)


def _physics_table(physics: Mapping[str, Any]) -> str:
    a = physics["programs"]["A"]
    b = physics["programs"]["B"]
    rows = [
        ("Heating duration (s)", a["heating_duration_s"], b["heating_duration_s"], _signed((b["heating_duration_s"] / a["heating_duration_s"] - 1.0) * 100.0, 1) + "%"),
        ("Hold lateral drift (nm)", a["hold_lateral_drift_nm"], b["hold_lateral_drift_nm"], _signed((b["hold_lateral_drift_nm"] / a["hold_lateral_drift_nm"] - 1.0) * 100.0, 1) + "%"),
        ("Hold-end 3D speed (nm/s)", a["hold_end_speed_nm_s"], b["hold_end_speed_nm_s"], _signed((b["hold_end_speed_nm_s"] / a["hold_end_speed_nm_s"] - 1.0) * 100.0, 1) + "%"),
        ("Scan-window endpoint XY (nm)", a["scan_window_endpoint_xy_nm"], b["scan_window_endpoint_xy_nm"], _signed((b["scan_window_endpoint_xy_nm"] / a["scan_window_endpoint_xy_nm"] - 1.0) * 100.0, 1) + "%"),
        ("Scan-window maximum XY (nm)", a["scan_window_max_xy_nm"], b["scan_window_max_xy_nm"], _signed((b["scan_window_max_xy_nm"] / a["scan_window_max_xy_nm"] - 1.0) * 100.0, 1) + "%"),
        ("Image-height RMSE (nm)", a["image_height_rmse_nm"], b["image_height_rmse_nm"], _signed((b["image_height_rmse_nm"] / a["image_height_rmse_nm"] - 1.0) * 100.0, 1) + "%"),
    ]
    return _md_table(
        ["Quantity", "Program A", "Program B", "B vs A"],
        [[name, _fmt(value_a, 4), _fmt(value_b, 4), change] for name, value_a, value_b, change in rows],
    )


def _caption(outputs: Mapping[str, Any], zoom_metadata: Optional[Mapping[str, Any]] = None) -> str:
    run_dir = outputs["run_dir"]
    manifest = outputs["paired_manifest"]
    assets = outputs["assets"]
    arms = assets.get("available_arms", [])
    fine_arm = "drift_ft" if "drift_ft" in arms else ("clean_ft" if "clean_ft" in arms else None)
    fine_label = {
        "drift_ft": "drift-fine-tuned (Drift FT)",
        "clean_ft": "clean-fine-tuned (Clean FT)",
    }.get(fine_arm, "fine-tuned")
    source_id = manifest["selected_display_source_id"]
    a_kept = manifest["condition_diagnostics"]["program_A"]["kept_objects"]
    a_total = manifest["condition_diagnostics"]["program_A"]["total_objects"]
    b_kept = manifest["condition_diagnostics"]["program_B"]["kept_objects"]
    b_total = manifest["condition_diagnostics"]["program_B"]["total_objects"]
    zoom = dict(zoom_metadata or {})
    crop = zoom.get("crop_xyxy_px", [0, 0, 240, 300])
    zoom_count = zoom.get("n_fully_contained_clean_objects", "the configured number of")
    caption = (
        f"**Figure 5. Detector response to a controlled thermal-drift replay (zoom, XY-only, row-wise).** "
        f"The top row is a {crop[2] - crop[0]} × {crop[3] - crop[1]} detector-pixel crop "
        f"(x {crop[0]}:{crop[2]}, y {crop[1]}:{crop[3]}) of the preselected source image "
        f"(ID {source_id}; the first test image with eight objects, two per class, and a 5% border margin). "
        f"The crop was selected by a rule independent of model performance: fully contain the most "
        f"clean reference objects with a 4 px margin, maximize object count and mean XY drift "
        f"magnitude, and break ties by top-left position. It contains {zoom_count} fully contained "
        f"objects. Filled masks are the transformed SimuScan hybrid-label polygons; dotted outlines "
        f"in (b, c) are the clean reference positions, so the thermal drift appears as the displacement "
        f"between outline and mask. The inset in (a) locates the crop in the full 512 × 512 frame. "
        f"(d, e) Predictions from the base and {fine_label} detectors on Program A at a fixed display "
        f"confidence of 0.50. (f) Paired box mAP@0.50:0.95 and the signed change from clean for the "
        f"base, matched clean-fine-tuned (Clean FT), and drift-fine-tuned (Drift FT) arms. Program A "
        f"retained {a_kept} of {a_total} labels after boundary clipping; Program B retained "
        f"{b_kept} of {b_total}. The full-frame version is Figure5_full; original Figures 1-4 keep "
        f"their numbering and the original diagnostic Figure 5 is retained in backup. The detector "
        f"replay is an XY-only, row-wise, 1000 nm field-of-view approximation; no nanometre-to-intensity "
        f"conversion was applied, and Z remains in the physical height experiment. The image-height "
        f"RMSE ordering of A and B does not by itself determine detection accuracy. The test split "
        f"contains 16 images and 128 clean objects; the results are exploratory from one run and one "
        f"training seed, and the original base checkpoint's training overlap with this test split is unknown."
    )
    return caption


def _full_frame_caption(fine_label: str, source_id: str) -> str:
    return (
        f"**Figure 5 (full-frame backup).** The earlier full-frame six-panel version of the detector "
        f"figure for source image {source_id}. The main Figure 5 is the zoomed, segmentation-mask "
        f"version with clean reference outlines. This backup is retained for audit and does not change "
        f"the image indices, predictions, or primary/secondary detection metrics. The full-frame figure "
        f"shows the base and {fine_label} predictions on Program A and the same paired detector "
        f"performance panel. Original Figures 1-4 and the original diagnostic Figure 5 remain preserved."
    )


def _report_markdown(
    config: BridgeConfig,
    run_id: str,
    outputs: Mapping[str, Any],
    tables: Mapping[str, Any],
    preservation: Mapping[str, Any],
) -> str:
    physics = outputs["physics"]
    verification = outputs["verification"]
    assets = outputs["assets"]
    paired_manifest = outputs["paired_manifest"]
    evaluation = outputs["evaluation"]
    training = outputs.get("training_record")
    arms = assets.get("available_arms", [])
    clean_available = "clean_ft" in arms
    retention_rows = tables["paired_retention"]
    a = physics["programs"]["A"]
    b = physics["programs"]["B"]

    lines = [
        f"# {TITLE}",
        "",
        f"**Run:** `{run_id}`  ",
        f"**Generated:** {utc_now()}  ",
        f"**Integration:** `{config.project_root.name}`  ",
        "",
        "## Central and downstream questions",
        "",
        f"- **Physics and imaging:** {CENTRAL_QUESTION}",
        f"- **Downstream measurement:** {DOWNSTREAM_QUESTION}",
        "",
        "The contribution is framed at three levels: Physics (the six-state thermal network "
        "and thermo-mechanical drift), Imaging (raster sampling converts drift into a "
        "time-smeared image), and Machine Learning (the detector is evaluated on labeled "
        "images replayed through the same model). The physics result is the primary result. "
        "The detector is a downstream measurement of an XY-only, row-wise approximation of "
        "the physically simulated deformation; it does not replace the height experiment.",
        "",
        "## Controlled physical comparison",
        "",
        _physics_table(physics),
        "",
        f"The A/B physical comparison was recomputed through the presentation package's public "
        f"forward API from the existing instrument, scan, and temperature-program inputs. Both "
        f"programs ramp from 25 °C to 45 °C, hold for 480 s, cool for 300 s, and recover for "
        f"900 s; each scan starts at hold onset and lasts 240 s. The heating-rate ratio is "
        f"{physics['programs']['B']['rate_ratio_to_A']:.15f}, matching the "
        f"{config.physics['expected_rate_ratio']:.15f} target. Program A and Program B differ "
        f"only in `heating_duration_s`; `name` is metadata. The common-mask residuals decompose "
        f"into lateral-only RMSE A {a['lateral_only_rmse_nm']:.6f} nm / B "
        f"{b['lateral_only_rmse_nm']:.6f} nm, vertical-only RMSE A "
        f"{a['vertical_only_rmse_nm']:.6f} nm / B {b['vertical_only_rmse_nm']:.6f} nm, and "
        f"cross-term MSE A {a['cross_term_mse_nm2']:.6f} nm² / B "
        f"{b['cross_term_mse_nm2']:.6f} nm². The decomposition is descriptive; it does not "
        f"establish a causal mechanism.",
        "",
        f"All {len(verification['verified_columns'])} shared fields match the imported "
        f"`a_b_metrics.csv` with maximum absolute difference "
        f"{max(verification['max_absolute_difference'].values()):.3g}.",
        "",
        "## Detector replay",
        "",
        f"- Source split: {paired_manifest['source_image_count']} test images, "
        f"{paired_manifest['source_clean_object_count']} clean objects; source split counts "
        f"were verified as train {assets['source_dataset']['split_image_counts']['train']}, "
        f"validation {assets['source_dataset']['split_image_counts']['val']}, and test "
        f"{assets['source_dataset']['split_image_counts']['test']}.",
        f"- The paired replay uses the same 240 s scan window for both programs. Detector rows "
        f"receive one timestamp each from the midpoint of the active trace line. The maximum "
        f"within-line XY deviation from that row-wise approximation was "
        f"{a['max_within_line_xy_deviation_detector_px']:.6f} px for A and "
        f"{b['max_within_line_xy_deviation_detector_px']:.6f} px for B at the declared "
        f"1000 nm / 512 px detector sampling.",
        f"- Pixel pitch: {config.replay['fov_width_nm']} nm over "
        f"{config.replay['detector_image_width_px']} px in x and "
        f"{config.replay['fov_height_nm']} nm over {config.replay['detector_image_height_px']} "
        f"px in y. The constant scan-start displacement is removed for the image replay; the "
        f"absolute displacement is retained in the trajectory export.",
        f"- Labels were parsed from the hybrid `class cx cy w h x1 y1 x2 y2 ...` format, the "
        f"polygons were used after the bounding box, edges were densified with the existing "
        f"2 px rule, transformed, clipped, and detection boxes were derived with the same "
        f"procedure for clean and drifted images. The class mapping was verified against the "
        f"source dataset and the base checkpoint: "
        f"{', '.join(f'{source} -> {target}' for source, target in assets['class_mapping']['semantic_pairs'].items())}.",
        f"- Program A retained {paired_manifest['condition_diagnostics']['program_A']['kept_objects']} "
        f"of {paired_manifest['condition_diagnostics']['program_A']['total_objects']} labels "
        f"after clipping; Program B retained "
        f"{paired_manifest['condition_diagnostics']['program_B']['kept_objects']} of "
        f"{paired_manifest['condition_diagnostics']['program_B']['total_objects']}. The A label "
        f"loss is part of the controlled replay and affects the evaluated object set.",
        f"- The display source is `{paired_manifest['selected_display_source_id']}`, selected by "
        f"the predeclared rule described in the caption. The fixed display confidence is "
        f"{config.replay['display_conf']}.",
        f"- Segmentation-format copies of the hybrid-label polygons are under the paired replay "
        f"`labels_seg` directories for visualization; the evaluator still uses the detection labels. "
        f"The main Figure 5 is a deterministic zoom crop of the selected image: the crop rule "
        f"maximizes fully contained clean reference objects and mean XY drift, independent of model "
        f"performance. Filled masks are transformed polygons; dotted clean reference outlines expose "
        f"the displacement. The full-frame version is `Figure5_full`, and the crop metadata is "
        f"`{config.relative_to_project(outputs['run_dir'] / 'figures' / 'Figure5_zoom_metadata.json')}`.",
        "",
        "## Detection result",
        "",
        f"Evaluator settings: imgsz {evaluation['settings']['imgsz']}, batch "
        f"{evaluation['settings']['batch']}, device {evaluation['settings']['device']}, "
        f"workers {evaluation['settings']['workers']}, conf {evaluation['settings']['conf']}, "
        f"iou {evaluation['settings']['iou']}, max_det {evaluation['settings']['max_det']}, "
        f"rect {evaluation['settings']['rect']}, half {evaluation['settings']['half']}, "
        f"split {evaluation['settings']['split']}. The historical evaluator used the "
        f"Ultralytics `val` method default `rect=True`; this is passed explicitly here. "
        f"No test-set threshold tuning was performed.",
        "",
        "Primary metric M(c) is dataset-level box mAP@0.50:0.95. G(c) = M(m, c) - M(m, clean), "
        "U(c) = M(Drift FT, c) - M(Clean FT, c), and R(c) = G(Drift FT, c) - G(Clean FT, c). "
        "Positive U means the drift arm is higher than the matched clean control on condition c; "
        "positive R means a smaller relative degradation (or larger relative gain) than the clean "
        "control. Without the Clean FT arm, U and R would be unidentified and a higher drifted "
        "score than Base alone would not establish improved retention.",
        "",
        _retention_table(retention_rows),
        "",
        "The same paired conditions for the secondary metric (box AP@IoU 0.50 averaged over "
        "classes) are:",
        "",
        _ap50_table(tables["paired_detection"]),
        "",
    ]
    if clean_available:
        clean_ret = next((row for row in retention_rows if row["condition"] == "clean"), {})
        b_ret = next((row for row in retention_rows if row["condition"] == "program_B"), {})
        a_ret = next((row for row in retention_rows if row["condition"] == "program_A"), {})
        lines += [
            f"The matched Clean FT control is available. On the clean replay it scores "
            f"{_fmt(clean_ret.get('M_clean_ft'))} versus {_fmt(clean_ret.get('M_drift_ft'))} for "
            f"Drift FT (U = {_signed(clean_ret.get('U'))}). On Program B, U = "
            f"{_signed(b_ret.get('U'))} and R = {_signed(b_ret.get('R'))}; on Program A, U = "
            f"{_signed(a_ret.get('U'))} and R = {_signed(a_ret.get('R'))}. These are descriptive "
            f"contrasts on 16 images, not an uncertainty-qualified estimate of retention. The "
            f"relative effect of drift augmentation is condition-dependent: it is positive on A "
            f"and negative on B in this run. The detector replay is XY-only, and image-height "
            f"RMSE (which includes Z) is not a detection predictor: A has higher image-height "
            f"RMSE than clean but higher detection mAP, while B has the highest image-height "
            f"RMSE and lower detection mAP than A. Program A also retains 120 of 128 labels, so "
            f"the A-condition object set is not identical to clean or B.",
            "",
        ]
    else:
        lines += [
            "The matched Clean FT control is not available in this run. The augmentation effect "
            "is therefore unidentified; a higher drifted score than Base alone does not establish "
            "improved retention.",
            "",
        ]
    lines += [
        "## Training arms",
        "",
        f"- **Base:** original `geometric.pt`, imported unchanged.",
        f"- **Drift FT:** pre-existing quick fine-tuned checkpoint, imported unchanged.",
        f"- **Clean FT:** {'newly trained in this run' if training else 'not available in this run'}.",
        "",
    ]
    if training:
        exposure = training["training_exposure"]
        arguments = training["arguments"]
        lines += [
            "Clean FT used the same initialization, 168-image training exposure per epoch "
            f"({exposure['clean_exposures_per_source_per_epoch']} clean exposures per each of "
            f"{exposure['source_image_count']} source train images), 16-image validation set, "
            f"{exposure['epochs']} epochs, imgsz {arguments['imgsz']}, batch {arguments['batch']}, "
            f"freeze {arguments['freeze']}, seed {arguments['seed']}, device {arguments['device']}, "
            f"AMP {arguments['amp']}, workers {arguments['workers']}, mosaic {arguments['mosaic']}, "
            f"and best.pt selection on the shared validation set. The training record is "
            f"`{config.relative_to_project(outputs['run_dir'] / 'clean_control' / 'training_record.json')}`.",
            "",
        ]
    lines += [
        "The historical Drift FT and the new Clean FT share source train IDs, validation set, "
        "optimizer-update count, seed, preprocessing, and checkpoint-selection rule. The A/B "
        "paired replay images were not used for training or model selection. The base "
        "checkpoint records training data at `./synthetic/dataset.yaml`; that training set is "
        "not present locally, so its overlap with this test split is unknown.",
        "",
        "## Limitations and scope",
        "",
        "- The detector regime is synthetic: 16 test images, one training seed for the new "
        "control, and a deterministic replay. It is exploratory, not a validated instrument "
        "benchmark.",
        "- The detector receives 8-bit SimuScan-like images deformed only in XY. No "
        "nanometre-to-intensity conversion was applied, and the physical Z residual is not "
        "part of the detector input.",
        "- Program A loses labels at the image boundary because its XY displacement is larger; "
        "the evaluated object set differs from clean and from Program B.",
        "- The base checkpoint's source training data are not included locally. Its overlap with "
        "the evaluation test split is unknown.",
        "- No formal paired uncertainty interval is reported. Resampling source IDs jointly "
        "and preserving repeated draws would be the appropriate next step; per-image AP "
        "averaging or treating drift variants as independent would be incorrect.",
        "- The historical severity benchmark is preserved separately. The controlled A/B "
        "conditions (program A and program B) are not mild/medium/severe and must not be "
        "described as such.",
        "- The local SimuScan-AFMtools repository has no `sys` module; the other local public "
        "checkpoints are segmentation (`seg`) models. The public combined segmentation checkpoint "
        "was run only as a diagnostic on source 000040 (see `SEGMENTATION_MODEL_CHECK.md`). It is "
        "not one of the detection arms and is not used for any detection metric. The local "
        "repository contains only the 20250922 geometric dataset; the real Bacillus/cocci/DNA "
        "public images are not present and Zenodo requests failed in this environment.",
        "",
        "## Provenance and reproducibility",
        "",
        f"- Physical verification against the imported `a_b_metrics.csv`: matched "
        f"{verification['matched']}.",
        f"- Class mapping verified: {assets['class_mapping']['verified']}.",
        f"- Historical severity re-evaluation comparison: "
        f"{'available' if outputs.get('historical') else 'not available'}.",
        f"- Original presentation manifest all-listed-files match: "
        f"{preservation['presentation_package']['all_listed_files_match']}; upstream "
        f"SimuScan clean at commit {preservation['upstream_simuscan']['commit']}. The "
        f"original temperature, sensor, XYZ, and matched reference/distorted-height figures "
        f"are covered by this manifest check and were not modified. The original package's "
        f"diagnostic Figure 5 (signed image error) is preserved without renumbering in the "
        f"companion notebook's backup section; the new main-talk Figure 5 is the detector "
        f"figure.",
        f"- Regenerate this report from validated outputs without retraining: "
        f"`python -m heat_bends_detection report --run-id {run_id}`.",
        "",
        "The extended main-talk companion notebook is at the integration root; it keeps original "
        "Figures 1-4 in the main sequence, adds the new Figure 5, and places the original "
        "diagnostic Figure 5 and the full severity table in backup. The run directory contains "
        "the machine-readable CSV/JSON outputs, `APPENDIX.md`, `FIGURE5_CAPTION.md`, "
        "`Figure5.png`/`.pdf`, the trajectory tables, and the run manifest.",
        "",
    ]
    return "\n".join(lines)


def _appendix_markdown(
    config: BridgeConfig,
    run_id: str,
    outputs: Mapping[str, Any],
    tables: Mapping[str, Any],
    preservation: Mapping[str, Any],
) -> str:
    physics = outputs["physics"]
    assets = outputs["assets"]
    training = outputs.get("training_record")
    severity_rows = tables["severity_retention"]
    lines = [
        f"# Appendix: diagnostics and full severity benchmark",
        "",
        f"**Run:** `{run_id}`",
        "",
        "This appendix is backup material. The controlled A/B conditions are not the severity "
        "benchmark; the full severity table is reported here separately.",
        "",
        "## Full randomized severity benchmark",
        "",
        _retention_table(severity_rows),
        "",
        "The historical severity benchmark was copied from the existing `simuscan_drift` "
        "randomized drift bank test subsets. It was re-evaluated with the same fixed evaluator "
        "settings. The clean and severity results reproduce the imported historical full-precision "
        "values for Base and Drift FT; the user-reported rounded values are retained as a separate "
        "cross-check in `tables/historical_crosscheck.csv`.",
        "",
        "## Residual decomposition",
        "",
        _md_table(
            ["Program", "XY-only RMSE (nm)", "Z-only RMSE (nm)", "Cross-term MSE (nm²)", "Combined RMSE (nm)", "Decomposition residual (nm²)"],
            [
                [
                    row,
                    _fmt(physics["programs"][row]["lateral_only_rmse_nm"], 6),
                    _fmt(physics["programs"][row]["vertical_only_rmse_nm"], 6),
                    _fmt(physics["programs"][row]["cross_term_mse_nm2"], 6),
                    _fmt(physics["programs"][row]["combined_rmse_nm"], 6),
                    f"{physics['programs'][row]['decomposition_residual_nm2']:.3g}",
                ]
                for row in ("A", "B")
            ],
        ),
        "",
        "## Within-line approximation and trajectory checks",
        "",
        _md_table(
            ["Program", "Max within-line XY (nm)", "Max within-line XY (px)", "Median within-line XY (px)"],
            [
                [
                    row,
                    _fmt(physics["programs"][row]["max_within_line_xy_deviation_nm"], 6),
                    _fmt(physics["programs"][row]["max_within_line_xy_deviation_detector_px"], 6),
                    _fmt(physics["programs"][row]["median_within_line_xy_deviation_detector_px"], 6),
                ]
                for row in ("A", "B")
            ],
        ),
        "",
        "Trajectory tables are written at the native 1 s temperature-program output grid. The "
        "trajectory metadata records time origin, absolute and scan-relative displacement "
        "references, units, scan geometry, source hashes, and environment. The physical scan "
        "row-midpoint times are reproduced from the actual acquisition schedule.",
        "",
        "## Sensor and temperature summary",
        "",
        _md_table(
            ["Program", "Stage at hold start (°C)", "Stage at hold end (°C)", "Holder mean at hold start (°C)", "Holder mean at hold end (°C)", "Frame at hold end (°C)", "Scanner at hold end (°C)", "Sensor noise RMS (°C)"],
            [
                [
                    row["program_id"],
                    _fmt(row["stage_hold_start_C"], 4),
                    _fmt(row["stage_hold_end_C"], 4),
                    _fmt(row["holder_mean_hold_start_C"], 4),
                    _fmt(row["holder_mean_hold_end_C"], 4),
                    _fmt(row["frame_hold_end_C"], 4),
                    _fmt(row["scanner_hold_end_C"], 4),
                    _fmt(row["sensor_noise_rms_C"], 5),
                ]
                for row in outputs.get("temperature_rows", [])
            ],
        ),
        "",
        "## Clean control training",
        "",
    ]
    if training:
        exposure = training["training_exposure"]
        arguments = training["arguments"]
        lines += [
            f"Initialization: `{training['initialization']}` (SHA-256 "
            f"`{training['initialization_sha256']}`). Training data: "
            f"`{training['training_data']}`. Train images {exposure['train_images']}, "
            f"validation images {exposure['val_images']}, clean exposures per source per epoch "
            f"{exposure['clean_exposures_per_source_per_epoch']}, epochs {exposure['epochs']}, "
            f"batch {arguments['batch']}, freeze {arguments['freeze']}, seed {arguments['seed']}, "
            f"device {arguments['device']}, AMP {arguments['amp']}, workers {arguments['workers']}, "
            f"mosaic {arguments['mosaic']}. Best weights: `{training['best_weights']}` "
            f"(SHA-256 `{training['best_weights_sha256']}`). Selection: {training['selection']}.",
            "",
        ]
    else:
        lines += ["Clean FT was not trained in this run.", ""]
    lines += [
        "The raw Ultralytics training plots and `args.yaml` are pruned to keep this extension "
        "small and to avoid retaining resolved trainer paths. The checkpoint's internal metadata "
        "may still contain the trainer's resolved save path; the integration's own configuration, "
        "training record, assets, trajectories, report, and manifest use relative paths. The "
        "`results.csv` table and the best/last weights are retained.",
        "",
        "## Figure 5 zoom and segmentation-label masks",
        "",
    ]
    zoom_path = outputs["run_dir"] / "figures" / "Figure5_zoom_metadata.json"
    if zoom_path.is_file():
        zoom = read_json(zoom_path)
        lines += [
            f"The main Figure 5 uses the crop `{zoom['crop_xyxy_px']}` of source image "
            f"`{zoom['source_image_id']}`, with {zoom['n_fully_contained_clean_objects']} fully "
            f"contained clean objects. Rule: {zoom['rule']} Candidate grid: "
            f"{zoom['candidate_grid_px']} px; object margin: {zoom['object_margin_px']} px; "
            f"minimum objects: {zoom['min_objects']}. Mean XY drift over the crop rows is "
            f"{_fmt(zoom['mean_drift_A_px'], 3)} px for A and {_fmt(zoom['mean_drift_B_px'], 3)} px "
            f"for B. The filled masks are the transformed SimuScan hybrid-label polygons; the dotted "
            f"outlines are the clean reference positions. The full-frame backup is `Figure5_full`.",
            "",
        ]
    else:
        lines += ["Zoom metadata not available in this run.", ""]
    lines += [
        "Segmentation-format labels are additional copies of the transformed hybrid polygons; "
        "the evaluator uses the detection labels under `labels/test`. The model predictions in "
        "Figure 5 remain detection boxes, not segmentation metrics.",
        "",
    ]
    segmentation_check = outputs.get("segmentation_check")
    if segmentation_check:
        check_rows = []
        for condition, payload in segmentation_check["conditions"].items():
            check_rows.append(
                [
                    condition,
                    payload["n_predictions"],
                    payload["n_geometry_predictions"],
                    payload["n_non_geometry_predictions"],
                    str(payload["class_counts"]),
                ]
            )
        lines += [
            "## Public SimuScan segmentation checkpoint check",
            "",
            f"Checkpoint: `{segmentation_check['segmentation_model']['logical_path']}` "
            f"(task `{segmentation_check['segmentation_model']['task']}`). This is a "
            f"visualization-only check at confidence {segmentation_check['settings']['conf']}; "
            "it is not one of the detection arms and is not used for any mAP value. Training "
            "overlap with the local geometric test split is unknown. The combined checkpoint "
            "misses `rectangle`, adds duplicates, and emits `circularDNA` false positives; the "
            "main Figure 5 therefore uses ground-truth hybrid-label polygons.",
            "",
            _md_table(
                ["Condition", "Predictions", "Geometry-class predictions", "Non-geometry", "Class counts"],
                check_rows,
            ),
            "",
            f"Diagnostic figure: `{segmentation_check['figure']}`. The second local public "
            f"checkpoint `{segmentation_check['biological_model']['logical_path']}` is a "
            f"bacillus/cocos segmentation model and is not applicable to the geometric dataset.",
            "",
            "The local SimuScan-AFMtools repository contains only the 20250922 geometric dataset; "
            "the real Bacillus/cocci/DNA public images are not present locally and Zenodo requests "
            "failed in this environment. The local repository has no module named `sys`; the "
            "public checkpoints use `seg`.",
            "",
        ]
    else:
        lines += [
            "## Public SimuScan segmentation checkpoint check",
            "",
            "Not run in this run. The local repository has no `sys` module; the public checkpoints "
            "are segmentation (`seg`) models. The other public biological images are not local.",
            "",
        ]
    lines += [
        "## Condition diagnostics",
        "",
        _md_table(
            ["Condition", "Images", "Total objects", "Kept", "Dropped", "Clipped", "Out-of-domain sampling", "Valid sampling", "Max |dx| (px)", "Max |dy| (px)"],
            [
                [
                    name,
                    value["images"],
                    value["total_objects"],
                    value["kept_objects"],
                    value["dropped_objects"],
                    value["clipped_objects"],
                    _fmt(value["out_of_domain_sampling_fraction"], 5),
                    _fmt(value["valid_sampling_fraction"], 5),
                    _fmt(value["max_abs_dx_px"], 4),
                    _fmt(value["max_abs_dy_px"], 4),
                ]
                for name, value in outputs["paired_manifest"]["condition_diagnostics"].items()
            ],
        ),
        "",
        "## Original-artifact preservation",
        "",
        f"Presentation package manifest check: "
        f"{preservation['presentation_package']['files_checked']} files checked, "
        f"{len(preservation['presentation_package']['mismatches'])} mismatches. "
        f"Upstream SimuScan commit `{preservation['upstream_simuscan']['commit']}` with clean "
        f"working tree: {preservation['upstream_simuscan']['clean']}.",
        "",
        preservation["cache_note"],
        "",
        "## Source configuration",
        "",
        f"- Instrument: `{config.relative_to_project(config.instrument_path)}` "
        f"(SHA-256 `{sha256_file(config.instrument_path)}`).",
        f"- Base checkpoint: `{config.relative_to_project(config.base_weights_path)}` "
        f"(SHA-256 `{assets['arms']['base']['sha256']}`).",
        f"- Scan: `{config.relative_to_project(config.scan_path)}`.",
        f"- Program A: `{config.relative_to_project(config.program_a_path)}`.",
        f"- Program B: `{config.relative_to_project(config.program_b_path)}`.",
        f"- The actual Phase 1 XYZ coupling matrix and six-state time constants are copied into "
        f"`physics/model_configuration_summary.json`; they were read from the presentation "
        f"configs, not inferred from headline results.",
        "",
    ]
    return "\n".join(lines)


def _artifact_entry(
    config: BridgeConfig,
    path: Path,
    origin: str,
    description: str,
) -> Dict[str, Any]:
    return {
        "path": config.relative_to_project(path),
        "sha256": sha256_file(path) if path.is_file() else None,
        "size_bytes": int(path.stat().st_size) if path.is_file() else None,
        "origin": origin,
        "description": description,
    }


def _build_run_manifest(
    config: BridgeConfig,
    run_id: str,
    outputs: Mapping[str, Any],
    preservation: Mapping[str, Any],
    figure_paths: Mapping[str, Path],
    caption_path: Path,
    full_caption_path: Path,
    report_path: Path,
    appendix_path: Path,
    tables_dir: Path,
) -> Dict[str, Any]:
    run_dir = outputs["run_dir"]
    assets = outputs["assets"]
    training = outputs.get("training_record")
    report_paths: List[Tuple[Path, str, str]] = [
        (run_dir / "assets.json", "newly_computed_in_this_run", "Checkpoint, class-mapping, and split metadata."),
        (run_dir / "physics" / "ab_metrics.json", "newly_computed_in_this_run", "A/B physical metrics."),
        (run_dir / "physics" / "verification.json", "newly_computed_in_this_run", "Comparison to the imported A/B metrics."),
        (run_dir / "physics" / "model_configuration_summary.json", "read_from_presentation_package_configs", "Actual forward-model configuration."),
        (run_dir / "trajectories" / "trajectory_metadata.json", "newly_computed_in_this_run", "Trajectory export metadata."),
        (run_dir / "paired_ab" / "manifest.json", "newly_computed_in_this_run", "Paired clean/A/B dataset manifest."),
        (run_dir / "paired_ab" / "row_schedule.csv", "newly_computed_in_this_run", "Detector-row timestamps and shifts."),
        (run_dir / "severity" / "manifest.json", "copied_from_existing_benchmark", "Separate historical severity benchmark copy."),
        (run_dir / "evaluation" / "detection_metrics.json", "newly_computed_in_this_run", "Detection metrics, evaluator settings, and arm metadata."),
        (run_dir / "evaluation" / "predictions.json", "newly_computed_in_this_run", "Display predictions for the selected source image."),
        (run_dir / "evaluation" / "historical_crosscheck.json", "newly_computed_in_this_run", "Cross-check against imported and user-reported historical values."),
        (run_dir / "preservation.json", "newly_computed_in_this_run", "Original-artifact preservation check."),
    ]
    if training:
        report_paths += [
            (run_dir / "clean_control" / "training_record.json", "newly_trained_in_this_run", "Matched clean-control training record."),
            (Path(training["best_weights"]) if Path(training["best_weights"]).is_absolute() else config.project_root / training["best_weights"], "newly_trained_in_this_run", "Clean-control best checkpoint."),
        ]
        if training.get("results_csv"):
            report_paths.append(
                (
                    config.project_root / training["results_csv"],
                    "newly_trained_in_this_run",
                    "Clean-control per-epoch training results.",
                )
            )
    segmentation_check = outputs.get("segmentation_check")
    if segmentation_check:
        report_paths += [
            (run_dir / "segmentation_model_check.json", "newly_computed_in_this_run", "Visualization-only public segmentation checkpoint check."),
            (run_dir / "SEGMENTATION_MODEL_CHECK.md", "newly_computed_in_this_run", "Public segmentation checkpoint notes."),
            (run_dir / "figures" / "Segmentation_model_check.png", "newly_computed_in_this_run", "Public segmentation checkpoint diagnostic figure."),
        ]
    artifacts = [
        _artifact_entry(config, path, origin, description)
        for path, origin, description in report_paths
        if path.is_file()
    ]
    artifacts += [
        _artifact_entry(config, figure_paths["png"], "newly_computed_in_this_run", "Main zoomed Figure 5 with segmentation-label masks, PNG."),
        _artifact_entry(config, figure_paths["pdf"], "newly_computed_in_this_run", "Main zoomed Figure 5 with segmentation-label masks, PDF."),
        _artifact_entry(config, figure_paths["full_png"], "newly_computed_in_this_run", "Figure 5 full-frame backup, PNG."),
        _artifact_entry(config, figure_paths["full_pdf"], "newly_computed_in_this_run", "Figure 5 full-frame backup, PDF."),
        _artifact_entry(config, figure_paths["zoom_metadata"], "newly_computed_in_this_run", "Figure 5 zoom-crop selection metadata."),
        _artifact_entry(config, caption_path, "newly_computed_in_this_run", "Main Figure 5 caption."),
        _artifact_entry(config, full_caption_path, "newly_computed_in_this_run", "Full-frame backup caption."),
        _artifact_entry(config, report_path, "newly_computed_in_this_run", "Run report."),
        _artifact_entry(config, appendix_path, "newly_computed_in_this_run", "Backup appendix with full severity table and diagnostics."),
    ]
    for table_path in sorted(tables_dir.glob("*.csv")):
        artifacts.append(
            _artifact_entry(config, table_path, "newly_computed_in_this_run", "Report table.")
        )
    for optional_name, description in (
        ("TALK.md", "Four-cue talk script."),
        ("SPEAKER_NOTES.md", "Speaker notes."),
    ):
        optional = run_dir / optional_name
        if optional.is_file():
            artifacts.append(
                _artifact_entry(config, optional, "newly_computed_in_this_run", description)
            )
    readme = config.project_root / "README.md"
    if readme.is_file():
        artifacts.append(
            _artifact_entry(config, readme, "newly_computed_in_this_run", "Project README with exact commands and results.")
        )
    attribution = config.project_root / "ATTRIBUTION.md"
    if attribution.is_file():
        artifacts.append(
            _artifact_entry(config, attribution, "newly_computed_in_this_run", "Upstream attribution and data/license policy.")
        )
    companion = config.project_root / "When_Heat_Bends_the_Image_Detection_Companion.ipynb"
    if companion.is_file():
        artifacts.append(
            _artifact_entry(config, companion, "newly_computed_in_this_run", "Extended main-talk companion notebook with original Figures 1-4 and new Figure 5.")
        )

    manifest = {
        "title": TITLE,
        "run_id": run_id,
        "generated_at": utc_now(),
        "origins": {
            "newly_computed_in_this_run": (
                "A/B forward physics, trajectories, paired replay, detection metrics, figures, "
                "tables, and preservation checks produced by this run."
            ),
            "newly_trained_in_this_run": "Clean FT checkpoint and training record.",
            "imported_reference": (
                "Original presentation notebook/package outputs, base geometric.pt, historical "
                "Drift FT checkpoint, and historical severity benchmark."
            ),
            "user_reported_rounded": (
                "The rounded historical values quoted in the task prompt; retained only as a "
                "cross-check, not as computed results."
            ),
        },
        "central_question": CENTRAL_QUESTION,
        "downstream_question": DOWNSTREAM_QUESTION,
        "questions": {
            "physics_and_imaging": CENTRAL_QUESTION,
            "downstream_measurement": DOWNSTREAM_QUESTION,
        },
        "seeds": {
            "physics_sensor_seed": 2025,
            "clean_control_training_seed": int(config.training["seed"]),
            "replay": "deterministic; no random window, rotation, or severity multiplier",
        },
        "units": {
            "time": "s",
            "temperature": "degC",
            "displacement": "nm",
            "speed": "nm/s",
            "detector_pixel": "px",
            "detection_metric": "0-1 scale",
        },
        "available_arms": assets.get("available_arms", []),
        "arms": assets.get("arms", {}),
        "class_mapping": assets.get("class_mapping", {}),
        "datasets": {
            "source": assets.get("source_dataset", {}),
            "paired": {
                "root": config.relative_to_project(run_dir / "paired_ab"),
                "manifest_sha256": sha256_file(run_dir / "paired_ab" / "manifest.json"),
                "conditions": outputs["paired_manifest"].get("conditions", {}),
                "condition_diagnostics": outputs["paired_manifest"].get("condition_diagnostics", {}),
                "segmentation_labels": outputs["paired_manifest"].get("segmentation_labels", {}),
            },
            "severity": {
                "root": config.relative_to_project(run_dir / "severity"),
                "manifest_sha256": sha256_file(run_dir / "severity" / "manifest.json")
                if (run_dir / "severity" / "manifest.json").is_file()
                else None,
                "note": "Historical randomized severity benchmark; separate from the controlled A/B replay.",
            },
        },
        "physics": {
            "verification": outputs["verification"]["matched"],
            "programs": outputs["physics"]["programs"],
            "expected_rate_ratio": config.physics["expected_rate_ratio"],
            "reused_public_api": "When Heat Bends the Image Phase 1 public forward API",
            "z_policy": "Z is retained in the physical height experiment; no nm-to-intensity conversion.",
        },
        "detector": {
            "settings": outputs["evaluation"]["settings"],
            "metric_definitions": outputs["evaluation"]["settings"].get("metric_definitions", {}),
            "paired_retention": metrics.build_retention_rows(
                outputs["evaluation"], "paired", REPORT_CONDITIONS
            ),
            "severity_retention": metrics.build_retention_rows(
                outputs["evaluation"], "severity", SEVERITY_CONDITIONS
            ),
            "test_set_used_for_selection": False,
            "test_set_used_for_threshold_tuning": False,
        },
        "clean_control": training,
        "public_segmentation_check": segmentation_check,
        "figure5": {
            "main_png": config.relative_to_project(figure_paths["png"]),
            "main_pdf": config.relative_to_project(figure_paths["pdf"]),
            "full_backup_png": config.relative_to_project(figure_paths["full_png"]),
            "full_backup_pdf": config.relative_to_project(figure_paths["full_pdf"]),
            "zoom_metadata": config.relative_to_project(figure_paths["zoom_metadata"]),
            "caption": config.relative_to_project(caption_path),
            "full_backup_caption": config.relative_to_project(full_caption_path),
        },
        "historical_reference": {
            "local_historical_eval": config.relative_to_project(config.existing_severity_eval),
            "reported_rounded_file": "configs/historical_reference.yaml",
            "crosscheck": outputs.get("historical"),
        },
        "source_revisions": {
            "presentation_notebook_sha256": sha256_file(config.original_notebook_path),
            "presentation_manifest_sha256": sha256_file(config.presentation_root / "MANIFEST.json"),
            "simuscan_upstream_commit": _git_information(config.simuscan_root).get("commit"),
            "simuscan_drift_git": _git_information(config.simuscan_drift_root).get("commit"),
            "integration_code_snapshot_sha256": _code_snapshot_sha256(config),
            "integration_git": _git_information(config.project_root).get("commit"),
        },
        "preservation": preservation,
        "artifacts": artifacts,
        "report_generated_without_retraining": True,
        "report_command": f"python -m heat_bends_detection report --run-id {run_id}",
        "limitations": [
            "Synthetic AFM-style data; no physical AFM validation.",
            "16 test images, one new-control training seed, and one deterministic replay.",
            "No formal paired uncertainty interval.",
            "Program A loses labels at the image boundary; the evaluated object set differs from clean.",
            "The base checkpoint training overlap with the evaluation test split is unknown.",
            "The detector replay is XY-only and row-wise; Z is not applied to SimuScan intensity.",
        ],
        "data_policy": (
            "Upstream datasets and weights are referenced, not copied into this integration by "
            "default. Derived evaluation images, labels, and the newly trained clean-control "
            "checkpoint are local audit artifacts. The upstream SimuScan repository is CC BY 4.0; "
            "Ultralytics checkpoint metadata internally reports AGPL-3.0. Check upstream terms "
            "before redistribution."
        ),
        "environment": _environment_summary(),
    }
    return manifest


def _environment_summary() -> Dict[str, Any]:
    from .utils import environment_snapshot

    return environment_snapshot()


def render_report(config: BridgeConfig, run_id: str) -> Dict[str, Path]:
    outputs = _load_outputs(config, run_id)
    run_dir = outputs["run_dir"]
    tables_dir = run_dir / "tables"
    tables = _write_tables(config, run_id, outputs, tables_dir)
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Keep the optional public segmentation diagnostic figure; the figure
    # renderer overwrites the Figure 5 main, backup, and zoom metadata files.
    figure_paths = render_figure5(config, run_id, output_dir=figures_dir)
    zoom_metadata = read_json(figure_paths["zoom_metadata"])
    caption_path = run_dir / "FIGURE5_CAPTION.md"
    caption_path.write_text(_caption(outputs, zoom_metadata) + "\n", encoding="utf-8")
    full_caption_path = run_dir / "FIGURE5_FULL_CAPTION.md"
    assets = outputs["assets"]
    arms = assets.get("available_arms", [])
    fine_arm = "drift_ft" if "drift_ft" in arms else ("clean_ft" if "clean_ft" in arms else None)
    full_caption_path.write_text(
        _full_frame_caption(
            {
                "drift_ft": "drift-fine-tuned (Drift FT)",
                "clean_ft": "clean-fine-tuned (Clean FT)",
            }.get(fine_arm, "fine-tuned"),
            str(outputs["paired_manifest"]["selected_display_source_id"]),
        )
        + "\n",
        encoding="utf-8",
    )
    preservation = build_preservation(config, run_id)
    report_path = run_dir / "REPORT.md"
    report_path.write_text(
        _report_markdown(config, run_id, outputs, tables, preservation),
        encoding="utf-8",
    )
    appendix_path = run_dir / "APPENDIX.md"
    appendix_path.write_text(
        _appendix_markdown(config, run_id, outputs, tables, preservation),
        encoding="utf-8",
    )
    manifest = _build_run_manifest(
        config,
        run_id,
        outputs,
        preservation,
        figure_paths,
        caption_path,
        full_caption_path,
        report_path,
        appendix_path,
        tables_dir,
    )
    write_json(run_dir / "manifest.json", manifest)
    return {
        "report": report_path,
        "appendix": appendix_path,
        "caption": caption_path,
        "full_caption": full_caption_path,
        "manifest": run_dir / "manifest.json",
        "figure_png": figure_paths["png"],
        "figure_pdf": figure_paths["pdf"],
        "figure_full_png": figure_paths["full_png"],
        "figure_full_pdf": figure_paths["full_pdf"],
        "zoom_metadata": figure_paths["zoom_metadata"],
    }
