from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

RUN_ID = "run_20261217_heat_bends_detection"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_final_artifacts_exist(final_run):
    for relative in (
        "REPORT.md",
        "APPENDIX.md",
        "FIGURE5_CAPTION.md",
        "TALK.md",
        "SPEAKER_NOTES.md",
        "manifest.json",
        "preservation.json",
        "FIGURE5_FULL_CAPTION.md",
        "SEGMENTATION_MODEL_CHECK.md",
        "segmentation_model_check.json",
        "figures/Figure5.png",
        "figures/Figure5.pdf",
        "figures/Figure5_full.png",
        "figures/Figure5_full.pdf",
        "figures/Figure5_zoom_metadata.json",
        "figures/Segmentation_model_check.png",
        "tables/retention_metrics_paired.csv",
        "tables/retention_metrics_severity.csv",
        "tables/detection_metrics_paired.csv",
        "tables/physics_ab_metrics.csv",
        "tables/physics_residual_decomposition.csv",
        "tables/clean_control_training.csv",
        "clean_control/train/quick/results.csv",
    ):
        assert (final_run / relative).is_file(), relative


def test_talk_is_within_requested_word_count(final_run):
    lines = (final_run / "TALK.md").read_text(encoding="utf-8").splitlines()
    spoken = [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("**")
    ]
    words = len(" ".join(spoken).split())
    assert 165 <= words <= 185, words
    assert "Why can a fixed surface still appear distorted" in " ".join(spoken)
    assert "A detector must be tested, not assumed." in " ".join(spoken)


def test_figure_file_and_caption(final_run):
    from PIL import Image

    png = final_run / "figures" / "Figure5.png"
    with Image.open(png) as image:
        width, height = image.size
    assert width >= 3000
    assert height >= 2000
    caption = (final_run / "FIGURE5_CAPTION.md").read_text(encoding="utf-8")
    assert "Figure 5." in caption
    assert "000040" in caption
    assert "zoom" in caption.lower()
    assert "clean reference" in caption
    assert "Figure5_full" in caption
    assert "0.50" in caption
    assert "Clean FT" in caption
    assert "Drift FT" in caption
    assert "XY-only" in caption
    assert "training overlap" in caption
    full_caption = (final_run / "FIGURE5_FULL_CAPTION.md").read_text(encoding="utf-8")
    assert "full-frame backup" in full_caption.lower()
    zoom = _read_json(final_run / "figures" / "Figure5_zoom_metadata.json")
    assert zoom["crop_xyxy_px"] == [0, 40, 240, 340]
    assert zoom["source_image_id"] == "000040"
    assert zoom["n_fully_contained_clean_objects"] == 5


def test_manifest_traceability(final_run):
    manifest = _read_json(final_run / "manifest.json")
    assert manifest["physics"]["verification"] is True
    assert "clean_ft" in manifest["available_arms"]
    assert manifest["detector"]["test_set_used_for_selection"] is False
    assert manifest["detector"]["test_set_used_for_threshold_tuning"] is False
    assert manifest["report_generated_without_retraining"] is True
    assert manifest["source_revisions"]["presentation_notebook_sha256"] == (
        "557dfa50f1bf4101c1c742c117035af4bbb4f87f6004477e47f86c376cb56d16"
    )
    assert manifest["preservation"]["no_original_files_written"] is True
    assert manifest["source_revisions"]["simuscan_upstream_commit"] == (
        "dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3"
    )
    assert manifest["figure5"]["full_backup_png"].endswith("Figure5_full.png")
    assert manifest["figure5"]["zoom_metadata"].endswith("Figure5_zoom_metadata.json")
    assert manifest["datasets"]["paired"]["segmentation_labels"]["clean"].endswith("labels_seg/test")
    assert manifest["public_segmentation_check"]["used_for_detection_metrics"] is False
    for artifact in manifest["artifacts"]:
        path = Path(__file__).resolve().parents[1] / artifact["path"]
        assert path.is_file(), artifact["path"]
        if artifact["sha256"]:
            from heat_bends_detection.utils import sha256_file

            assert sha256_file(path) == artifact["sha256"]


def test_report_and_provenance_text_use_relative_paths(final_run):
    from heat_bends_detection.utils import read_yaml

    candidates = [
        "When_Heat_Bends_the_Image_Detection_Companion.ipynb",
        "REPORT.md",
        "APPENDIX.md",
        "FIGURE5_CAPTION.md",
        "TALK.md",
        "SPEAKER_NOTES.md",
        "manifest.json",
        "preservation.json",
        "assets.json",
        "physics/ab_metrics.json",
        "physics/verification.json",
        "physics/model_configuration_summary.json",
        "physics/physics_environment.json",
        "trajectories/trajectory_metadata.json",
        "paired_ab/manifest.json",
        "evaluation/detection_metrics.json",
        "evaluation/predictions.json",
        "evaluation/historical_crosscheck.json",
        "clean_control/training_record.json",
        "clean_control/dataset/manifest.json",
        "severity/manifest.json",
        "figures/Figure5_zoom_metadata.json",
        "SEGMENTATION_MODEL_CHECK.md",
        "segmentation_model_check.json",
    ]
    candidates += [str(path.relative_to(final_run)) for path in (final_run / "tables").glob("*.csv")]
    project_root = Path(__file__).resolve().parents[1]
    for relative in ("README.md", "ATTRIBUTION.md"):
        if (project_root / relative).is_file():
            candidates.append(relative)
    for relative in candidates:
        path = (
            project_root / relative
            if relative in {"README.md", "ATTRIBUTION.md", "When_Heat_Bends_the_Image_Detection_Companion.ipynb"}
            else final_run / relative
        )
        text = path.read_text(encoding="utf-8")
        assert "C:\\" not in text, relative
        assert "C:/" not in text, relative
        assert "/Users/" not in text, relative


def test_companion_notebook_keeps_original_figures_and_adds_new_figure(final_run):
    project_root = Path(__file__).resolve().parents[1]
    path = project_root / "When_Heat_Bends_the_Image_Detection_Companion.ipynb"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    text = "\n".join("".join(cell.get("source", [])) for cell in data["cells"])
    assert "00_hero.png" in text
    assert "01_programs_thermal_sensors.png" in text
    assert "02_pixel_timing_decomposition.png" in text
    assert "03_reference_A_B_images.png" in text
    assert "04_difference_maps.png" in text
    assert "Figure 5 (new)" in text
    assert "Figure 5 (backup)" in text or "diagnostic Figure 5" in text
    assert "Figure5_full" in text
    assert "Segmentation_model_check.png" in text
    assert "retention_metrics_paired.csv" in text
    assert "181 words" in text
    assert "C:\\" not in text


def test_selected_source_and_class_counts(final_run):
    manifest = _read_json(final_run / "paired_ab" / "manifest.json")
    assert manifest["selected_display_source_id"] == "000040"
    assert manifest["selected_display_source_id"] in manifest["source_image_ids"]
    assert manifest["source_image_count"] == 16
    assert manifest["source_clean_object_count"] == 128
    assert manifest["class_map"] == {"0": 1, "1": 3, "2": 0, "3": 2}


def test_retention_values_trace_to_tables_and_talk(final_run):
    evaluation = _read_json(final_run / "evaluation" / "detection_metrics.json")
    assert evaluation["settings"]["rect"] is True
    assert evaluation["results"]["paired"]["clean_ft"]["clean"]["mAP50_95_box"] == pytest.approx(
        0.8531718710496825, abs=1e-12
    )
    assert evaluation["results"]["paired"]["drift_ft"]["clean"]["mAP50_95_box"] == pytest.approx(
        0.8582271701088718, abs=1e-12
    )
    with (final_run / "tables" / "retention_metrics_paired.csv").open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        rows = {row["condition"]: row for row in csv.DictReader(handle)}
    assert float(rows["program_B"]["R"]) == pytest.approx(-0.0207, abs=0.0001)
    assert float(rows["program_B"]["U"]) == pytest.approx(-0.0157, abs=0.0001)
    talk = (final_run / "TALK.md").read_text(encoding="utf-8")
    assert "0.853" in talk
    assert "0.858" in talk
    assert "0.021" in talk
    assert "0.7004" in talk


def test_historical_crosscheck_and_control(final_run):
    crosscheck = _read_json(final_run / "evaluation" / "historical_crosscheck.json")
    assert crosscheck["available"] is True
    for row in crosscheck["rows"]:
        assert row["absolute_difference"] == pytest.approx(0.0, abs=1e-12)
    training = _read_json(final_run / "clean_control" / "training_record.json")
    assert training["training_exposure"]["train_images"] == 168
    assert training["training_exposure"]["val_images"] == 16
    assert training["training_exposure"]["clean_exposures_per_source_per_epoch"] == 3
    assert training["arguments"] == {
        "epochs": 3,
        "imgsz": 256,
        "batch": 8,
        "freeze": 10,
        "seed": 2025,
        "device": "cpu",
        "amp": False,
        "workers": 0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "deterministic": True,
        "cache": False,
        "plots": True,
    }
    weights = Path(__file__).resolve().parents[1] / training["best_weights"]
    assert weights.is_file()
    assert (Path(__file__).resolve().parents[1] / training["results_csv"]).is_file()


def test_preservation_manifest(final_run):
    preservation = _read_json(final_run / "preservation.json")
    assert preservation["no_original_files_written"] is True
    assert preservation["presentation_package"]["all_listed_files_match"] is True
    assert preservation["presentation_package"]["files_checked"] > 0
    assert preservation["presentation_package"]["notebook_matches_known"] is True
    assert preservation["upstream_simuscan"]["clean"] is True
    assert preservation["upstream_simuscan"]["commit"] == (
        "dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3"
    )
    assert preservation["known_before"]["presentation_notebook_sha256"] == (
        "557dfa50f1bf4101c1c742c117035af4bbb4f87f6004477e47f86c376cb56d16"
    )


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None,
    reason="torch-free report import is meaningful only when torch is absent",
)
def test_report_imports_without_torch():
    import heat_bends_detection.report  # noqa: F401
