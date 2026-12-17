import json

from simuscan_drift.reporting import write_reports


def test_write_reports(work_dir):
    payload = {
        "generated_at": "2026-12-17T00:00:00+00:00",
        "data_dir": "dataset",
        "imgsz": 256,
        "device": "cpu",
        "weights": {
            "base": {
                "path": "base.pt",
                "subsets": {
                    "test_clean": {"metrics": {"metrics/mAP50-95(M)": 0.5}},
                    "test_drift_medium": {"metrics": {"metrics/mAP50-95(M)": 0.3}},
                },
            },
            "tuned": {
                "path": "tuned.pt",
                "subsets": {
                    "test_clean": {"metrics": {"metrics/mAP50-95(M)": 0.52}},
                    "test_drift_medium": {"metrics": {"metrics/mAP50-95(M)": 0.41}},
                },
            },
        },
    }
    paths = write_reports(payload, work_dir)
    assert paths["json"].is_file()
    assert paths["csv"].is_file()
    assert paths["markdown"].is_file()
    report = paths["markdown"].read_text(encoding="utf-8")
    assert "base" in report and "tuned" in report
    assert "0.4100" in report
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert (
        data["weights"]["tuned"]["subsets"]["test_drift_medium"]["metrics"][
            "metrics/mAP50-95(M)"
        ]
        == 0.41
    )
    assert "Change relative to clean test set" in report
    assert "Fine-tuned minus base" in report


def test_write_reports_with_error(work_dir):
    payload = {
        "generated_at": "2026-12-17T00:00:00+00:00",
        "data_dir": "dataset",
        "imgsz": 256,
        "device": "cpu",
        "weights": {
            "broken": {
                "path": "missing.pt",
                "subsets": {"test_clean": {"error": "Weight file not found"}},
            }
        },
    }
    paths = write_reports(payload, work_dir)
    report = paths["markdown"].read_text(encoding="utf-8")
    assert "Weight file not found" in report
    assert "No successful evaluations" in report
