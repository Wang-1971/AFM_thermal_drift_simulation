from simuscan_drift.demo import run_demo


def test_demo_outputs(work_dir):
    out = run_demo(work_dir / "demo", seed=2025)
    assert (out / "overlay_comparison.png").is_file()
    assert (out / "dataset" / "test_drift_medium" / "images" / "test").is_dir()
    assert (out / "demo_manifest.json").is_file()
