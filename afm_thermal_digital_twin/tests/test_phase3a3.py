"""Verification tests for the Phase 3A.3 prior-aware update gate."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phase3_pipeline import Phase3ARunner
from src.phase3a2_cache import MeasurementHistoryCache
from src.phase3a2_measurement import make_measurement_history
from src.phase3a3_analysis import (
    _bootstrap_mean_ci,
    _cluster_bootstrap_mean_ci,
    _two_way_cluster_bootstrap_ci,
    accepted_window_summary,
    benefit_summary,
)
from src.phase3a3_config import load_phase3a3_config
from src.phase3a3_gate import apply_prior_gate, f1_predictive_innovation
from src.phase3a3_pipeline import Phase3A3Runner
from src.phase3a3_simulation import (
    build_phase3a3_groups,
    build_phase3a3_instruments,
)


ROOT = Path(__file__).resolve().parents[1]
A3 = ROOT / "results" / "phase3a3"


@pytest.fixture(scope="module")
def config():
    return load_phase3a3_config(ROOT)


@pytest.fixture(scope="module")
def mini_runner():
    """A single-instrument, single-group runner with isolated output path."""

    temp_root = ROOT / ".test_tmp" / f"phase3a3_{uuid.uuid4().hex}"
    temp_root.mkdir(parents=True, exist_ok=True)
    runner = Phase3A3Runner(ROOT, mode="pilot")
    runner.results_dir = temp_root
    instruments = build_phase3a3_instruments(
        runner.service, runner.a3config, split="development", n_instruments=1
    )
    runner.instruments = instruments
    runner._build_prior_table(instruments)
    runner.run_specs = build_phase3a3_groups(
        ROOT,
        runner.a3config,
        split="development",
        instruments=instruments,
        protocols=runner.protocols,
        n_groups=1,
    )
    runner.active_gate_specs = [("F3_prior_gate", "PG_innovation")]
    try:
        yield runner
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase3a3_config_and_frozen_design(config):
    assert config.primary["category"] == "run_to_run"
    assert config.primary["measurement"] == "primary"
    assert config.primary["levels"] == ["matched", "weak", "nominal", "stronger"]
    assert config.primary["level_weights"] == [0.25, 0.25, 0.25, 0.25]
    assert config.protocols["development"] == ("P1", "P2", "P3", "P4", "P6")
    assert config.protocols["evaluation"] == ("E1", "E2", "E3", "E4", "E5")
    assert config.protocols["prior"] == ("P1", "P2", "P3", "P6")
    design = json.loads((A3 / "design_frozen.json").read_text(encoding="utf-8"))
    assert design["selected_gate_rule"] == "PG_innovation"
    assert design["selected_candidate"] == "F3_prior_gate"
    assert design["evaluation_design"]["n_groups"] == 30
    assert design["evaluation_design"]["n_instruments"] == 6
    assert design["evaluation_design"]["augmented"] is False
    manifest = json.loads((A3 / "frozen_manifest.json").read_text(encoding="utf-8"))
    assert manifest["design_sha256"] == _sha256(A3 / "design_frozen.json")
    for relative, expected in manifest["frozen_files"].items():
        assert _sha256(ROOT / relative) == expected, relative


def test_phase3a3_measurement_release_single_contrast_and_shared_reference(mini_runner):
    evaluation = pd.read_csv(A3 / "evaluation" / "evaluation_metrics.csv")
    frame = evaluation[
        (evaluation["experiment"] == "stability")
        & (evaluation["measurement_role"] == "primary")
        & (evaluation["strategy"] == "F3_prior_gate")
    ]
    point = evaluation[
        (evaluation["experiment"] == "stability")
        & (evaluation["measurement_role"] == "auxiliary")
        & (evaluation["strategy"] == "F3_prior_gate")
    ]
    assert frame["n_released_observations"].eq(2).all()
    assert frame["n_independent_contrasts"].eq(1).all()
    assert frame["f1_innovation_dof"].eq(2).all()
    assert frame["f1_innovation_noise_variance_estimated"].eq(False).all()
    assert frame["f1_innovation_residual_dof_identifiable"].eq(False).all()
    assert point["n_released_observations"].eq(24).all()
    assert point["n_independent_contrasts"].eq(24).all()
    assert point["f1_innovation_dof"].eq(48).all()
    assert point["f1_innovation_residual_dof_identifiable"].eq(True).all()
    # Release boundary and shared-reference covariance for the primary frame.
    run = mini_runner.run_specs[0]
    truth = run.truth
    measurement = make_measurement_history(
        truth,
        mini_runner.config.measurement_primary,
        t0_s=mini_runner.config.t0_s,
        sample_seed=7,
        reference_seed=11,
    )
    used = measurement.records[measurement.records["used"]]
    assert (used["release_time_s"] <= mini_runner.config.t0_s + 1.0e-12).all()
    assert measurement.summary["n_released_observations"] == 2
    assert measurement.summary["n_independent_contrasts"] == 1
    covariance = measurement.a1_history.covariance_x_nm2
    sample_sigma = float(mini_runner.config.measurement_primary.sample_noise_std_nm[0])
    reference_sigma = float(mini_runner.config.measurement_primary.reference_noise_std_nm)
    expected = np.diag(np.full(2, sample_sigma**2)) + reference_sigma**2 * np.ones((2, 2))
    np.testing.assert_allclose(covariance, expected)
    np.testing.assert_array_equal(
        measurement.a1_history.z_axis_nuisance, np.ones((2, 1))
    )


def test_phase3a3_gate_rejection_equals_f1_and_accepted_subset(mini_runner):
    evaluation = pd.read_csv(A3 / "evaluation" / "evaluation_metrics.csv")
    selected = evaluation[
        (evaluation["experiment"] == "stability")
        & (evaluation["measurement_role"] == "primary")
        & (evaluation["strategy"] == "F3_prior_gate")
    ]
    base = evaluation[
        (evaluation["experiment"] == "stability")
        & (evaluation["measurement_role"] == "primary")
        & (evaluation["strategy"] == "F1_prior")
    ][["group_id", "run_id", "measurement_name", "pixel_rmse_xy_nm", "a_issued"]].rename(
        columns={"pixel_rmse_xy_nm": "f1_rmse", "a_issued": "f1_a_issued"}
    )
    merged = selected.merge(
        base, on=["group_id", "run_id", "measurement_name"], how="inner"
    )
    rejected = merged[merged["fallback"].astype(bool)]
    assert len(rejected) > 0
    np.testing.assert_allclose(rejected["pixel_rmse_xy_nm"], rejected["f1_rmse"], atol=0.0)
    np.testing.assert_allclose(rejected["a_issued"], rejected["f1_a_issued"], atol=0.0)
    accepted = merged[~merged["fallback"].astype(bool)]
    assert len(accepted) > 0
    assert (accepted["f1_innovation_p_value"] <= 0.05).all()
    assert (accepted["f3_accepted_before_gate"] == True).all()  # noqa: E712
    # Weak-excitation and observation-age ablations in the development pilot.
    pilot = pd.read_csv(A3 / "pilot" / "pilot_stability_metrics.csv")
    gates = pilot[pilot["strategy"] == "PG_combined_excitation_age"]
    accepted_gate = gates[~gates["fallback"].astype(bool)]
    if len(accepted_gate):
        assert (accepted_gate["conditional_se_a"] <= 0.25).all()
        assert (accepted_gate["latest_release_age_s"] <= 240.0).all()
        assert (accepted_gate["f1_innovation_p_value"] <= 0.05).all()
        assert (accepted_gate["prior_z"] >= 2.0).all()
        assert (accepted_gate["f3_accepted_before_gate"] == True).all()  # noqa: E712


def test_phase3a3_no_history_future_invariance_and_cache(mini_runner):
    run = [
        item
        for item in mini_runner.run_specs
        if item.category == "stable" and item.level_name == "nominal"
    ][0]
    no_history = replace(
        mini_runner.config.measurement_primary, name="no_history", window_s=60.0
    )
    inputs = mini_runner._build_inputs(run)
    metrics, _, _ = mini_runner.evaluate_measurement(
        run,
        no_history,
        inputs,
        rule_name="A1_frozen",
        measurement_role="primary",
        experiment="stability",
    )
    frame = pd.DataFrame(metrics)
    f1 = frame[frame["strategy"] == "F1_prior"].iloc[0]
    candidate = frame[frame["strategy"] == "F3_prior_gate"].iloc[0]
    f3 = frame[frame["strategy"] == "F3_online_prior"].iloc[0]
    assert bool(candidate["fallback"]) is True
    assert candidate["a_issued"] == pytest.approx(f1["a_issued"])
    assert candidate["pixel_rmse_xy_nm"] == pytest.approx(f1["pixel_rmse_xy_nm"])
    assert f1["n_released_observations"] == 0
    assert bool(f3["fallback"]) is True

    # Primary history at the normal 960 s window, then perturb only the future.
    primary_metrics, _, _ = mini_runner.evaluate_measurement(
        run,
        mini_runner.config.measurement_primary,
        inputs,
        rule_name="A1_frozen",
        measurement_role="primary",
        experiment="stability",
    )
    primary_frame = pd.DataFrame(primary_metrics)
    changed_drift = np.asarray(run.truth.drift_nm, dtype=float).copy()
    changed_drift[np.asarray(run.truth.time_s) > mini_runner.config.t0_s + 1.0] += 500.0
    changed = replace(
        run,
        truth=replace(run.truth, drift_nm=changed_drift),
    )
    inputs_changed = mini_runner._build_inputs(changed)
    metrics_changed, _, _ = mini_runner.evaluate_measurement(
        changed,
        mini_runner.config.measurement_primary,
        inputs_changed,
        rule_name="A1_frozen",
        measurement_role="primary",
        experiment="stability",
    )
    frame_changed = pd.DataFrame(metrics_changed)
    for strategy in ["F1_prior", "F3_online_prior", "F3_prior_gate"]:
        a = primary_frame[primary_frame["strategy"] == strategy].iloc[0]
        b = frame_changed[frame_changed["strategy"] == strategy].iloc[0]
        assert a["a_issued"] == pytest.approx(b["a_issued"])
        assert bool(a["fallback"]) == bool(b["fallback"])
        assert a["f1_innovation_chi2"] == pytest.approx(b["f1_innovation_chi2"])
        assert a["prior_z"] == pytest.approx(b["prior_z"]) if np.isfinite(a["prior_z"]) else True

    # Content-addressed measurement cache: same key equals fresh; different
    # histories do not share entries.
    cached = MeasurementHistoryCache(enabled=True)
    m1 = cached.get(
        run.truth,
        mini_runner.config.measurement_primary,
        t0_s=mini_runner.config.t0_s,
        sample_seed=7,
        reference_seed=11,
    )
    m2 = cached.get(
        run.truth,
        mini_runner.config.measurement_primary,
        t0_s=mini_runner.config.t0_s,
        sample_seed=7,
        reference_seed=11,
    )
    np.testing.assert_array_equal(
        m1.a1_history.history.values_nm, m2.a1_history.history.values_nm
    )
    assert cached.hits >= 1


def test_phase3a3_historical_preservation_and_cache_records():
    audit = json.loads((A3 / "audit" / "phase3a3_audit.json").read_text(encoding="utf-8"))
    assert audit["preservation"]["historical_unchanged"] is True
    assert audit["preservation"]["n_missing"] == 0
    assert audit["preservation"]["n_changed"] == 0
    assert audit["cache_audit"]["history_aware_temperature_cache"][
        "cached_vs_uncached_equivalent"
    ] is True
    assert audit["cache_audit"]["history_aware_temperature_cache"][
        "different_histories_produce_distinct_contexts"
    ] is True
    assert audit["scope"]["sealed_protocols_accessed"] is False
    historical = json.loads(
        (A3 / "audit" / "historical_phase3a2_recheck.json").read_text(encoding="utf-8")
    )
    assert historical["all_reported_means_reproduced"] is True
    assert historical["n_comparisons_recomputed"] == 18
    assert historical["shared_random_factors"]["n_groups"] == 30
    assert historical["shared_random_factors"]["crossed_instrument_protocol"] is True
    assert historical["f3_a1_acceptance"]["n_accepted"] == 8
    assert historical["f3_a1_acceptance"]["n_runs"] == 120
    assert historical["f3_a1_acceptance"]["acceptance_rate"] == pytest.approx(0.06666666666666667)
    assert historical["phase3a2_audit"]["reproduction_pass"] is True
    assert historical["phase3a2_audit"]["original_phase3a_outputs_preserved"] is True


def test_phase3a3_calibration_split_and_protocol_separation():
    prior = pd.read_csv(A3 / "evaluation" / "prior_calibration_runs.csv")
    cases = pd.read_csv(A3 / "evaluation" / "evaluation_run_cases.csv")
    assignments = pd.read_csv(A3 / "evaluation" / "group_assignments_evaluation.csv")
    dev_assignments = pd.read_csv(A3 / "pilot" / "group_assignments_development.csv")
    prior_sets = {
        "P1": "P1", "P2": "P2", "P3": "P3", "P6": "P6"
    }
    assert set(prior["protocol_name"]) == set(prior_sets)
    assert set(assignments["protocol_name"]) == {"E1", "E2", "E3", "E4", "E5"}
    assert set(dev_assignments["protocol_name"]).isdisjoint(
        set(assignments["protocol_name"])
    )
    assert set(dev_assignments["instrument_id"]).isdisjoint(
        set(assignments["instrument_id"]) - {"I0"}
    )
    assert set(assignments["instrument_id"]).intersection({"I0"}) == {"I0"}
    assert all(str(v).startswith("prior|") for v in prior["run_id"])
    assert all(str(v).startswith("a3_evaluation|") for v in cases["run_id"])
    assert set(prior["run_id"]).isdisjoint(set(cases["run_id"]))
    assert set(prior["sample_seed"]).isdisjoint(set(assignments["sample_seed"]))
    assert set(prior["temperature_seed"]).isdisjoint(
        set(assignments["temperature_seed"])
    )
    assert len(assignments) == 30
    assert assignments["instrument_id"].nunique() == 6
    assert assignments["protocol_name"].nunique() == 5


def test_phase3a3_crossed_resampling_error_sign_and_zero_acceptance():
    # A balanced synthetic 6 x 5 crossed group matrix with a constant effect.
    rows = []
    for i in range(6):
        for j in range(5):
            rows.append(
                {
                    "group_id": f"g{i}{j}",
                    "instrument_id": f"V{i}",
                    "protocol_name": f"E{j}",
                    "improvement_nm": 0.2,
                }
            )
    frame = pd.DataFrame(rows)
    low, high = _two_way_cluster_bootstrap_ci(
        frame, replicates=50, seed=1, confidence=0.95
    )
    assert low == pytest.approx(0.2)
    assert high == pytest.approx(0.2)
    low2, high2 = _bootstrap_mean_ci(
        frame["improvement_nm"].to_numpy(), replicates=50, seed=1, confidence=0.95
    )
    assert low2 == pytest.approx(0.2) and high2 == pytest.approx(0.2)
    # Improvement sign: positive Δ = baseline minus candidate.
    evaluation = pd.read_csv(A3 / "evaluation" / "evaluation_metrics.csv")
    summary = json.loads((A3 / "statistics" / "statistics_summary.json").read_text(encoding="utf-8"))
    primary = summary["primary"]
    assert primary["summary"]["mean_improvement_nm"] == pytest.approx(
        primary["summary"]["mean_baseline_nm"] - primary["summary"]["mean_candidate_nm"],
        abs=1e-2,
    )
    assert "F3_prior_gate" in set(evaluation["strategy"])

    # Zero-acceptance conditional metrics must be marked not estimable, not NaN
    # reinterpreted as a safe result.
    selected = evaluation[
        (evaluation["experiment"] == "stability")
        & (evaluation["measurement_role"] == "primary")
        & (evaluation["strategy"] == "F3_prior_gate")
    ].copy()
    selected["fallback"] = True
    all_fallback = pd.concat(
        [
            selected,
            evaluation[
                (evaluation["experiment"] == "stability")
                & (evaluation["measurement_role"] == "primary")
                & (evaluation["strategy"] != "F3_prior_gate")
            ],
        ],
        ignore_index=True,
    )
    result = accepted_window_summary(
        all_fallback,
        load_phase3a3_config(ROOT),
        candidate="F3_prior_gate",
        measurement="primary",
        category="run_to_run",
        levels=["matched", "weak", "nominal", "stronger"],
        seed_key="zero_acceptance_test",
    )
    assert result["n_accepted"] == 0
    assert result["accepted"]["estimable"] is False


def test_phase3a3_primary_safety_decision_and_negative_result():
    summary = json.loads((A3 / "statistics" / "statistics_summary.json").read_text(encoding="utf-8"))
    decision = json.loads((A3 / "statistics" / "decision.json").read_text(encoding="utf-8"))
    primary = summary["primary"]["summary"]
    # The executed result is a negative result; tests must not force a positive.
    assert primary["mean_improvement_nm"] < 0.0
    assert primary["median_improvement_nm"] == pytest.approx(0.0)
    assert primary["worst_group_improvement_nm"] < -0.20
    assert primary["fraction_degradation_gt_0p05"] > 0.10
    assert primary["win_count"] + primary["tie_count"] + primary["degraded_count"] == primary["n_groups"]
    assert summary["selected_candidate"] == "F3_prior_gate"
    assert decision["candidate_pass"] is False
    assert decision["statistical_support_and_target"] is False
    assert decision["safety_pass"] is False
    assert decision["tail_pass"] is False
    assert decision["influence_pass"] is False
    assert decision["decision_categories"] == {
        "q1_f1_suitable_default": "SUPPORTED",
        "q2_when_update_worthwhile": "NOT SUPPORTED",
        "q3_matched_weak_protected": "NOT SUPPORTED",
        "q4_measurement_information_sufficient": "CONDITIONAL",
        "q5_generalize_instruments_programs": "CONDITIONAL",
        "q6_further_machine_learning": "NOT SUPPORTED",
        "q7_ready_for_independent_validation": "NOT SUPPORTED",
    }
    for row in summary["safety"]:
        assert row["safety_pass"] is False
    # The F1 reference is retained; the original F3 is also negative here.
    assert summary["primary"]["f3_reference"]["mean_improvement_nm"] < 0.0
    assert summary["accepted"]["candidate_acceptance_rate"] == pytest.approx(82 / 360)
    assert summary["accepted"]["accepted"]["harmful_frequency"] > 0.5
    assert summary["accepted"]["accepted"]["mean_improvement_vs_f1_nm"] < 0.0
    assert summary["accepted"]["n_total"] == 360


def test_phase3a3_pilot_selection_and_one_time_evaluation():
    selection = pd.read_csv(A3 / "pilot" / "acceptance_gate_selection.csv")
    selected = selection[selection["selected"]]
    assert selected["rule_name"].tolist() == ["PG_innovation"]
    assert "F3_online_prior" not in set(selected["rule_name"])
    precision = json.loads((A3 / "pilot" / "precision_plan.json").read_text(encoding="utf-8"))
    assert precision["n_required"] == 24
    assert precision["evaluation_n_groups"] == 30
    assert precision["augmented"] is False
    complete = json.loads((A3 / "evaluation_complete.json").read_text(encoding="utf-8"))
    assert complete["one_time"] is True
    manifest = json.loads((A3 / "evaluation" / "phase3a3_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "one_time_evaluation_completed"
    assert manifest["evaluation_used_for_selection"] is False
    assert manifest["development_used_for_selection"] is True
    assert manifest["n_metric_rows"] == 13440
    assert manifest["n_prediction_rows"] == 67200
    assert manifest["n_prior_runs"] == 96


def test_phase3a3_reports_figures_notebook_and_artifacts():
    figures = sorted((A3 / "figures").glob("*.png"))
    assert len(figures) == 10
    assert len(sorted((A3 / "figures").glob("*.svg"))) == 10
    manifest = json.loads((A3 / "figures" / "figure_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == 10
    assert (A3 / "figures" / "figP3A3_01_development_risk_coverage.png").exists()
    assert (A3 / "figures" / "figP3A3_02_group_paired_benefit.png").exists()
    assert (A3 / "figures" / "figP3A3_03_change_type_measurement_mode.png").exists()
    assert (A3 / "figures" / "figP3A3_04_safety_controls.png").exists()
    assert (A3 / "figures" / "figP3A3_05_instrument_protocol_sensitivity.png").exists()
    assert (A3 / "figures" / "figP3A3_06_accepted_subset.png").exists()
    assert (A3 / "figures" / "figP3A3_07_gate_diagnostics.png").exists()
    assert (A3 / "figures" / "figP3A3_08_decision_evidence.png").exists()
    assert (ROOT / "PHASE3A3_DECISION.md").exists()
    assert (ROOT / "PHASE3A3_SCIENTIFIC_SUMMARY.md").exists()
    assert (ROOT / "PHASE3C_VALIDATION_PLAN.md").exists()
    assert (ROOT / "notebooks" / "06_phase3a3_prior_gate.ipynb").exists()
    notebook = json.loads(
        (ROOT / "notebooks" / "06_phase3a3_prior_gate.ipynb").read_text(encoding="utf-8")
    )
    assert any(
        output.get("output_type") in {"display_data", "execute_result"}
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
    )
    verification = json.loads(
        (A3 / "verification" / "phase3a3_verification.json").read_text(encoding="utf-8")
    )
    assert verification["scope"]["sealed_protocols_accessed"] is False
    assert verification["scope"]["phase3c_executed"] is False
    assert verification["test_result"]["sealed_readability_tests_executed"] == 0


def test_phase3a3_protocol_access_and_scope_guards():
    audit = json.loads((A3 / "audit" / "phase3a3_audit.json").read_text(encoding="utf-8"))
    assert audit["scope"]["sealed_protocols_accessed"] is False
    assert audit["scope"]["neural_network_trained"] is False
    assert audit["scope"]["scan_correction"] is False
    assert audit["scope"]["phase3b_started"] is False
    assert audit["scope"]["phase3c_started"] is False
    assert audit["scope"]["ridge_reopened"] is False
    assert audit["phase3a1_audit"]["reproduction_pass"] is True
    assert audit["phase3a2_audit"]["phase3a1_reproduction_pass"] is True
    assert audit["phase3a2_audit"]["original_phase3a_outputs_preserved"] is True
    safety = json.loads(
        (A3 / "audit" / "test_collection_safety.json").read_text(encoding="utf-8")
    )
    assert safety["collection_safe"] is True
    assert safety["sealed_readability_test_executed"] is False
    assert safety["sealed_protocol_file_opened"] is False
    # Preserve the existing test; do not execute it.
    assert safety["sealed_readability_test"] == "test_phase3_config_and_sealed_design_are_readable"
    # No new Phase 3A.3 module may import or call the sealed loader.  The
    # audit record may mention its name in the source-inspection text.
    for path in (ROOT / "src").glob("phase3a3_*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import load_sealed_protocol_payload" not in text
        assert "load_sealed_protocol_payload(" not in text
    assert not (ROOT / "results" / "phase3b").exists()
    assert not (ROOT / "results" / "phase3c").exists()
    assert not (ROOT / "results" / "phase3c_execution").exists()
