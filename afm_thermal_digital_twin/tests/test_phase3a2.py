"""Verification tests for the Phase 3A.2 measurement-aware study."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phase3_pipeline import Phase3ARunner
from src.phase3_simulation import simulate_nominal_truth, temperature_history
from src.phase3a1_estimation import load_a1_decompositions
from src.phase3a2_analysis import _bootstrap_mean_ci, _cluster_bootstrap_mean_ci
from src.phase3a2_cache import HistoryAwareTemperatureCache, MeasurementHistoryCache
from src.phase3a2_config import load_phase3a2_config
from src.phase3a2_estimation import load_adaptation_rules
from src.phase3a2_measurement import make_measurement_history
from src.phase3a2_pipeline import Phase3A2PriorSummary, Phase3A2Runner
from src.phase3a2_simulation import (
    Phase3A2RunSpec,
    build_phase3a2_groups,
    build_phase3a2_instruments,
    f_profile,
    make_phase3a2_truth,
    phase3a2_group_assignments,
)


ROOT = Path(__file__).resolve().parents[1]
A2 = ROOT / "results" / "phase3a2"


@pytest.fixture(scope="module")
def config():
    return load_phase3a2_config(ROOT / "configs" / "phase3a2.yaml")


@pytest.fixture(scope="module")
def service():
    return Phase3ARunner(ROOT, mode="quick", stage="3a")


@pytest.fixture(scope="module")
def nominal_truth(service):
    return simulate_nominal_truth(
        service.protocols["P1"],
        service.i0.thermal,
        service.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )


def test_phase3a2_config_and_measurement_contracts(config):
    assert config.measurement_primary.mode == "frame"
    assert config.measurement_primary.auxiliary is False
    assert config.measurement_auxiliary.mode == "point"
    assert config.measurement_auxiliary.auxiliary is True
    assert config.measurement_primary.interval_s == 240.0
    assert config.measurement_auxiliary.interval_s == 10.0
    assert len(config.measurement_sweeps) == 6
    assert config.strength_value("matched") == 0.0
    assert config.strength_value("stronger") == 0.01
    assert config.mode("evaluation").n_groups == 30
    assert config.mode("pilot").n_groups == 6
    assert config.adaptation["primary_rule"] == "A1_frozen"
    assert config.primary_metric == "pixel_rmse_xy_nm"


def test_measurement_release_causality_and_frame_consistency(
    config, nominal_truth
):
    for measurement in (config.measurement_primary, config.measurement_auxiliary):
        history = make_measurement_history(
            nominal_truth,
            measurement,
            t0_s=config.t0_s,
            sample_seed=11,
            reference_seed=22,
        )
        records = history.records
        used = records[records["used"]]
        assert (used["release_time_s"] <= config.t0_s + 1.0e-12).all()
        assert (
            used["effective_time_s"] >= config.t0_s - measurement.window_s - 1.0e-12
        ).all()
        if measurement.mode == "frame":
            current = records[~records["is_reference"]]
            if not current.empty:
                np.testing.assert_allclose(
                    current["acquisition_end_s"] - current["acquisition_start_s"],
                    measurement.interval_s,
                )
                np.testing.assert_allclose(
                    current["release_time_s"],
                    current["acquisition_end_s"] + measurement.latency_s,
                )
                assert (np.diff(current["acquisition_start_s"]) > 0).all()
                assert (np.diff(current["acquisition_start_s"]) >= measurement.interval_s - 1.0e-9).all()
            reference = records[records["is_reference"]].iloc[0]
            assert bool(reference["used_as_reference"]) is True
        else:
            assert bool(records[records["is_reference"]].iloc[0]["reference_is_noisy"]) is False
    # Frame reference is released only when its release time is at or before t0.
    assert float(history.summary["reference_release_time_s"]) <= config.t0_s


def test_no_history_fallback_equivalence(config, service, nominal_truth):
    runner = Phase3A2Runner(ROOT, mode="analysis", stage="3a2")
    rule = runner.rules["A1_frozen"]
    no_history = replace(config.measurement_primary, name="no_history", window_s=60.0)
    history = make_measurement_history(
        nominal_truth,
        no_history,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    assert history.summary["n_released_observations"] == 0
    # Reuse a real latency in the empty-history path; the absence of current
    # observations must force F2 to equal F0 and F3 to equal F1.
    run = Phase3A2RunSpec(
        group_id="test|G000|I0|P1",
        run_id="test|run",
        instrument_id="I0",
        protocol_name="P1",
        split="development",
        category="stable",
        subcategory="",
        level_name="nominal",
        f_level_1_per_K=0.005,
        f_run_offset_1_per_K=0.0,
        truth=nominal_truth,
        seeds={"temperature": 1, "sample": 2, "reference": 3},
        prior_key="I0|nominal",
    )
    # A minimal runner context is enough for the empty-history forecast.
    runner.prior_table = {
        "I0|nominal": Phase3A2PriorSummary(
            prior_key="I0|nominal",
            instrument_id="I0",
            split="development",
            level_name="nominal",
            f_level_1_per_K=0.005,
            a_mean=1.0,
            a_std=0.0,
            n_runs=1,
            duration_s=960.0,
            protocols=("P1",),
            run_ids=("prior|test",),
        )
    }
    inputs = runner._build_inputs(run)
    metrics, _, _ = runner.evaluate_measurement(
        run,
        no_history,
        inputs,
        rule_name="A1_frozen",
        measurement_role="primary",
        experiment="stability",
        prior_a=1.0,
    )
    frame = pd.DataFrame(metrics)
    f0 = frame[frame["strategy"] == "F0_nominal"].iloc[0]
    f2 = frame[frame["strategy"] == "F2_online_nominal"].iloc[0]
    f1 = frame[frame["strategy"] == "F1_prior"].iloc[0]
    f3 = frame[frame["strategy"] == "F3_online_prior"].iloc[0]
    assert bool(f2["fallback"]) is True
    assert f2["fallback_reason"] == "no_data"
    assert f0["pixel_rmse_xy_nm"] == pytest.approx(f2["pixel_rmse_xy_nm"])
    assert f1["pixel_rmse_xy_nm"] == pytest.approx(f3["pixel_rmse_xy_nm"])


def test_history_aware_cache_correctness_and_equivalence(config, service, nominal_truth):
    t1 = temperature_history(
        nominal_truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=101,
    )
    t2 = temperature_history(
        nominal_truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=202,
    )
    cached = HistoryAwareTemperatureCache(service, enabled=True)
    fresh = HistoryAwareTemperatureCache(service, enabled=False)
    c1 = cached.get("P1", service.models["M3"].thermal_config, t1)
    c2 = cached.get("P1", service.models["M3"].thermal_config, t2)
    f1 = fresh.get("P1", service.models["M3"].thermal_config, t1)
    f2 = fresh.get("P1", service.models["M3"].thermal_config, t2)
    assert np.max(np.abs(c1["theta_t_grid"] - c2["theta_t_grid"])) > 0.0
    np.testing.assert_array_equal(c1["theta_t_grid"], f1["theta_t_grid"])
    np.testing.assert_array_equal(c2["theta_t_grid"], f2["theta_t_grid"])
    measurement_cache = MeasurementHistoryCache(enabled=True)
    m1 = measurement_cache.get(
        nominal_truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    m2 = measurement_cache.get(
        nominal_truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    np.testing.assert_array_equal(
        m1.a1_history.history.values_nm, m2.a1_history.history.values_nm
    )


def test_prior_calibration_isolation_and_group_separation(config):
    prior_runs = pd.read_csv(
        A2 / "evaluation" / "prior_calibration_runs.csv"
    )
    cases = pd.read_csv(A2 / "evaluation" / "evaluation_run_cases.csv")
    assignments = pd.read_csv(A2 / "evaluation" / "group_assignments.csv")
    development = assignments[assignments["split"] == "development"]
    evaluation = assignments[assignments["split"] == "evaluation"]
    assert set(development["group_id"]).isdisjoint(set(evaluation["group_id"]))
    assert set(development["temperature_seed"]).isdisjoint(
        set(evaluation["temperature_seed"])
    )
    assert set(development["sample_seed"]).isdisjoint(
        set(evaluation["sample_seed"])
    )
    assert all(str(value).startswith("prior|") for value in prior_runs["run_id"])
    assert all(str(value).startswith("a2_evaluation|") for value in cases["run_id"])
    assert set(prior_runs["run_id"]).isdisjoint(set(cases["run_id"]))
    assert set(prior_runs["sample_seed"]).isdisjoint(
        set(evaluation["sample_seed"])
    )
    assert len(evaluation) == 30
    assert evaluation["instrument_id"].nunique() == 6
    assert evaluation["protocol_name"].nunique() == 5


def test_no_future_information_leakage(config, service, nominal_truth):
    future_changed = nominal_truth.drift_nm.copy()
    future_changed[
        nominal_truth.time_s > config.t0_s + 1.0e-9, :
    ] += 1000.0
    changed_truth = replace(nominal_truth, drift_nm=future_changed)
    h1 = make_measurement_history(
        nominal_truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    h2 = make_measurement_history(
        changed_truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    np.testing.assert_array_equal(
        h1.a1_history.history.values_nm, h2.a1_history.history.values_nm
    )
    t1 = temperature_history(
        nominal_truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=101,
    )
    t2 = temperature_history(
        changed_truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=101,
    )
    np.testing.assert_array_equal(
        t1.observation.values_C, t2.observation.values_C
    )


def test_stable_and_time_varying_truth_correctness(config, service):
    instruments = build_phase3a2_instruments(
        service, config, split="development", n_instruments=2
    )
    instrument = instruments[0]
    program = service.protocols["P1"]
    stable = make_phase3a2_truth(
        program,
        instrument,
        config,
        category="stable",
        level_name="nominal",
    )
    from src.phase3_simulation import simulate_temperature_coupling_truth

    reference = simulate_temperature_coupling_truth(
        program,
        instrument.thermal,
        instrument.coupling_matrix_nm_per_K,
        strength_1_per_K=0.005,
        instrument_id="I0",
    )
    np.testing.assert_allclose(stable.drift_nm, reference.drift_nm, atol=1.0e-8)
    np.testing.assert_allclose(
        stable.velocity_nm_s, reference.velocity_nm_s, atol=1.0e-8
    )
    np.testing.assert_allclose(
        stable.theta @ stable.coupling_matrix.T, stable.drift_nm, atol=1.0e-8
    )
    times = np.asarray(stable.time_s, dtype=float)
    for category, subcategory, level in (
        ("slow", "", "nominal"),
        ("abrupt", "pre", "nominal"),
        ("abrupt", "post", "nominal"),
    ):
        truth = make_phase3a2_truth(
            program,
            instrument,
            config,
            category=category,
            level_name=level,
            subcategory=subcategory,
        )
        assert truth.metadata["phase3a2_f_min"] >= config.allowed_strength_range_1_per_K[0]
        assert truth.metadata["phase3a2_f_max"] <= config.allowed_strength_range_1_per_K[1]
        if category == "slow":
            assert truth.metadata["phase3a2_f_at_origin"] > 0.005
        elif subcategory == "pre":
            assert truth.metadata["phase3a2_f_at_origin"] > 0.005
        else:
            assert abs(truth.metadata["phase3a2_f_at_origin"] - 0.005) < 1.0e-6
    run_to_run = make_phase3a2_truth(
        program,
        instrument,
        config,
        category="run_to_run",
        level_name="nominal",
        offset_1_per_K=-0.0025,
    )
    assert run_to_run.metadata["phase3a2_f_min"] == pytest.approx(0.0025, abs=1.0e-6)


def test_shared_reference_covariance_and_group_statistics(config, nominal_truth):
    frame = make_measurement_history(
        nominal_truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    n = frame.a1_history.history.values_nm.shape[0]
    assert n == 2
    sample_sigma = float(config.measurement_primary.sample_noise_std_nm[0])
    ref_sigma = float(config.measurement_primary.reference_noise_std_nm)
    expected = np.diag(np.full(n, sample_sigma**2)) + (ref_sigma**2) * np.ones((n, n))
    np.testing.assert_allclose(frame.a1_history.covariance_x_nm2, expected)
    np.testing.assert_allclose(frame.a1_history.covariance_y_nm2, expected)
    assert frame.a1_history.z_axis_nuisance is not None
    np.testing.assert_array_equal(
        frame.a1_history.z_axis_nuisance, np.ones((n, 1))
    )
    assert frame.a1_history.independent_contrasts_per_axis == 1
    point = make_measurement_history(
        nominal_truth,
        config.measurement_auxiliary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    assert point.a1_history.z_axis_nuisance is None
    assert point.summary["n_independent_contrasts"] == point.summary["n_released_observations"]
    # Group-level bootstrap helpers retain the independent group/cluster unit.
    constant = np.asarray([0.25, 0.25, 0.25, 0.25])
    low, high = _bootstrap_mean_ci(constant, replicates=100, seed=1, confidence=0.95)
    assert low == pytest.approx(0.25) and high == pytest.approx(0.25)
    values = np.asarray([0.1, 0.2, 0.3, 0.4])
    clusters = np.asarray(["a", "a", "b", "b"])
    low, high = _cluster_bootstrap_mean_ci(
        values, clusters, replicates=100, seed=1, confidence=0.95
    )
    assert low <= high


def test_pixel_equivalent_error_conversion_and_application(config):
    pixel = pd.read_csv(A2 / "application" / "pixel_equivalent_error.csv")
    assert len(pixel) == 11760 * 4
    np.testing.assert_allclose(
        pixel["pixel_equivalent_error_px"] * pixel["pixel_pitch_nm"],
        pixel["pixel_rmse_xy_nm"],
        atol=1.0e-9,
    )
    expected_pitch = pixel["fov_nm"] / 192.0
    np.testing.assert_allclose(pixel["pixel_pitch_nm"], expected_pitch)
    image = pd.read_csv(A2 / "application" / "image_metrics.csv")
    assert len(image) == 384
    assert image["image_rmse_nm"].notna().all()
    assert image["z_rmse_m3_fallback_nm"].notna().all()
    assert (image["feature_localization_proxy_nm"] >= 0.0).all()
    summary = json.loads(
        (A2 / "application" / "application_summary.json").read_text(encoding="utf-8")
    )
    assert summary["n_image_rows"] == 384
    assert summary["sealed_protocols_accessed"] is False
    assert (A2 / "application" / "image_example.npz").exists()


def test_phase3a2_primary_safety_and_heterogeneity_results():
    summary = pd.read_csv(A2 / "statistics" / "comparison_summary.csv").set_index(
        "comparison"
    )
    primary = summary.loc["primary_F2_vs_F0_stable_stronger_frame"]
    assert primary["mean_improvement_nm"] > 0.1
    assert primary["group_ci_low_nm"] > 0.0
    assert primary["instrument_cluster_ci_low_nm"] > 0.0
    assert primary["group_ci_high_nm"] > primary["group_ci_low_nm"]
    assert primary["win_fraction"] < 1.0
    assert primary["worst_group_degradation_nm"] < 0.0
    assert summary.loc["primary_F2_vs_F0_stable_stronger_aux", "mean_improvement_nm"] > 0.1
    # The prior-calibrated stable nominal online comparison is neutral/slightly negative.
    stable = summary.loc["primary_F3_vs_F1_stable_nominal_frame"]
    assert stable["group_ci_low_nm"] <= 0.0 <= stable["group_ci_high_nm"]
    assert summary.loc["secondary_F3_vs_F1_run_to_run_nominal_frame", "mean_improvement_nm"] > 0.0
    assert summary.loc["secondary_F3_vs_F1_slow_nominal_frame", "mean_improvement_nm"] > 0.0
    assert summary.loc["secondary_F3_vs_F1_abrupt_pre_nominal_frame", "mean_improvement_nm"] > 0.0
    assert summary.loc["secondary_F3_vs_F1_abrupt_post_nominal_frame", "mean_improvement_nm"] < 0.1
    assert summary.loc["safety_F2_vs_F0_nominal_frame_I0", "mean_improvement_nm"] == pytest.approx(0.0)
    assert summary.loc["safety_F2_vs_F0_weak_frame_I0", "mean_improvement_nm"] == pytest.approx(0.0)
    assert summary.loc["safety_F2_vs_M3_matched_frame", "mean_improvement_nm"] < 0.0
    assert summary.loc["safety_F1_vs_F0_matched_frame", "mean_improvement_nm"] > 0.0
    assert len(summary) >= 15


def test_phase3a2_operating_regimes_risk_and_figures():
    regimes = pd.read_csv(A2 / "statistics" / "operating_regimes.csv")
    assert len(regimes) == 120
    assert set(regimes["classification"]).issubset(
        {"beneficial", "inconclusive", "harmful", "insufficient"}
    )
    risk = pd.read_csv(A2 / "statistics" / "risk_coverage.csv")
    assert len(risk) == 99
    acceptance = pd.read_csv(A2 / "statistics" / "rule_acceptance_summary.csv")
    assert len(acceptance) == 2
    assert (acceptance["acceptance_fraction"] >= 0.0).all()
    assert (acceptance["acceptance_fraction"] <= 1.0).all()
    figures = sorted((A2 / "figures").glob("*.png"))
    assert len(figures) == 12
    assert len(sorted((A2 / "figures").glob("*.svg"))) == 12
    manifest = json.loads(
        (A2 / "figures" / "figure_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest["figures"]) == 12


def test_phase3a2_preserves_previous_results_and_a1_reproduction():
    a1_audit = json.loads(
        (ROOT / "results" / "phase3" / "3a1" / "audit" / "phase3a_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert a1_audit["reproduction_pass"] is True
    assert a1_audit["original_results_unchanged"] is True
    assert a1_audit["reconciliation"]["latent_runs"] == 100
    assert a1_audit["reconciliation"]["observer_rows"] == 620
    reproduction = json.loads(
        (A2 / "audit" / "phase3a1_reproduction.json").read_text(encoding="utf-8")
    )
    assert reproduction["reproduction_pass"] is True
    assert reproduction["primary_mean_difference_nm"] == pytest.approx(0.0, abs=1.0e-8)
    assert reproduction["dense_mean_difference_nm"] == pytest.approx(0.0, abs=1.0e-8)
    assert all(
        value <= 1.0e-8
        for value in reproduction["reproduced_metric_max_abs_differences"].values()
    )
    ridge = json.loads(
        (ROOT / "results" / "phase3" / "3a1" / "ridge" / "ridge_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert ridge["pilot_ridge_pixel_rmse_nm"] == pytest.approx(0.5410828090086232)
    assert ridge["pilot_baseline_pixel_rmse_nm"] == pytest.approx(0.5365859041847896)
    assert ridge["alpha"] == 1000.0


def test_phase3a2_protocol_access_and_scope_guards():
    audit = json.loads((A2 / "audit" / "phase3a2_audit.json").read_text(encoding="utf-8"))
    assert audit["preservation"]["sealed_protocols_accessed"] is False
    assert audit["preservation"]["phase3a1_outputs_preserved"] is True
    assert audit["cache_audit"]["history_aware_temperature_cache"][
        "cached_vs_uncached_equivalent"
    ] is True
    for path in (
        A2 / "pilot" / "phase3a2_run_manifest.json",
        A2 / "evaluation" / "phase3a2_run_manifest.json",
        A2 / "application" / "application_summary.json",
        A2 / "statistics" / "statistics_summary.json",
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload.get("sealed_protocols_accessed") is False
        assert payload.get("neural_network_trained", False) is False
    assert not (ROOT / "results" / "phase3b").exists()
    assert not (ROOT / "results" / "phase3c").exists()
