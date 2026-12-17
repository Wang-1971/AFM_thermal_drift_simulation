"""Verification tests for the Phase 3A.1 development study.

The tests cover future-mutation causality, equal thermal inputs across
strength levels, no-history fallback equivalence, weak excitation, collinear
hidden modes, shared-reference weighting, noise-free scalar recovery, matched
control protection, offline recalibration, and preservation of the Phase 3A
audit/results.  No legacy test is modified.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phase3_forecast import interpolate_theta
from src.phase3_pipeline import Phase3ARunner
from src.phase3a1_config import load_phase3a1_config
from src.phase3a1_estimation import (
    A1LinearSystem,
    build_a1_linear_system_decomposition,
    extension_forecast_xy_decomposition,
    fit_a1_candidates,
    fit_method,
    load_a1_decompositions,
)
from src.phase3a1_simulation import (
    A1RunSpec,
    build_a1_groups,
    make_a1_histories,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
A1_DIR = PROJECT_ROOT / "results" / "phase3" / "3a1"


@pytest.fixture(scope="module")
def a1_config():
    return load_phase3a1_config(PROJECT_ROOT / "configs" / "phase3a1.yaml")


@pytest.fixture(scope="module")
def service():
    return Phase3ARunner(PROJECT_ROOT, mode="quick", stage="3a")


@pytest.fixture(scope="module")
def a1_decomposition():
    return load_a1_decompositions(PROJECT_ROOT)["nominal_base"]


@pytest.fixture(scope="module")
def sample_group(a1_config, service):
    return build_a1_groups(
        PROJECT_ROOT,
        a1_config,
        n_groups=1,
        seed_namespace="replication",
        protocols=service.protocols,
        i0=service.i0,
    )


def _dummy_system(
    *,
    n_obs: int,
    x_a: np.ndarray,
    x_c: np.ndarray,
    y: np.ndarray,
    conditional_se_a: float = 0.1,
    mode_rank: int = 2,
    mode_condition_number: float = 10.0,
) -> A1LinearSystem:
    n = int(n_obs)
    m = 2 * n
    x_z = np.zeros((m, 0), dtype=float)
    x_a = np.asarray(x_a, dtype=float).reshape(m, 1)
    x_c = np.asarray(x_c, dtype=float).reshape(m, 2)
    x = np.hstack([x_a, x_c])
    return A1LinearSystem(
        name="dummy",
        y=np.asarray(y, dtype=float),
        y_residual=np.asarray(y, dtype=float),
        X_a=x_a,
        X_c=x_c,
        X_z=x_z,
        X=x,
        covariance=np.eye(m),
        whitening=np.eye(m),
        n_obs_per_axis=n,
        n_independent_contrasts=max(0, n - 1),
        n_z_per_axis=0,
        diagnostics={
            "conditional_information_a": 1.0 / max(conditional_se_a**2, 1e-12),
            "conditional_se_a": float(conditional_se_a),
            "mode_rank": int(mode_rank),
            "mode_condition_number": float(mode_condition_number),
            "mode_singular_values": [1.0, 0.1],
            "full_singular_values": [1.0, 0.1, 0.01],
            "whitened_dimensions": m,
        },
    )


def test_phase3a1_audit_reproduced_and_legacy_results_unchanged():
    audit = json.loads(
        (A1_DIR / "audit" / "phase3a_audit.json").read_text(encoding="utf-8")
    )
    assert audit["reproduction_pass"] is True
    assert audit["original_results_unchanged"] is True
    assert audit["sealed_protocols_accessed"] is False
    assert audit["reconciliation"]["latent_runs"] == 100
    assert audit["reconciliation"]["observer_rows"] == 620
    assert audit["reconciliation"]["sparse_fallbacks"] == 310
    assert audit["reconciliation"]["dense_rejections"] == 150
    assert audit["reconciliation"]["dense_acceptances"] == 160
    assert audit["original_results_hashed_before"] == audit["original_results_hashed_after"]
    cache = audit["temperature_context_cache_discrepancy"]
    assert cache["protocol_repeated"] is True
    assert cache["same_noise_seeds"] is False
    assert cache["cache_key_includes_observation_history"] is False
    assert cache["max_abs_theta_difference_cached_vs_fresh"] > 0.0


def test_phase3a1_primary_and_matched_control_results():
    metrics = pd.read_csv(A1_DIR / "pilot" / "run_metrics.csv")
    comparisons = pd.read_csv(A1_DIR / "pilot" / "group_comparisons.csv")
    primary = comparisons.loc[
        comparisons["comparison"]
        == "primary_nominal_adaptive_minus_TCpl_sparse_released"
    ].iloc[0]
    assert primary["mean_improvement_nm"] > 0.1
    assert primary["ci_low_nm"] > 0.0
    assert int(primary["win_count"]) == 6
    matched = comparisons.loc[
        comparisons["comparison"] == "primary_strength_nominal"
    ].iloc[0]
    # The matched nominal strength must not be degraded beyond the provisional
    # 0.05 nm tolerance.  It is protected by the pre-specified deadband.
    assert matched["mean_improvement_nm"] >= -0.05
    no_history = comparisons.loc[
        comparisons["comparison"] == "adaptive_minus_TCpl_sparse_window"
    ].iloc[0]
    assert no_history["mean_improvement_nm"] == pytest.approx(0.0)
    manifest = json.loads(
        (A1_DIR / "pilot" / "phase3a1_run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["sealed_protocols_accessed"] is False
    assert manifest["phase3b_executed"] is False
    assert manifest["phase3c_executed"] is False
    assert manifest["neural_networks_trained"] is False
    assert metrics["track"].str.contains("T\\+XY").any()


def test_phase3a1_no_history_tracks_equal_frozen_fallbacks():
    metrics = pd.read_csv(A1_DIR / "pilot" / "run_metrics.csv")
    for track in ("U", "T", "T+XY_sparse_window"):
        adaptive = metrics[
            (metrics["track"] == track)
            & (metrics["method"] == "A1_adaptive")
            & (metrics["budget"] == "nominal")
        ].sort_values("run_id")
        fallback = metrics[
            (metrics["track"] == track)
            & (metrics["method"] == "TCpl_nominal")
            & (metrics["budget"] == "nominal")
        ].sort_values("run_id")
        np.testing.assert_array_equal(
            adaptive["pixel_rmse_xy_nm"].to_numpy(),
            fallback["pixel_rmse_xy_nm"].to_numpy(),
        )
        prior_adaptive = metrics[
            (metrics["track"] == track)
            & (metrics["method"] == "A1_adaptive_prior")
            & (metrics["budget"] == "prior")
        ].sort_values("run_id")
        prior_fallback = metrics[
            (metrics["track"] == track)
            & (metrics["method"] == "TCpl_prior")
            & (metrics["budget"] == "prior")
        ].sort_values("run_id")
        np.testing.assert_array_equal(
            prior_adaptive["pixel_rmse_xy_nm"].to_numpy(),
            prior_fallback["pixel_rmse_xy_nm"].to_numpy(),
        )


def test_phase3a1_strength_levels_share_thermal_inputs_and_forecasts():
    cases = pd.read_csv(A1_DIR / "pilot" / "run_cases.csv")
    for group_id, group in cases.groupby("group_id"):
        strength = group[group["kind"] == "strength"]
        assert len(strength) == 4
        for column in (
            "temperature_seed",
            "dense_seed",
            "sparse_seed",
            "reference_seed",
        ):
            assert strength[column].nunique() == 1, (group_id, column)
    predictions = pd.read_csv(A1_DIR / "pilot" / "run_predictions.csv")
    temperature_only = predictions[
        (predictions["track"] == "T")
        & (predictions["kind"] == "strength")
        & (predictions["method"] == "TCpl_nominal")
        & (predictions["budget"] == "nominal")
    ]
    grouped = temperature_only.groupby(["group_id", "horizon_s"])[
        ["pred_x_nm", "pred_y_nm"]
    ]
    assert float(grouped.std().max().max()) == pytest.approx(0.0, abs=1.0e-12)


def test_phase3a1_future_mutation_does_not_change_estimator(
    sample_group, service, a1_config, a1_decomposition
):
    spec = next(item for item in sample_group if item.kind == "strength")
    changed = spec.truth.drift_nm.copy()
    changed[spec.truth.time_s > a1_config.t0_s + 1.0e-9, :] += 1000.0
    truth_changed = replace(spec.truth, drift_nm=changed)
    spec_changed = replace(spec, truth=truth_changed)

    histories = make_a1_histories(spec, a1_config)
    histories_changed = make_a1_histories(spec_changed, a1_config)
    np.testing.assert_array_equal(
        histories["temperature"].observation.values_C,
        histories_changed["temperature"].observation.values_C,
    )
    np.testing.assert_array_equal(
        histories["dense"].history.values_nm,
        histories_changed["dense"].history.values_nm,
    )
    np.testing.assert_array_equal(
        histories["sparse_released"].history.values_nm,
        histories_changed["sparse_released"].history.values_nm,
    )

    service.context_cache.clear()
    ctx_a = service._t_context(
        spec.protocol_name,
        a1_decomposition.thermal_config,
        histories["temperature"],
    )
    service.context_cache.clear()
    context_b = service._t_context(
        spec_changed.protocol_name,
        a1_decomposition.thermal_config,
        histories_changed["temperature"],
    )
    theta_times = np.asarray(ctx_a["result"].time_s, dtype=float)
    theta = np.asarray(ctx_a["theta_t_grid"], dtype=float)
    np.testing.assert_array_equal(theta, np.asarray(context_b["theta_t_grid"]))
    for history_name in ("dense", "sparse_released"):
        system_a = build_a1_linear_system_decomposition(
            a1_decomposition,
            theta_times,
            theta,
            histories[history_name],
            decision_time_s=a1_config.t0_s,
            mode_window_s=a1_config.mode_window_s,
            name=history_name,
        )
        system_b = build_a1_linear_system_decomposition(
            a1_decomposition,
            theta_times,
            theta,
            histories_changed[history_name],
            decision_time_s=a1_config.t0_s,
            mode_window_s=a1_config.mode_window_s,
            name=history_name,
        )
        np.testing.assert_array_equal(system_a.y, system_b.y)
        fits_a = fit_a1_candidates(
            system_a,
            prior_a_mean=1.0,
            prior_a_std=a1_config.a_prior_std,
            prior_c_std=a1_config.mode_prior_std_K,
            min_independent_contrasts=a1_config.min_independent_contrasts,
            max_conditional_se_a=a1_config.max_conditional_se_a,
            max_abs_a_deviation=a1_config.max_abs_a_deviation,
            max_abs_mode_K=a1_config.max_abs_mode_K,
            max_mode_condition_number=a1_config.max_mode_condition_number,
            hard_rejection_sd_a=a1_config.hard_rejection_sd_a,
            hard_rejection_sd_mode=a1_config.hard_rejection_sd_mode,
            deployable_mode_policy=a1_config.deployable_mode_policy,
            min_abs_a_update=a1_config.min_abs_a_update,
        )
        fits_b = fit_a1_candidates(
            system_b,
            prior_a_mean=1.0,
            prior_a_std=a1_config.a_prior_std,
            prior_c_std=a1_config.mode_prior_std_K,
            min_independent_contrasts=a1_config.min_independent_contrasts,
            max_conditional_se_a=a1_config.max_conditional_se_a,
            max_abs_a_deviation=a1_config.max_abs_a_deviation,
            max_abs_mode_K=a1_config.max_abs_mode_K,
            max_mode_condition_number=a1_config.max_mode_condition_number,
            hard_rejection_sd_a=a1_config.hard_rejection_sd_a,
            hard_rejection_sd_mode=a1_config.hard_rejection_sd_mode,
            deployable_mode_policy=a1_config.deployable_mode_policy,
            min_abs_a_update=a1_config.min_abs_a_update,
        )
        for key in fits_a:
            assert fits_a[key].a_hat == pytest.approx(fits_b[key].a_hat, abs=1.0e-12)
            assert fits_a[key].fallback == fits_b[key].fallback
            # The future forecast uses only the causal context and fitted state.
            pixel_times = service._pixel_times()
            query = interpolate_theta(
                theta, theta_times, pixel_times
            )
            forecast_a = extension_forecast_xy_decomposition(
                a1_decomposition,
                theta_query=query,
                theta_t0=np.asarray(ctx_a["theta_t0"], dtype=float),
                query_times_s=pixel_times,
                decision_time_s=a1_config.t0_s,
                a=fits_a[key].a_hat,
                c=fits_a[key].c_hat,
                mode_window_s=a1_config.mode_window_s,
            )
            forecast_b = extension_forecast_xy_decomposition(
                a1_decomposition,
                theta_query=query,
                theta_t0=np.asarray(ctx_a["theta_t0"], dtype=float),
                query_times_s=pixel_times,
                decision_time_s=a1_config.t0_s,
                a=fits_b[key].a_hat,
                c=fits_b[key].c_hat,
                mode_window_s=a1_config.mode_window_s,
            )
            np.testing.assert_array_equal(forecast_a, forecast_b)


def test_phase3a1_weak_excitation_and_collinear_modes_are_gated():
    n = 4
    x_a = np.full((2 * n, 1), 1.0e-4)
    x_c = np.column_stack(
        [np.linspace(-1.0, 1.0, 2 * n), np.linspace(-1.0, 1.0, 2 * n)]
    )
    y = np.linspace(-0.1, 0.1, 2 * n)
    system = _dummy_system(
        n_obs=n,
        x_a=x_a,
        x_c=x_c,
        y=y,
        conditional_se_a=10.0,
        mode_rank=2,
    )
    fits = fit_a1_candidates(
        system,
        prior_a_mean=1.0,
        prior_a_std=0.5,
        prior_c_std=0.1,
        min_independent_contrasts=1,
        max_conditional_se_a=0.5,
        max_abs_a_deviation=3.0,
        max_abs_mode_K=1.5,
        max_mode_condition_number=100.0,
        hard_rejection_sd_a=3.0,
        hard_rejection_sd_mode=6.0,
        deployable_mode_policy="scalar_only",
        min_abs_a_update=0.4,
    )
    assert fits["adaptive"].fallback is True
    assert fits["adaptive"].fallback_reason == "insufficient_excitation"

    collinear = _dummy_system(
        n_obs=n,
        x_a=x_a,
        x_c=x_c,
        y=y,
        conditional_se_a=0.05,
        mode_rank=1,
        mode_condition_number=np.inf,
    )
    collinear_fits = fit_a1_candidates(
        collinear,
        prior_a_mean=1.0,
        prior_a_std=0.5,
        prior_c_std=0.1,
        min_independent_contrasts=1,
        max_conditional_se_a=0.5,
        max_abs_a_deviation=3.0,
        max_abs_mode_K=1.5,
        max_mode_condition_number=100.0,
        hard_rejection_sd_a=3.0,
        hard_rejection_sd_mode=6.0,
        deployable_mode_policy="combined",
        min_abs_a_update=0.4,
    )
    assert collinear_fits["adaptive"].fallback is True
    assert collinear_fits["adaptive"].fallback_reason == "mode_confounding"


def test_phase3a1_shared_reference_common_offset_is_absorbed(
    sample_group, service, a1_config, a1_decomposition
):
    spec = next(
        item
        for item in sample_group
        if item.kind == "strength" and item.strength_name == "nominal"
    )
    service.context_cache.clear()
    histories = make_a1_histories(spec, a1_config)
    ctx = service._t_context(
        spec.protocol_name,
        a1_decomposition.thermal_config,
        histories["temperature"],
    )
    theta_times = np.asarray(ctx["result"].time_s, dtype=float)
    theta = np.asarray(ctx["theta_t_grid"], dtype=float)
    history = histories["sparse_released"]
    n = history.history.values_nm.shape[0]
    # Reference covariance is diagonal plus a shared common-mode rank-one term.
    sigma = float(a1_config.xy_noise_std_nm[0])
    reference_sigma = float(a1_config.released_sparse_reference_noise_std_nm)
    expected = np.diag(np.full(n, sigma**2)) + (reference_sigma**2) * np.ones((n, n))
    np.testing.assert_allclose(history.covariance_x_nm2, expected)
    np.testing.assert_allclose(history.covariance_y_nm2, expected)
    system = build_a1_linear_system_decomposition(
        a1_decomposition,
        theta_times,
        theta,
        history,
        decision_time_s=a1_config.t0_s,
        mode_window_s=a1_config.mode_window_s,
        name="sparse_released",
    )
    fit_a, _ = fit_method(
        system,
        "scalar",
        prior_a_mean=1.0,
        prior_a_std=a1_config.a_prior_std,
        prior_c_std=a1_config.mode_prior_std_K,
    )
    offset = np.ones_like(system.y_residual) * 7.3
    shifted = replace(
        system,
        y=system.y + offset,
        y_residual=system.y_residual + offset,
    )
    fit_b, _ = fit_method(
        shifted,
        "scalar",
        prior_a_mean=1.0,
        prior_a_std=a1_config.a_prior_std,
        prior_c_std=a1_config.mode_prior_std_K,
    )
    assert fit_a.a_hat == pytest.approx(fit_b.a_hat, abs=1.0e-10)
    np.testing.assert_allclose(fit_a.c_hat, fit_b.c_hat, atol=1.0e-10)
    # The offset is absorbed by the declared Z nuisance, not the strength.
    assert float(np.max(np.abs(system.X_z))) == 1.0


def test_phase3a1_noise_free_dense_scalar_recovery(
    sample_group, service, a1_config, a1_decomposition
):
    spec = next(
        item
        for item in sample_group
        if item.kind == "strength" and item.strength_name == "low"
    )
    service.context_cache.clear()
    histories = make_a1_histories(spec, a1_config)
    ctx = service._t_context(
        spec.protocol_name,
        a1_decomposition.thermal_config,
        histories["temperature"],
    )
    theta_times = np.asarray(ctx["result"].time_s, dtype=float)
    theta = np.asarray(ctx["theta_t_grid"], dtype=float)
    system = build_a1_linear_system_decomposition(
        a1_decomposition,
        theta_times,
        theta,
        histories["dense"],
        decision_time_s=a1_config.t0_s,
        mode_window_s=a1_config.mode_window_s,
        name="dense",
    )
    a_true = 0.73
    y_base = system.y - system.y_residual
    y_signal = y_base + a_true * system.X_a[:, 0]
    synthetic = replace(
        system,
        y=y_signal,
        y_residual=a_true * system.X_a[:, 0],
    )
    fit, _ = fit_method(
        synthetic,
        "scalar",
        prior_a_mean=1.0,
        prior_a_std=100.0,
        prior_c_std=a1_config.mode_prior_std_K,
    )
    assert fit.a_hat == pytest.approx(a_true, abs=1.0e-8)
    assert fit.fallback is False


def test_phase3a1_strength_enters_only_the_interaction_term():
    decomposition = load_a1_decompositions(PROJECT_ROOT)["nominal_base"]
    np.testing.assert_array_equal(decomposition.m_interaction, np.zeros_like(decomposition.m_interaction))
    np.testing.assert_array_equal(decomposition.q_base, np.zeros_like(decomposition.q_base))
    # a=1 reproduces the preserved 3A nominal extension; compare the fixed
    # extension's low-strength error on the shared exploratory seed namespace.
    metrics = pd.read_csv(A1_DIR / "exploratory" / "run_metrics.csv")
    fixed = metrics[
        (metrics["kind"] == "strength")
        & (metrics["strength_name"] == "low")
        & (metrics["track"] == "T+XY_dense")
        & (metrics["method"] == "TCpl_nominal")
    ]
    audit = json.loads(
        (A1_DIR / "audit" / "phase3a_audit.json").read_text(encoding="utf-8")
    )
    reference = audit["low_strength_errors"]["TCpl_nominal"][
        "mean_pixel_rmse_xy_nm"
    ]
    assert float(fixed["pixel_rmse_xy_nm"].mean()) == pytest.approx(
        reference, abs=1.0e-4
    )
    recovery = pd.read_csv(A1_DIR / "pilot" / "strength_recovery.csv")
    for cadence in ("dense", "sparse_released"):
        fractions = recovery[
            (recovery["cadence"] == cadence)
            & (recovery["a_true_interaction_projection"].notna())
        ]["fraction_true_interaction_explained"]
        assert float(fractions.min()) > 0.99


def test_phase3a1_i0_and_3a_paired_bounds_remain_separate():
    paired = pd.read_csv(A1_DIR / "pilot" / "paired_analysis.csv")
    payload = json.loads(
        (A1_DIR / "pilot" / "paired_analysis.json").read_text(encoding="utf-8")
    )
    assert payload["preserved_3a_phase1_nominal_x_bound_nm"] == pytest.approx(
        1.1317328827798259, abs=1.0e-14
    )
    assert payload["i0_theoretical_x_bound_nm"] == pytest.approx(
        0.8193260477503813, abs=1.0e-14
    )
    hidden = paired[paired["kind"] == "hidden_nominal"]
    assert float(hidden["theoretical_i0_x_bound_nm"].iloc[0]) == pytest.approx(
        0.8193260477503813, abs=1.0e-14
    )
    assert float(hidden["true_x_endpoint_separation_nm"].mean()) == pytest.approx(
        0.8193260477503813, abs=1.0e-9
    )
    assert bool(hidden["shared_prediction_inequality_pass"].all())
    assert bool(paired["shared_prediction_inequality_pass"].all())


def test_phase3a1_ridge_screen_negative_and_zero_origin():
    from src.phase3a1_ridge import _pchip_residual

    summary = json.loads(
        (A1_DIR / "ridge" / "ridge_summary.json").read_text(encoding="utf-8")
    )
    comparisons = pd.read_csv(A1_DIR / "ridge" / "ridge_group_comparisons.csv")
    screen = comparisons[
        comparisons["comparison"] == "ridge_minus_classical"
    ].iloc[0]
    # The optional residual screen did not add a useful improvement on the
    # available sparse-released cadence and was stopped.
    assert screen["mean_improvement_nm"] < 0.1
    assert screen["ci_low_nm"] <= 0.0
    assert (
        float(summary["pilot_ridge_pixel_rmse_nm"])
        >= float(summary["pilot_baseline_pixel_rmse_nm"]) - 0.01
    )
    assert summary["zero_origin_residual"] is True
    assert summary["neural_network_trained"] is False
    assert summary["sealed_protocols_accessed"] is False
    residual = np.ones((5, 2), dtype=float) * 3.0
    at_origin = _pchip_residual(
        residual,
        (10.0, 30.0, 60.0, 120.0, 240.0),
        np.asarray([960.0]),
        960.0,
    )
    np.testing.assert_allclose(at_origin, np.zeros((1, 2)))


def test_phase3a1_offline_prior_budget_and_group_structure():
    metrics = pd.read_csv(A1_DIR / "pilot" / "run_metrics.csv")
    nominal = metrics[
        (metrics["track"] == "T+XY_sparse_released")
        & (metrics["method"] == "TCpl_nominal")
        & (metrics["budget"] == "nominal")
    ]
    prior = metrics[
        (metrics["track"] == "T+XY_sparse_released")
        & (metrics["method"] == "TCpl_prior")
        & (metrics["budget"] == "prior")
    ]
    assert float(prior["pixel_rmse_xy_nm"].mean()) < float(
        nominal["pixel_rmse_xy_nm"].mean()
    )
    cases = pd.read_csv(A1_DIR / "pilot" / "run_cases.csv")
    assert cases["group_id"].nunique() == 10
    assert len(cases) == 80
    assert cases.groupby("group_id").size().eq(8).all()
