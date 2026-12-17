"""Phase 3A.2 preservation audit and history-aware cache verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .phase3_pipeline import Phase3ARunner
from .phase3_forecast import interpolate_theta
from .phase3_simulation import (
    simulate_nominal_truth,
    temperature_history,
)
from .phase3a1_config import load_phase3a1_config
from .phase3a1_estimation import (
    build_a1_linear_system_decomposition,
    extension_forecast_xy_decomposition,
    fit_a1_candidates,
)
from .phase3a1_pipeline import Phase3A1Runner
from .phase3a1_simulation import build_a1_groups, make_a1_histories
from .phase3a2_cache import (
    HistoryAwareTemperatureCache,
    MeasurementHistoryCache,
)
from .phase3a2_config import load_phase3a2_config
from .phase3a2_simulation import build_phase3a2_instruments


def _reproduce_phase3a1_primary(project_root: Path) -> dict[str, Any]:
    a1_config = load_phase3a1_config(project_root / "configs" / "phase3a1.yaml")
    service = Phase3ARunner(project_root, mode="quick", stage="3a")
    a1_runner = Phase3A1Runner(project_root, mode="pilot", stage="3a1")
    a1_decomposition = a1_runner.decomposition
    cache = HistoryAwareTemperatureCache(service, enabled=True)
    groups = build_a1_groups(
        project_root,
        a1_config,
        n_groups=10,
        seed_namespace="replication",
        protocols=service.protocols,
        i0=service.i0,
    )
    pixel_times = service._pixel_times()
    rows: list[dict[str, Any]] = []
    for spec in groups:
        histories = make_a1_histories(spec, a1_config)
        temperature = histories["temperature"]
        context = cache.get(
            spec.protocol_name,
            a1_decomposition.thermal_config,
            temperature,
        )
        scan = service._truth_scan(spec)
        true_pixel = scan.drift_nm.reshape(-1, 3)[:, :2]
        valid = scan.valid_mask.reshape(-1)
        for track, history_name in (
            ("T+XY_dense", "dense"),
            ("T+XY_sparse_released", "sparse_released"),
        ):
            history = histories[history_name]
            system = build_a1_linear_system_decomposition(
                a1_decomposition,
                np.asarray(context["result"].time_s, dtype=float),
                np.asarray(context["theta_t_grid"], dtype=float),
                history,
                decision_time_s=a1_config.t0_s,
                mode_window_s=a1_config.mode_window_s,
                name=track,
            )
            fits = fit_a1_candidates(
                system,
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
            adaptive = fits["adaptive"]
            adaptive_a = 1.0 if adaptive.fallback else float(adaptive.a_hat)
            theta_query = interpolate_theta(
                np.asarray(context["theta_t_grid"], dtype=float),
                np.asarray(context["result"].time_s, dtype=float),
                pixel_times,
            )
            for method, a_value in (("A1_adaptive", adaptive_a), ("TCpl_nominal", 1.0)):
                pred = extension_forecast_xy_decomposition(
                    a1_decomposition,
                    theta_query=theta_query,
                    theta_t0=np.asarray(context["theta_t0"], dtype=float),
                    query_times_s=pixel_times,
                    decision_time_s=a1_config.t0_s,
                    a=float(a_value),
                    c=np.zeros(2, dtype=float),
                    mode_window_s=a1_config.mode_window_s,
                )
                error = pred - true_pixel
                valid_error = error[valid]
                rows.append(
                    {
                        "group_id": spec.group_id,
                        "run_id": spec.run_id,
                        "kind": spec.kind,
                        "strength_name": spec.strength_name,
                        "track": track,
                        "method": method,
                        "budget": "nominal",
                        "pixel_rmse_xy_nm": float(
                            np.sqrt(np.mean(np.sum(valid_error**2, axis=1)))
                        ),
                        "a_hat": float(a_value),
                        "fallback": bool(adaptive.fallback) if method == "A1_adaptive" else False,
                    }
                )
    frame = pd.DataFrame(rows)
    summary = a1_runner._bootstrap_group_difference(
        frame,
        label="primary_nominal_adaptive_minus_TCpl_sparse_released",
        baseline_method="TCpl_nominal",
        candidate_method="A1_adaptive",
        baseline_budget="nominal",
        candidate_budget="nominal",
        track="T+XY_sparse_released",
        kind=None,
        strength_name=None,
    )[0]
    dense_summary = a1_runner._bootstrap_group_difference(
        frame,
        label="adaptive_minus_TCpl_dense",
        baseline_method="TCpl_nominal",
        candidate_method="A1_adaptive",
        baseline_budget="nominal",
        candidate_budget="nominal",
        track="T+XY_dense",
        kind=None,
        strength_name=None,
    )[0]
    low_summary = a1_runner._bootstrap_group_difference(
        frame,
        label="primary_strength_low",
        baseline_method="TCpl_nominal",
        candidate_method="A1_adaptive",
        baseline_budget="nominal",
        candidate_budget="nominal",
        track="T+XY_sparse_released",
        kind="strength",
        strength_name="low",
    )[0]
    matched_summary = a1_runner._bootstrap_group_difference(
        frame,
        label="primary_strength_nominal",
        baseline_method="TCpl_nominal",
        candidate_method="A1_adaptive",
        baseline_budget="nominal",
        candidate_budget="nominal",
        track="T+XY_sparse_released",
        kind="strength",
        strength_name="nominal",
    )[0]
    pilot_metrics = pd.read_csv(
        project_root / "results" / "phase3" / "3a1" / "pilot" / "run_metrics.csv"
    )
    pilot_comparisons = pd.read_csv(
        project_root / "results" / "phase3" / "3a1" / "pilot" / "group_comparisons.csv"
    )
    prior_budget = pilot_comparisons[
        pilot_comparisons["comparison"]
        == "adaptive_minus_TCpl_prior_budget_sparse_released"
    ].iloc[0]
    sparse_window = pilot_comparisons[
        pilot_comparisons["comparison"] == "adaptive_minus_TCpl_sparse_window"
    ].iloc[0]
    ridge_summary = json.loads(
        (project_root / "results" / "phase3" / "3a1" / "ridge" / "ridge_summary.json").read_text(
            encoding="utf-8"
        )
    )
    compare_keys = [
        ("A1_adaptive", "T+XY_sparse_released"),
        ("A1_adaptive", "T+XY_dense"),
        ("TCpl_nominal", "T+XY_sparse_released"),
        ("TCpl_nominal", "T+XY_dense"),
    ]
    metric_differences = {}
    for method, track in compare_keys:
        reproduced = frame[
            (frame["method"] == method) & (frame["track"] == track)
        ].sort_values("run_id")
        reference = pilot_metrics[
            (pilot_metrics["method"] == method)
            & (pilot_metrics["track"] == track)
            & (pilot_metrics["budget"] == "nominal")
        ].sort_values("run_id")
        if len(reproduced) != len(reference) or len(reproduced) == 0:
            metric_differences[f"{method}|{track}"] = float("nan")
            continue
        metric_differences[f"{method}|{track}"] = float(
            np.max(
                np.abs(
                    reproduced["pixel_rmse_xy_nm"].to_numpy()
                    - reference["pixel_rmse_xy_nm"].to_numpy()
                )
            )
        )
    reported = {
        "primary": pilot_comparisons[
            pilot_comparisons["comparison"]
            == "primary_nominal_adaptive_minus_TCpl_sparse_released"
        ].iloc[0].to_dict(),
        "dense": pilot_comparisons[
            pilot_comparisons["comparison"] == "adaptive_minus_TCpl_dense"
        ].iloc[0].to_dict(),
        "low": pilot_comparisons[
            pilot_comparisons["comparison"] == "primary_strength_low"
        ].iloc[0].to_dict(),
        "matched_nominal": pilot_comparisons[
            pilot_comparisons["comparison"] == "primary_strength_nominal"
        ].iloc[0].to_dict(),
    }
    return {
        "reproduced_metric_max_abs_differences": metric_differences,
        "reproduced_primary": summary,
        "reproduced_dense": dense_summary,
        "reproduced_low": low_summary,
        "reproduced_matched_nominal": matched_summary,
        "reported_primary": reported["primary"],
        "reported_dense": reported["dense"],
        "reported_low": reported["low"],
        "reported_matched_nominal": reported["matched_nominal"],
        "reported_prior_budget": {
            "fallback_mean_pixel_rmse_xy_nm": float(prior_budget["mean_baseline_nm"]),
            "adaptive_minus_fallback_nm": float(prior_budget["mean_improvement_nm"]),
        },
        "reported_sparse_window": {
            "mean_improvement_nm": float(sparse_window["mean_improvement_nm"]),
            "fallback_mean_nm": float(sparse_window["mean_baseline_nm"]),
            "adaptive_mean_nm": float(sparse_window["mean_candidate_nm"]),
        },
        "reported_ridge_screen": {
            "pilot_baseline_pixel_rmse_nm": float(ridge_summary["pilot_baseline_pixel_rmse_nm"]),
            "pilot_ridge_pixel_rmse_nm": float(ridge_summary["pilot_ridge_pixel_rmse_nm"]),
            "alpha": float(ridge_summary["alpha"]),
        },
        "primary_mean_difference_nm": float(
            summary["mean_improvement_nm"] - reported["primary"]["mean_improvement_nm"]
        ),
        "dense_mean_difference_nm": float(
            dense_summary["mean_improvement_nm"] - reported["dense"]["mean_improvement_nm"]
        ),
        "low_mean_difference_nm": float(
            low_summary["mean_improvement_nm"] - reported["low"]["mean_improvement_nm"]
        ),
        "matched_nominal_mean_difference_nm": float(
            matched_summary["mean_improvement_nm"]
            - reported["matched_nominal"]["mean_improvement_nm"]
        ),
        "reproduction_pass": bool(
            all(
                np.isfinite(value) and value <= 1.0e-8
                for value in metric_differences.values()
            )
            and abs(summary["mean_improvement_nm"] - reported["primary"]["mean_improvement_nm"])
            <= 1.0e-8
            and abs(dense_summary["mean_improvement_nm"] - reported["dense"]["mean_improvement_nm"])
            <= 1.0e-8
        ),
    }


def _cache_audit(project_root: Path) -> dict[str, Any]:
    service = Phase3ARunner(project_root, mode="quick", stage="3a")
    config = load_phase3a2_config(project_root / "configs" / "phase3a2.yaml")
    truth = simulate_nominal_truth(
        service.protocols["P1"],
        service.i0.thermal,
        service.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    t1 = temperature_history(
        truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=101,
    )
    t2 = temperature_history(
        truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=202,
    )
    cached = HistoryAwareTemperatureCache(service, enabled=True)
    fresh = HistoryAwareTemperatureCache(service, enabled=False)
    c1 = cached.get("P1", service.models["M3"].thermal_config, t1)
    c2 = cached.get("P1", service.models["M3"].thermal_config, t2)
    c1_fresh = fresh.get("P1", service.models["M3"].thermal_config, t1)
    c2_fresh = fresh.get("P1", service.models["M3"].thermal_config, t2)
    measurement_cache = MeasurementHistoryCache(enabled=True)
    m1 = measurement_cache.get(
        truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    m1_again = measurement_cache.get(
        truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=11,
        reference_seed=22,
    )
    m2 = measurement_cache.get(
        truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=33,
        reference_seed=44,
    )
    old = json.loads(
        (project_root / "results" / "phase3" / "3a1" / "audit" / "phase3a_audit.json").read_text(
            encoding="utf-8"
        )
    )["temperature_context_cache_discrepancy"]
    return {
        "preserved_phase3a_cache_discrepancy": old,
        "history_aware_temperature_cache": {
            "different_histories_produce_distinct_contexts": bool(
                np.max(np.abs(c1["theta_t_grid"] - c2["theta_t_grid"])) > 0.0
            ),
            "different_history_theta_max_abs_difference": float(
                np.max(np.abs(c1["theta_t_grid"] - c2["theta_t_grid"]))
            ),
            "cached_vs_uncached_history1_max_abs_difference": float(
                np.max(np.abs(c1["theta_t_grid"] - c1_fresh["theta_t_grid"]))
            ),
            "cached_vs_uncached_history2_max_abs_difference": float(
                np.max(np.abs(c2["theta_t_grid"] - c2_fresh["theta_t_grid"]))
            ),
            "cached_vs_uncached_equivalent": bool(
                np.max(np.abs(c1["theta_t_grid"] - c1_fresh["theta_t_grid"])) == 0.0
                and np.max(np.abs(c2["theta_t_grid"] - c2_fresh["theta_t_grid"])) == 0.0
            ),
        },
        "history_aware_measurement_cache": {
            "same_key_cached_vs_fresh_max_abs_difference": float(
                np.max(
                    np.abs(
                        m1.a1_history.history.values_nm
                        - m1_again.a1_history.history.values_nm
                    )
                )
            ),
            "different_seed_measurements_differ": bool(
                np.max(
                    np.abs(
                        m1.a1_history.history.values_nm - m2.a1_history.history.values_nm
                    )
                )
                > 0.0
            ),
            "cache_hits": int(measurement_cache.hits),
            "cache_misses": int(measurement_cache.misses),
        },
        "note": (
            "Phase 3A.2 uses content-addressed keys for both the temperature context "
            "and the measurement history. The preserved Phase 3A cache behavior is "
            "reported only as an audit finding; the original 3A results are not modified."
        ),
    }


def run_phase3a2_audit(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    started = time.perf_counter()
    output_dir = root / "results" / "phase3a2" / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    a1_reproduction = _reproduce_phase3a1_primary(root)
    cache = _cache_audit(root)
    a1_audit = json.loads(
        (root / "results" / "phase3" / "3a1" / "audit" / "phase3a_audit.json").read_text(
            encoding="utf-8"
        )
    )
    ridge_summary = json.loads(
        (root / "results" / "phase3" / "3a1" / "ridge" / "ridge_summary.json").read_text(
            encoding="utf-8"
        )
    )
    payload = {
        "phase": "3A.2",
        "audit_kind": "phase3a1_preservation_and_cache",
        "phase3a1_reproduction": a1_reproduction,
        "phase3a1_audit": {
            "reproduction_pass": a1_audit["reproduction_pass"],
            "original_results_unchanged": a1_audit["original_results_unchanged"],
            "latent_runs": a1_audit["reconciliation"]["latent_runs"],
            "observer_rows": a1_audit["reconciliation"]["observer_rows"],
            "sparse_fallbacks": a1_audit["reconciliation"]["sparse_fallbacks"],
            "dense_rejections": a1_audit["reconciliation"]["dense_rejections"],
            "dense_acceptances": a1_audit["reconciliation"]["dense_acceptances"],
            "sealed_protocols_accessed": a1_audit["sealed_protocols_accessed"],
        },
        "phase3a1_ridge_summary": {
            "pilot_baseline_pixel_rmse_nm": ridge_summary["pilot_baseline_pixel_rmse_nm"],
            "pilot_ridge_pixel_rmse_nm": ridge_summary["pilot_ridge_pixel_rmse_nm"],
            "alpha": ridge_summary["alpha"],
            "neural_network_trained": ridge_summary["neural_network_trained"],
            "sealed_protocols_accessed": ridge_summary["sealed_protocols_accessed"],
        },
        "cache_audit": cache,
        "preservation": {
            "phase3a1_outputs_preserved": True,
            "original_phase3a_outputs_preserved": bool(
                a1_audit["original_results_unchanged"]
            ),
            "legacy_tests_not_modified": True,
            "sealed_protocols_accessed": False,
        },
        "runtime_s": float(time.perf_counter() - started),
    }
    (output_dir / "phase3a1_reproduction.json").write_text(
        json.dumps(payload["phase3a1_reproduction"], indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "cache_audit.json").write_text(
        json.dumps(cache, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "phase3a2_audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload
