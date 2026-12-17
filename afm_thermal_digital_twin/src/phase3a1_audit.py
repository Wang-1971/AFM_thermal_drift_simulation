"""Phase 3A.1 audit: reconcile and reproduce the Phase 3A pilot.

The reproduction uses a subclass that writes only to an isolated directory and
does not read the sealed confirmation protocols.  Original 3A artifacts are
hashed before and after.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

from .configuration import load_instrument_configs
from .phase3_config import config_as_dict
from .phase3_pipeline import Phase3ARunner
from .synthetic_benchmark import SyntheticBenchmarkConfig, build_synthetic_instruments


class Phase3AReproductionRunner(Phase3ARunner):
    """Rerun Phase 3A in an isolated directory without touching sealed data."""

    def __init__(self, project_root: str | Path, output_dir: str | Path, mode: str = "pilot") -> None:
        super().__init__(project_root, mode=mode, stage="3a")
        self.results_dir = Path(output_dir).resolve()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "audit", "verification"):
            (self.results_dir / name).mkdir(exist_ok=True)

    def _write_environment_and_config(self) -> None:
        # Copy only the non-sealed 3A configuration.  Do not open or hash the
        # sealed confirmation protocol file.
        environment = {
            "python": __import__("sys").version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "pyyaml": yaml.__version__,
            "mode": self.mode_name,
            "stage": "3a_reproduction",
            "synthetic_only": True,
            "sealed_protocols_accessed": False,
        }
        (self.results_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
        payload = config_as_dict(self.config)
        payload["selected_mode"] = {
            "name": self.mode_name,
            "n_groups": self.mode.n_groups,
            "n_transfer_groups": self.mode.n_transfer_groups,
        }
        (self.results_dir / "phase3a_config.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        snapshot_dir = self.results_dir / "config_snapshots"
        snapshot_dir.mkdir(exist_ok=True)
        shutil.copy2(
            self.project_root / "configs" / "phase3.yaml",
            snapshot_dir / "phase3.yaml",
        )

    def _write_split_manifest(self, metrics: pd.DataFrame) -> None:
        payload = {
            "stage": "3a_reproduction",
            "mode": self.mode_name,
            "random_seed": int(self.config.random_seed),
            "development_protocol_cycle": list(self.config.development_protocol_cycle),
            "calibration_protocols": list(self.config.calibration_protocols),
            "excluded_inspected_protocol": "P5",
            "paired_protocol": self.config.paired_protocol,
            "transfer_protocol": self.config.transfer_protocol,
            "transfer_instruments": list(self.config.transfer_instruments),
            "transfer_calibration_budget": "none (zero-shot)",
            "n_groups": int(metrics["group_id"].nunique()),
            "split_unit": "whole latent run; paired members and shared noise draws remain grouped",
            "sealed_protocols_accessed": False,
            "note": "Isolated Phase 3A reproduction; sealed Phase 3 protocols were not opened.",
        }
        (self.results_dir / "split_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def _write_run_manifest(self) -> None:
        manifest = {
            "phase": "3A.1 audit reproduction of 3A",
            "mode": self.mode_name,
            "stage": "3a_reproduction",
            "status": "executed",
            "results_directory": str(self.results_dir),
            "runtime_s": float(time.perf_counter() - self._start_time),
            "sealed_final_protocols_executed": False,
            "sealed_protocols_accessed": False,
            "original_3a_results_modified": False,
            "neural_networks_trained": False,
        }
        (self.results_dir / "phase3a_reproduction_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


def _hash_tree(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            out[str(path.relative_to(root))] = digest
    return out


def _compare_frames(
    original: pd.DataFrame,
    reproduced: pd.DataFrame,
    keys: list[str],
    numeric: list[str],
) -> dict[str, Any]:
    left = original.copy()
    right = reproduced.copy()
    merged = left.merge(right, on=keys, suffixes=("_orig", "_repro"))
    out: dict[str, Any] = {
        "original_rows": int(len(left)),
        "reproduced_rows": int(len(right)),
        "merged_rows": int(len(merged)),
        "all_original_keys_present": bool(len(merged) == len(left)),
    }
    diffs: dict[str, Any] = {}
    for column in numeric:
        a = pd.to_numeric(merged[f"{column}_orig"], errors="coerce")
        b = pd.to_numeric(merged[f"{column}_repro"], errors="coerce")
        mask = a.notna() & b.notna()
        aa = a.astype(float).to_numpy()
        bb = b.astype(float).to_numpy()
        mask_np = mask.to_numpy(dtype=bool)
        diff = np.abs(aa[mask_np] - bb[mask_np])
        diffs[column] = {
            "n_compared": int(mask.sum()),
            "max_abs_difference": float(np.max(diff)) if diff.size else None,
        }
    out["numeric_differences"] = diffs
    return out


def _audit_temperature_context_cache(project_root: Path) -> dict[str, Any]:
    """Demonstrate the preserved Phase 3A context-cache reuse discrepancy."""

    from .phase3a1_config import load_phase3a1_config
    from .phase3a1_simulation import build_a1_groups, make_a1_histories

    config = load_phase3a1_config(project_root / "configs" / "phase3a1.yaml")
    cached_service = Phase3ARunner(project_root, mode="quick", stage="3a")
    fresh_service = Phase3ARunner(project_root, mode="quick", stage="3a")
    runs = build_a1_groups(
        project_root,
        config,
        n_groups=6,
        seed_namespace="replication",
        protocols=cached_service.protocols,
        i0=cached_service.i0,
    )
    # Groups 0 and 5 both cycle to P1 but use different measurement-noise seeds.
    run0 = next(
        spec
        for spec in runs
        if spec.group_id.endswith("G000") and spec.kind == "strength"
    )
    run5 = next(
        spec
        for spec in runs
        if spec.group_id.endswith("G005") and spec.kind == "strength"
    )
    h0 = make_a1_histories(run0, config)
    h5 = make_a1_histories(run5, config)
    cached_service._t_context(
        run0.protocol_name, cached_service.models["M3"].thermal_config, h0["temperature"]
    )
    cached_run5 = cached_service._t_context(
        run5.protocol_name, cached_service.models["M3"].thermal_config, h5["temperature"]
    )
    fresh_run5 = fresh_service._t_context(
        run5.protocol_name, fresh_service.models["M3"].thermal_config, h5["temperature"]
    )
    cached_theta = np.asarray(cached_run5["theta_t_grid"], dtype=float)
    fresh_theta = np.asarray(fresh_run5["theta_t_grid"], dtype=float)
    same_protocol = run0.protocol_name == run5.protocol_name
    return {
        "protocol_repeated": bool(same_protocol),
        "protocol": run0.protocol_name,
        "same_noise_seeds": bool(run0.seeds == run5.seeds),
        "max_abs_theta_difference_cached_vs_fresh": float(
            np.max(np.abs(cached_theta - fresh_theta))
        ),
        "cache_key_includes_observation_history": False,
        "finding": (
            "The preserved Phase 3A Phase3ARunner._t_context cache key contains "
            "protocol, thermal parameters, t0 and frame duration, but not the "
            "holder-temperature observation history. Runs with the same protocol "
            "reuse the first run's temperature-conditioned context. The exact 3A "
            "reproduction reproduces this implementation behavior. Phase 3A.1 "
            "clears this cache for every run and prior-calibration trajectory."
        ),
    }


def audit_phase3a(project_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    original_dir = root / "results" / "phase3" / "3a"
    before = _hash_tree(original_dir)

    metrics = pd.read_csv(original_dir / "run_metrics.csv")
    predictions = pd.read_csv(original_dir / "run_predictions.csv")
    observer = metrics[metrics["observer"] == True].copy()

    audit: dict[str, Any] = {
        "audit_kind": "phase3a_reconciliation_and_isolated_reproduction",
        "original_results_hashed_before": before,
        "reconciliation": {},
        "low_strength_errors": {},
        "strength_audit": {},
        "i0_definition": {},
        "repeated_trajectory_use": {},
    }

    audit["reconciliation"] = {
        "latent_runs": int(metrics["run_id"].nunique()),
        "metric_rows": int(len(metrics)),
        "prediction_rows": int(len(predictions)),
        "scenario_run_counts": {
            str(k): int(v) for k, v in metrics.groupby("scenario")["run_id"].nunique().items()
        },
        "observer_rows": int(len(observer)),
        "observer_dense_rows": int((observer["xy_cadence"] == "dense").sum()),
        "observer_sparse_rows": int((observer["xy_cadence"] == "sparse").sum()),
        "sparse_fallbacks": int(
            ((observer["xy_cadence"] == "sparse") & observer["observer_fallback"]).sum()
        ),
        "dense_rejections": int(
            ((observer["xy_cadence"] == "dense") & observer["observer_fallback"]).sum()
        ),
        "dense_acceptances": int(
            ((observer["xy_cadence"] == "dense") & (~observer["observer_fallback"])).sum()
        ),
        "observer_fallback_by_reason": {
            str(k): int(v)
            for k, v in observer[observer["observer_fallback"]].groupby(
                "observer_fallback_reason"
            ).size().items()
        },
        "observer_rows_by_scenario_cadence": [
            {
                "scenario": str(scenario),
                "xy_cadence": str(cadence),
                "fallback": bool(fallback),
                "n": int(n),
            }
            for (scenario, cadence, fallback), n in observer.groupby(
                ["scenario", "xy_cadence", "observer_fallback"]
            ).size().items()
        ],
    }

    low = metrics[
        (metrics["scenario"] == "temperature_coupling")
        & (metrics["strength_name"] == "low")
        & (metrics["track"] == "T")
        & (metrics["observer"] == False)
    ]
    for model in ("M2", "M3", "TCpl_nominal", "persistence"):
        rows = low[low["model_name"] == model]
        if not rows.empty:
            audit["low_strength_errors"][model] = {
                "mean_pixel_rmse_xy_nm": float(rows["pixel_rmse_xy_nm"].mean()),
                "n_runs": int(len(rows)),
                "values_nm": [float(v) for v in rows["pixel_rmse_xy_nm"].tolist()],
            }

    # Repeated use of the same latent trajectory and run-level table structure.
    rows_per_run = metrics.groupby("run_id").size()
    audit["repeated_trajectory_use"] = {
        "rows_per_latent_run_min": int(rows_per_run.min()),
        "rows_per_latent_run_max": int(rows_per_run.max()),
        "rows_per_latent_run_mean": float(rows_per_run.mean()),
        "unique_run_ids": int(metrics["run_id"].nunique()),
        "unique_group_member_pairs": int(metrics[["group_id", "member"]].drop_duplicates().shape[0]),
        "tracks": sorted(metrics["track"].unique().tolist()),
        "note": (
            "Each latent run is reused across tracks, models, observers, and the "
            "dense/sparse observation operators. Dense and sparse histories share "
            "the same latent truth; members of a pair share thermal/noise streams; "
            "temperature-strength members share a group and noise streams."
        ),
    }
    # Count models and tracks per run; these are repeated uses, not independent groups.
    model_counts = metrics.groupby("run_id")["model_name"].nunique()
    audit["repeated_trajectory_use"].update(
        {
            "unique_model_names_per_run_min": int(model_counts.min()),
            "unique_model_names_per_run_max": int(model_counts.max()),
            "n_groups": int(metrics["group_id"].nunique()),
        }
    )

    # Strength entry and calibration facts from the preserved 3A artifacts.
    with (root / "configs" / "phase2_calibration.yaml").open("r", encoding="utf-8") as handle:
        phase2 = yaml.safe_load(handle) or {}
    nominal = load_instrument_configs(root / "configs" / "instrument.yaml")
    bench_raw = phase2["benchmark"]
    bench_cfg = SyntheticBenchmarkConfig(
        random_seed=int(bench_raw["random_seed"]),
        n_instruments=int(bench_raw["n_instruments"]),
        primary_instrument_id=str(bench_raw["primary_instrument_id"]),
        perturb_hidden_in_nuisance_instruments=bool(
            bench_raw["perturb_hidden_in_nuisance_instruments"]
        ),
        tau_holder_multiplier_range=tuple(bench_raw["tau_holder_multiplier_range"]),
        coupling_multiplier_range=tuple(bench_raw["coupling_multiplier_range"]),
        tau_hidden_multiplier_range=tuple(bench_raw["tau_hidden_multiplier_range"]),
        gain_multiplier_range=tuple(bench_raw["gain_multiplier_range"]),
        temperature_noise_std_C=float(bench_raw["temperature_noise_std_C"]),
        drift_noise_std_nm=tuple(bench_raw["drift_noise_std_nm"]),
        noise_levels=tuple(bench_raw["noise_levels"].items()),
        mismatch_mechanisms=tuple(bench_raw["mismatch_mechanisms"]),
    )
    i0 = build_synthetic_instruments(nominal, bench_cfg)["I0"]
    audit["i0_definition"] = {
        "meaning": (
            "I0 is the primary synthetic instrument from the preserved Phase 2 "
            "benchmark seed. It is not the Phase 1 nominal instrument."
        ),
        "hidden_perturbed": bool(i0.hidden_perturbed),
        "tau_holder_s": [float(v) for v in i0.thermal.tau_holder_s],
        "tau_frame_s": float(i0.thermal.tau_frame_s),
        "tau_scanner_s": float(i0.thermal.tau_scanner_s),
        "frame_gain": float(i0.thermal.frame_gain),
        "scanner_gain": float(i0.thermal.scanner_gain),
        "coupling_matrix_nm_per_K": i0.coupling_matrix_nm_per_K.tolist(),
        "nominal_phase1_tau_holder_s": [float(v) for v in nominal.thermal.tau_holder_s],
        "nominal_phase1_B_x_frame_nm_per_K": float(
            nominal.thermo_mechanical.matrix[0, 3]
        ),
        "i0_B_x_frame_nm_per_K": float(i0.coupling_matrix_nm_per_K[0, 3]),
    }

    with (original_dir / "calibration_fits.json").open("r", encoding="utf-8") as handle:
        calibration_fits = json.load(handle)
    fit = calibration_fits["fits"]["nominal"]
    b0 = np.asarray(fit["base_coupling_nm_per_K"], dtype=float)
    b1 = np.asarray(fit["interaction_coupling_nm_per_K"], dtype=float)
    true_interaction_nominal = 0.005 * np.asarray(
        i0.coupling_matrix_nm_per_K[:2, :], dtype=float
    )
    # Simple matrix-space alignment.  The full feature-weighted check is made
    # by the Phase 3A.1 estimator on calibration runs.
    b1_true = true_interaction_nominal
    denom = float(np.sum(b1 * b1))
    scalar_true = float(np.sum(b1 * b1_true) / denom) if denom > 0 else None
    residual = b1_true - scalar_true * b1 if scalar_true is not None else b1_true
    fraction = (
        float(1.0 - np.sum(residual**2) / np.sum(b1_true**2))
        if np.sum(b1_true**2) > 0
        else None
    )
    m3 = json.load((original_dir / "frozen_models.json").open("r", encoding="utf-8"))["M3"]
    m3_b = np.asarray(m3["base_coupling_nm_per_K"], dtype=float)
    audit["strength_audit"] = {
        "generator_equation": (
            "d = B theta + f B (T_holder_mean - T_ambient) theta; f has units 1/K "
            "and is constant within each synthetic run."
        ),
        "strength_constant_within_run": True,
        "strength_constant_across_3a_runs": False,
        "strength_variation_kind": (
            "phase-2 mismatch parameter varying by run/group in the synthetic "
            "benchmark; it is not a within-run time-varying coefficient"
        ),
        "fixed_interaction_calibration": {
            "nominal_strength_1_per_K": 0.005,
            "calibration_protocols": calibration_fits.get("calibration_protocols", []),
            "calibration_runs": len(calibration_fits.get("calibration_runs", [])),
            "calibration_strengths": sorted(
                {
                    float(r["calibration_strength_1_per_K"])
                    for r in calibration_fits.get("calibration_runs", [])
                }
            ),
            "learned_base_B0_nm_per_K": b0.tolist(),
            "learned_interaction_B1_nm_per_K": b1.tolist(),
            "m3_base_B_nm_per_K": m3_b.tolist(),
            "base_shift_B0_minus_M3_nm_per_K": (b0 - m3_b[:2, :]).tolist(),
            "note": (
                "The extension was fit with free B0 and B1 at nominal strength. Its "
                "nested base B0 is not identically the frozen M3 base; the forecast "
                "difference is reported by the A1 estimator and the decision report."
            ),
        },
        "scalar_multiplier_check_matrix_space": {
            "true_nominal_interaction_matrix_nm_per_K": b1_true.tolist(),
            "learned_interaction_matrix_nm_per_K": b1.tolist(),
            "best_scalar_a": scalar_true,
            "fraction_of_true_interaction_energy_explained": fraction,
            "note": (
                "This is a preliminary matrix-space check. The feature-weighted "
                "measurement-space check is computed on calibration runs by A1."
            ),
        },
        "offline_recalibration_stability_condition": (
            "A single per-instrument coefficient is stable across an instrument's "
            "runs only if those runs share the same f. In the original 3A I0 "
            "temperature benchmark f varies by run, so cross-run recalibration on "
            "I0's mixed-strength prior runs is not justified. Phase 3A.1 separately "
            "constructs fixed-strength prior-run calibration budgets."
        ),
    }

    # Full isolated reproduction.
    reproduction_dir = out_dir / "phase3a_reproduction"
    repro_runner = Phase3AReproductionRunner(root, reproduction_dir, mode="pilot")
    repro_runner.run()
    repro_metrics = pd.read_csv(reproduction_dir / "run_metrics.csv")
    repro_predictions = pd.read_csv(reproduction_dir / "run_predictions.csv")
    keys = ["run_id", "track", "xy_cadence", "model_name", "observer"]
    numeric = [
        "pixel_rmse_xy_nm",
        "pixel_rmse_x_nm",
        "pixel_rmse_y_nm",
        "endpoint_error_xy_nm",
        "observer_fallback",
        "observer_delta_frame_K",
        "observer_delta_scanner_K",
        "observer_condition_number",
    ]
    audit["reproduction"] = {
        "isolated_directory": str(reproduction_dir.relative_to(root)),
        "metrics_comparison": _compare_frames(metrics, repro_metrics, keys, numeric),
        "predictions_comparison": _compare_frames(
            predictions,
            repro_predictions,
            ["run_id", "track", "model_name", "observer", "horizon_s"],
            ["pred_x_nm", "pred_y_nm", "true_x_nm", "true_y_nm", "error_xy_nm"],
        ),
    }
    after = _hash_tree(original_dir)
    audit["original_results_hashed_after"] = after
    audit["original_results_unchanged"] = bool(before == after)
    audit["reproduction_pass"] = bool(
        audit["reproduction"]["metrics_comparison"]["all_original_keys_present"]
        and audit["reproduction"]["predictions_comparison"]["all_original_keys_present"]
        and all(
            (item["max_abs_difference"] or 0.0) <= 1.0e-12
            for item in audit["reproduction"]["metrics_comparison"][
                "numeric_differences"
            ].values()
        )
        and all(
            (item["max_abs_difference"] or 0.0) <= 1.0e-12
            for item in audit["reproduction"]["predictions_comparison"][
                "numeric_differences"
            ].values()
        )
    )
    audit["temperature_context_cache_discrepancy"] = _audit_temperature_context_cache(root)
    audit["sealed_protocols_accessed"] = False
    audit_path = out_dir / "phase3a_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
