"""Phase 3A.3 development/evaluation pipeline for prior-aware update gating."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

from .phase3_config import file_sha256
from .phase3_pipeline import Phase3ARunner
from .phase3a1_estimation import load_a1_decompositions
from .phase3a2_cache import HistoryAwareTemperatureCache, MeasurementHistoryCache
from .phase3a2_config import config_as_dict
from .phase3a2_estimation import (
    ScalarAdaptationResult,
    apply_adaptation_rule,
    build_scalar_system,
    fit_scalar_base,
    forecast_extension,
    forecast_strategy,
    load_adaptation_rules,
)
from .phase3a2_pipeline import Phase3A2Runner
from .phase3a2_simulation import Phase3A2Instrument, Phase3A2RunSpec
from .phase3a3_analysis import precision_plan, select_gate
from .phase3a3_config import Phase3A3Config, config_snapshot, load_phase3a3_config
from .phase3a3_gate import (
    F1Innovation,
    apply_prior_gate,
    f1_predictive_innovation,
    load_prior_gate_rules,
)
from .phase3a3_simulation import (
    build_phase3a3_groups,
    build_phase3a3_instruments,
    build_phase3a3_prior_specs,
    build_phase3a3_protocol_map,
    phase3a3_group_assignments,
)


def _sha256(path: Path) -> str:
    return file_sha256(path)


class Phase3A3Runner(Phase3A2Runner):
    """Run the Phase 3A.3 pilot, freeze, and one-time independent evaluation."""

    def __init__(self, project_root: str | Path, *, mode: str = "pilot") -> None:
        if mode not in {"pilot", "evaluation"}:
            raise ValueError("Phase3A3Runner supports mode='pilot' or mode='evaluation'")
        # The base constructor only loads the preserved configuration and
        # service; it does not write historical artifacts.  All outputs are
        # redirected to results/phase3a3 below.
        super().__init__(project_root, mode=mode, stage="3a2")
        self.project_root = Path(project_root).resolve()
        self.a3config: Phase3A3Config = load_phase3a3_config(self.project_root)
        self.mode_name = str(mode)
        self.augmented = False
        self.split = "evaluation" if mode == "evaluation" else "development"
        self.mode = self.a3config.mode("pilot" if mode == "pilot" else "evaluation")
        self.results_dir = self.project_root / "results" / "phase3a3" / self.mode_name
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "audit", "verification", "statistics", "config"):
            (self.results_dir / name).mkdir(exist_ok=True)
        self.config = self.a3config.base_for(self.split, augmented=False)
        self.service = Phase3ARunner(self.project_root, mode="quick", stage="3a")
        self.protocols = build_phase3a3_protocol_map(self.service, self.a3config)
        # The preserved service resolves the temperature context through its
        # protocol map.  Add only the new non-sealed E programs to this
        # in-memory instance; no historical file is changed.
        self.service.protocols = self.protocols
        self.decomposition = load_a1_decompositions(self.project_root)[
            self.a3config.base.primary_decomposition
        ]
        self.pixel_times = self.service._pixel_times()
        self.horizon_times = self.service.horizon_times_s
        self.rules = load_adaptation_rules(self.config)
        self.gate_rules = load_prior_gate_rules(self.a3config)
        self.standard_strategies = tuple(self.config.strategies)
        self.active_gate_specs: list[tuple[str, str]] = []
        self.temperature_cache = HistoryAwareTemperatureCache(self.service, enabled=True)
        self.measurement_cache = MeasurementHistoryCache(enabled=True)
        self.instruments: list[Phase3A2Instrument] = []
        self.run_specs: list[Phase3A2RunSpec] = []
        self.prior_table: dict[str, Any] = {}
        self.prior_rows: list[dict[str, Any]] = []
        self.design: dict[str, Any] | None = None
        self.selected_gate_rule: str | None = None
        self.evaluation_design: dict[str, Any] = {}
        self._started = time.time()
        self._start_perf = time.perf_counter()

    # ------------------------------------------------------------------
    # Outputs and group manifests
    # ------------------------------------------------------------------
    def _write_environment_and_config(self) -> None:
        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "pyyaml": yaml.__version__,
            "phase": "3A.3",
            "mode": self.mode_name,
            "split": self.split,
            "synthetic_only": True,
            "neural_networks_trained": False,
            "sealed_protocols_accessed": False,
            "scan_correction_implemented": False,
            "active_feedback_implemented": False,
            "phase3b_executed": False,
            "phase3c_executed": False,
            "ridge_reopened": False,
        }
        (self.results_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
        (self.results_dir / "phase3a3_config.json").write_text(
            json.dumps(config_snapshot(self.a3config), indent=2) + "\n", encoding="utf-8"
        )
        # Non-sealed config snapshots.  The sealed protocol file is not read.
        for source, target in (
            ("configs/phase3a3.yaml", "phase3a3.yaml"),
            ("configs/phase3a3_protocols.yaml", "phase3a3_protocols.yaml"),
            ("configs/phase3a2.yaml", "phase3a2_base_snapshot.yaml"),
        ):
            source_path = self.project_root / source
            if source_path.is_file():
                (self.results_dir / "config" / target).write_text(
                    source_path.read_text(encoding="utf-8"), encoding="utf-8"
                )

    def _write_group_assignments(self) -> None:
        dev_instruments = build_phase3a3_instruments(
            self.service,
            self.a3config,
            split="development",
            n_instruments=int(self.mode.n_instruments),
        )
        development = phase3a3_group_assignments(
            self.a3config,
            split="development",
            instruments=dev_instruments,
            n_groups=int(self.mode.n_groups),
        )
        dev_frame = pd.DataFrame(development)
        dev_frame.to_csv(self.results_dir / "group_assignments_development.csv", index=False)
        payload = {
            "phase": "3A.3",
            "split": "development",
            "development_instruments": [item.instrument_id for item in dev_instruments],
            "development_group_ids": dev_frame["group_id"].tolist(),
            "development_protocols": sorted(dev_frame["protocol_name"].unique().tolist()),
            "note": "Development groups use new Phase 3A.3 seeds and existing non-sealed P programs.",
        }
        (self.results_dir / "split_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Causal per-measurement evaluation with the new gate
    # ------------------------------------------------------------------
    def _row_for_strategy(
        self,
        *,
        run: Phase3A2RunSpec,
        measurement_config: Any,
        measurement: Any,
        measurement_role: str,
        experiment: str,
        rule_name: str,
        strategy: str,
        result: ScalarAdaptationResult | None,
        prior_a: float,
        f1_innovation: F1Innovation,
        prior_std: float,
        prior_n_runs: int,
        pred_pixel: np.ndarray,
        pred_horizon: np.ndarray,
        inputs: Any,
        extra: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        metrics = self._metric_values(
            pred_pixel=pred_pixel,
            true_pixel=inputs.true_pixel,
            valid=inputs.true_pixel_mask,
        )
        base_row: dict[str, Any] = {
            "group_id": run.group_id,
            "run_id": run.run_id,
            "split": run.split,
            "instrument_id": run.instrument_id,
            "protocol_name": run.protocol_name,
            "category": run.category,
            "subcategory": run.subcategory,
            "level_name": run.level_name,
            "f_level_1_per_K": float(run.f_level_1_per_K),
            "f_run_offset_1_per_K": float(run.f_run_offset_1_per_K),
            "f_at_origin_1_per_K": float(
                run.truth.metadata.get("phase3a2_f_at_origin", float("nan"))
            ),
            "f_min_1_per_K": float(run.truth.metadata.get("phase3a2_f_min", float("nan"))),
            "f_max_1_per_K": float(run.truth.metadata.get("phase3a2_f_max", float("nan"))),
            "prior_key": run.prior_key,
            "prior_a": float(prior_a),
            "prior_std": float(prior_std),
            "prior_n_runs": int(prior_n_runs),
            "experiment": experiment,
            "measurement_name": measurement_config.name,
            "measurement_mode": measurement_config.mode,
            "measurement_role": measurement_role,
            "measurement_auxiliary": bool(measurement_config.auxiliary),
            "measurement_sweep": measurement_config.sweep,
            "rule_name": rule_name,
            "strategy": strategy,
            "n_released_observations": int(measurement.summary["n_released_observations"]),
            "n_independent_contrasts": int(
                measurement.summary["n_independent_contrasts"]
            ),
            "latest_effective_age_s": float(
                measurement.summary["latest_effective_age_s"]
            ),
            "latest_release_age_s": float(measurement.summary["latest_release_age_s"]),
            "effective_history_duration_s": float(
                measurement.summary["effective_history_duration_s"]
            ),
            "shared_reference_noise_std_nm": float(
                measurement.summary["shared_reference_noise_std_nm"]
            ),
            "f1_innovation_chi2": float(f1_innovation.chi2),
            "f1_innovation_dof": int(f1_innovation.dof),
            "f1_innovation_p_value": float(f1_innovation.p_value),
            "f1_innovation_nuisance_rank": int(f1_innovation.nuisance_rank),
            "f1_innovation_x_norm": float(f1_innovation.x_norm),
            "f1_innovation_residual_rms": float(f1_innovation.residual_rms),
            "f1_innovation_chi2_per_dof": float(f1_innovation.chi2_per_dof),
            "f1_innovation_noise_variance_estimated": bool(
                f1_innovation.noise_variance_estimated
            ),
            "f1_innovation_residual_dof_identifiable": bool(
                f1_innovation.residual_dof_identifiable
            ),
            "f1_innovation_effective_rank": int(f1_innovation.effective_rank),
            "calibration_prior_std": float(prior_std),
            "calibration_prior_n_runs": int(prior_n_runs),
            **metrics,
        }
        if result is None:
            a_fit = float("nan")
            a_issued = {
                "F0_nominal": 1.0,
                "F1_prior": float(prior_a),
                "M3_matched_base": 0.0,
                "F4_persistence": float("nan"),
                "F4_constant_velocity": float("nan"),
            }.get(strategy, float("nan"))
            fallback = False
            fallback_reason = ""
            acceptance_reason = ""
            a_posterior_sd = float("nan")
            prior_z = float("nan")
        else:
            a_fit = float(result.a_fit)
            a_issued = float(result.a_issued)
            fallback = bool(result.fallback)
            fallback_reason = str(result.fallback_reason)
            acceptance_reason = str(result.acceptance_reason)
            a_posterior_sd = float(result.a_posterior_sd)
            denominator = float(result.conditional_se_a) ** 2 + float(prior_std) ** 2
            prior_z = (
                float(
                    abs(float(result.a_fit) - float(result.prior_mean))
                    / np.sqrt(denominator)
                )
                if denominator > 0.0 and np.isfinite(denominator)
                else float("nan")
            )
        row = {
            **base_row,
            "a_fit": float(a_fit),
            "a_issued": float(a_issued),
            "a_posterior_sd": float(a_posterior_sd),
            "conditional_information_a": float(
                result.conditional_information_a if result is not None else float("nan")
            ),
            "conditional_se_a": float(
                result.conditional_se_a if result is not None else float("nan")
            ),
            "normalized_residual_rms": float(
                result.normalized_residual_rms if result is not None else float("nan")
            ),
            "condition_number": float(
                result.condition_number if result is not None else float("nan")
            ),
            "fallback": bool(fallback),
            "fallback_reason": fallback_reason,
            "acceptance_reason": acceptance_reason,
            "prior_z": prior_z,
            "gate_decision": result.diagnostics.get("gate_decision", "") if result else "",
            "f3_accepted_before_gate": result.diagnostics.get(
                "f3_accepted_before_gate", ""
            )
            if result
            else "",
            "gate_acceptance_reason": result.diagnostics.get(
                "gate_acceptance_reason", ""
            )
            if result
            else "",
        }
        if extra:
            row.update(dict(extra))
        prediction_rows: list[dict[str, Any]] = []
        for horizon_index, horizon in enumerate(self.config.horizons_s):
            prediction_rows.append(
                {
                    "group_id": run.group_id,
                    "run_id": run.run_id,
                    "split": run.split,
                    "instrument_id": run.instrument_id,
                    "protocol_name": run.protocol_name,
                    "category": run.category,
                    "subcategory": run.subcategory,
                    "level_name": run.level_name,
                    "f_run_offset_1_per_K": float(run.f_run_offset_1_per_K),
                    "measurement_name": measurement_config.name,
                    "measurement_role": measurement_role,
                    "rule_name": rule_name,
                    "strategy": strategy,
                    "horizon_s": float(horizon),
                    "n_released_observations": int(
                        measurement.summary["n_released_observations"]
                    ),
                    "n_independent_contrasts": int(
                        measurement.summary["n_independent_contrasts"]
                    ),
                    "latest_release_age_s": float(
                        measurement.summary["latest_release_age_s"]
                    ),
                    "conditional_se_a": float(row.get("conditional_se_a", float("nan"))),
                    "fallback": bool(fallback),
                    "fallback_reason": fallback_reason,
                    "acceptance_reason": acceptance_reason,
                    "a_issued": float(a_issued),
                    "f1_innovation_chi2": float(f1_innovation.chi2),
                    "f1_innovation_dof": int(f1_innovation.dof),
                    "f1_innovation_p_value": float(f1_innovation.p_value),
                    "prior_z": prior_z,
                    "gate_decision": row["gate_decision"],
                    "true_x_nm": float(inputs.true_horizon[horizon_index, 0]),
                    "true_y_nm": float(inputs.true_horizon[horizon_index, 1]),
                    "pred_x_nm": float(pred_horizon[horizon_index, 0]),
                    "pred_y_nm": float(pred_horizon[horizon_index, 1]),
                    "error_xy_nm": float(
                        np.hypot(
                            pred_horizon[horizon_index, 0]
                            - inputs.true_horizon[horizon_index, 0],
                            pred_horizon[horizon_index, 1]
                            - inputs.true_horizon[horizon_index, 1],
                        )
                    ),
                }
            )
        return row, prediction_rows

    def evaluate_measurement(
        self,
        run: Phase3A2RunSpec,
        measurement_config: Any,
        inputs: Any,
        *,
        rule_name: str,
        measurement_role: str,
        experiment: str,
        prior_a: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        rule = self.rules[rule_name]
        if prior_a is None:
            prior_a = self._prior_mean(run)
        prior_item = self.prior_table.get(run.prior_key)
        prior_std_calibration = float(
            max(
                float(prior_item.a_std) if prior_item is not None else 0.0,
                float(self.a3config.gate.get("prior_std_floor", 0.05)),
            )
        )
        prior_n_runs = int(prior_item.n_runs) if prior_item is not None else 0
        measurement = self._measurement(inputs, measurement_config)
        system = build_scalar_system(
            self.decomposition,
            theta_times=np.asarray(inputs.temperature_context["result"].time_s, dtype=float),
            theta=np.asarray(inputs.temperature_context["theta_t_grid"], dtype=float),
            history=measurement.a1_history,
            t0_s=self.config.t0_s,
        )
        prior_std_generic = float(self.config.adaptation.get("a_prior_std", 0.5))
        base_f2 = fit_scalar_base(system, prior_a_mean=1.0, prior_a_std=prior_std_generic)
        base_f3 = fit_scalar_base(
            system, prior_a_mean=float(prior_a), prior_a_std=prior_std_generic
        )
        result_f2 = apply_adaptation_rule(
            base_f2, rule=rule, measurement_summary=measurement.summary
        )
        result_f3 = apply_adaptation_rule(
            base_f3, rule=rule, measurement_summary=measurement.summary
        )
        f1_innovation = f1_predictive_innovation(
            system,
            a_prior=float(prior_a),
            prior_std=prior_std_calibration,
        )
        gate_results: list[tuple[str, str, ScalarAdaptationResult]] = []
        for strategy_label, gate_rule_name in self.active_gate_specs:
            gate_rule = self.gate_rules[gate_rule_name]
            gate_result = apply_prior_gate(
                result_f3,
                rule=gate_rule,
                f1_innovation=f1_innovation,
                measurement_summary=measurement.summary,
                prior_std=prior_std_calibration,
                prior_n_runs=prior_n_runs,
                min_prior_runs=int(self.a3config.gate.get("min_prior_runs", 2)),
            )
            gate_results.append((strategy_label, gate_rule_name, gate_result))
        run_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        strategy_map = {
            "F2_online_nominal": result_f2,
            "F3_online_prior": result_f3,
        }
        for strategy in self.standard_strategies:
            pred_pixel = np.asarray(
                forecast_strategy(
                    self.service,
                    self.decomposition,
                    inputs.temperature_context,
                    measurement,
                    strategy=strategy,
                    query_times_s=self.pixel_times,
                    t0_s=self.config.t0_s,
                    prior_a=float(prior_a),
                    f2_result=result_f2,
                    f3_result=result_f3,
                ),
                dtype=float,
            )[:, :2]
            pred_horizon = np.asarray(
                forecast_strategy(
                    self.service,
                    self.decomposition,
                    inputs.temperature_context,
                    measurement,
                    strategy=strategy,
                    query_times_s=self.horizon_times,
                    t0_s=self.config.t0_s,
                    prior_a=float(prior_a),
                    f2_result=result_f2,
                    f3_result=result_f3,
                ),
                dtype=float,
            )[:, :2]
            row, preds = self._row_for_strategy(
                run=run,
                measurement_config=measurement_config,
                measurement=measurement,
                measurement_role=measurement_role,
                experiment=experiment,
                rule_name=str(rule_name),
                strategy=strategy,
                result=strategy_map.get(strategy),
                prior_a=float(prior_a),
                f1_innovation=f1_innovation,
                prior_std=prior_std_calibration,
                prior_n_runs=prior_n_runs,
                pred_pixel=pred_pixel,
                pred_horizon=pred_horizon,
                inputs=inputs,
            )
            run_rows.append(row)
            prediction_rows.extend(preds)
        for strategy_label, gate_rule_name, gate_result in gate_results:
            gate_a = float(gate_result.a_issued)
            pred_pixel = forecast_extension(
                self.decomposition,
                inputs.temperature_context,
                query_times_s=self.pixel_times,
                t0_s=self.config.t0_s,
                a=gate_a,
            )[:, :2]
            pred_horizon = forecast_extension(
                self.decomposition,
                inputs.temperature_context,
                query_times_s=self.horizon_times,
                t0_s=self.config.t0_s,
                a=gate_a,
            )[:, :2]
            row, preds = self._row_for_strategy(
                run=run,
                measurement_config=measurement_config,
                measurement=measurement,
                measurement_role=measurement_role,
                experiment=experiment,
                rule_name=str(gate_rule_name),
                strategy=str(strategy_label),
                result=gate_result,
                prior_a=float(prior_a),
                f1_innovation=f1_innovation,
                prior_std=prior_std_calibration,
                prior_n_runs=prior_n_runs,
                pred_pixel=pred_pixel,
                pred_horizon=pred_horizon,
                inputs=inputs,
            )
            run_rows.append(row)
            prediction_rows.extend(preds)
        scalar = asdict(result_f2)
        scalar.update(
            {
                "f1_innovation_chi2": float(f1_innovation.chi2),
                "f1_innovation_dof": int(f1_innovation.dof),
                "f1_innovation_p_value": float(f1_innovation.p_value),
                "f1_innovation_nuisance_rank": int(f1_innovation.nuisance_rank),
                "f1_innovation_x_norm": float(f1_innovation.x_norm),
                "f1_innovation_residual_rms": float(f1_innovation.residual_rms),
                "f1_innovation_chi2_per_dof": float(f1_innovation.chi2_per_dof),
                "f1_innovation_noise_variance_estimated": bool(
                    f1_innovation.noise_variance_estimated
                ),
                "f1_innovation_residual_dof_identifiable": bool(
                    f1_innovation.residual_dof_identifiable
                ),
                "calibration_prior_std": float(prior_std_calibration),
                "calibration_prior_n_runs": int(prior_n_runs),
                "f3_a_fit": float(result_f3.a_fit),
                "f3_a_issued": float(result_f3.a_issued),
                "f3_fallback": bool(result_f3.fallback),
                "f3_fallback_reason": str(result_f3.fallback_reason),
            }
        )
        if gate_results:
            strategy_label, gate_rule_name, gate_result = gate_results[0]
            scalar.update(
                {
                    "gate_strategy": strategy_label,
                    "gate_rule": gate_rule_name,
                    "gate_a_issued": float(gate_result.a_issued),
                    "gate_fallback": bool(gate_result.fallback),
                    "gate_fallback_reason": str(gate_result.fallback_reason),
                    "gate_acceptance_reason": str(gate_result.acceptance_reason),
                    **{
                        key: value
                        for key, value in gate_result.diagnostics.items()
                        if key.startswith("f1_innovation_") or key in {"prior_z", "gate_decision"}
                    },
                }
            )
        return run_rows, prediction_rows, scalar

    # ------------------------------------------------------------------
    # Selection, freeze, and entry points
    # ------------------------------------------------------------------
    def _build_evaluation_manifest(
        self,
        design: Mapping[str, Any],
    ) -> tuple[pd.DataFrame, list[Phase3A2Instrument], list[dict[str, Any]]]:
        augmented = bool(design["augmented"])
        n_instruments = int(design["n_instruments"])
        n_groups = int(design["n_groups"])
        instruments = build_phase3a3_instruments(
            self.service,
            self.a3config,
            split="evaluation",
            n_instruments=n_instruments,
            augmented=augmented,
        )
        assignments = phase3a3_group_assignments(
            self.a3config,
            split="evaluation",
            instruments=instruments,
            n_groups=n_groups,
            augmented=augmented,
        )
        return pd.DataFrame(assignments), instruments, assignments

    def _freeze(
        self,
        selected_rule: str | None,
        selection_table: pd.DataFrame,
        precision: Mapping[str, Any],
    ) -> None:
        design = {
            "phase": "3A.3",
            "status": "frozen_before_one_time_independent_evaluation",
            "development_split": "development",
            "evaluation_split": "evaluation",
            "selected_gate_rule": selected_rule,
            "selected_candidate": (
                "F3_prior_gate" if selected_rule is not None else "F1_prior"
            ),
            "baseline": "F1_prior",
            "f3_reference": "F3_online_prior",
            "gate_rules": {
                name: asdict(rule) for name, rule in self.gate_rules.items()
            },
            "primary": dict(self.a3config.primary),
            "primary_anchor": dict(self.a3config.primary_anchor),
            "secondary": list(self.a3config.secondary),
            "safety": dict(self.a3config.safety),
            "tail": dict(self.a3config.tail),
            "thresholds": dict(self.a3config.thresholds),
            "bootstrap": dict(self.a3config.bootstrap),
            "precision": dict(precision),
            "evaluation_design": {
                "n_groups": int(precision["evaluation_n_groups"]),
                "n_instruments": int(precision["evaluation_n_instruments"]),
                "protocols": list(precision["evaluation_protocols"]),
                "augmented": bool(precision["augmented"]),
                "n_required": int(precision["n_required"]),
            },
            "development_group_manifest": str(
                self.results_dir / "group_assignments_development.csv"
            ),
            "selection_table": selection_table.to_dict(orient="records"),
            "selection_note": (
                "The primary rule was selected on the development pilot only. "
                "The evaluation design and all thresholds are frozen here."
            ),
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "phase3c_executed": False,
        }
        self.design = design
        design_path = self.project_root / "results" / "phase3a3" / "design_frozen.json"
        design_path.write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
        # Pre-assign and save the evaluation groups before the evaluation run.
        assignments, _, _ = self._build_evaluation_manifest(design["evaluation_design"])
        group_dir = self.project_root / "results" / "phase3a3" / "group_assignments"
        group_dir.mkdir(parents=True, exist_ok=True)
        eval_path = group_dir / "evaluation.csv"
        assignments.to_csv(eval_path, index=False)
        dev_path = self.results_dir / "group_assignments_development.csv"
        dev = pd.read_csv(dev_path) if dev_path.is_file() else pd.DataFrame()
        combined = pd.concat([dev, assignments], ignore_index=True)
        combined.to_csv(group_dir / "all_groups.csv", index=False)
        frozen_files = [
            "src/phase3a3_gate.py",
            "src/phase3a3_pipeline.py",
            "src/phase3a3_analysis.py",
            "src/phase3a3_config.py",
            "src/phase3a3_simulation.py",
            "src/phase3a3_preservation.py",
            "configs/phase3a3.yaml",
            "configs/phase3a3_protocols.yaml",
            "PHASE3A3_PROTOCOL.md",
            "results/phase3a3/group_assignments/evaluation.csv",
            "results/phase3a3/pilot/acceptance_gate_selection.csv",
            "results/phase3a3/pilot/precision_plan.json",
        ]
        hashes = {}
        for relative in frozen_files:
            path = self.project_root / relative
            if path.is_file():
                hashes[relative] = _sha256(path)
        design_hash = _sha256(design_path)
        manifest = {
            "phase": "3A.3",
            "design_sha256": design_hash,
            "frozen_files": hashes,
            "selected_gate_rule": selected_rule,
            "evaluation_design": design["evaluation_design"],
            "note": "Hash manifest frozen before the one-time evaluation. The sealed protocol file is excluded.",
        }
        (self.project_root / "results" / "phase3a3" / "frozen_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        self.evaluation_design = dict(design["evaluation_design"])

    def run_pilot(self) -> dict[str, Any]:
        self._write_environment_and_config()
        self._write_group_assignments()
        self.instruments = build_phase3a3_instruments(
            self.service,
            self.a3config,
            split="development",
            n_instruments=int(self.mode.n_instruments),
        )
        self._build_prior_table(self.instruments)
        self.run_specs = build_phase3a3_groups(
            self.project_root,
            self.a3config,
            split="development",
            instruments=self.instruments,
            protocols=self.protocols,
            n_groups=int(self.mode.n_groups),
        )
        self.active_gate_specs = [(name, name) for name in self.gate_rules]
        primary_rule = str(self.config.adaptation.get("primary_rule", "A1_frozen"))
        metrics, predictions, scalar = self._run_stability(
            self.run_specs,
            rule_name=primary_rule,
            measurement_configs=[
                self.config.measurement_primary,
                self.config.measurement_auxiliary,
            ],
            measurement_roles=["primary", "auxiliary"],
        )
        self._save_tables("pilot_stability", metrics, predictions, scalar)
        metric_frame = pd.DataFrame(metrics)
        selected, selection_table = select_gate(
            metric_frame,
            self.a3config,
            gate_rule_names=list(self.gate_rules),
            primary_measurement=str(self.a3config.primary["measurement"]),
        )
        selection_table.to_csv(
            self.results_dir / "acceptance_gate_selection.csv", index=False
        )
        precision = precision_plan(selected, metric_frame, self.a3config)
        (self.results_dir / "precision_plan.json").write_text(
            json.dumps(precision, indent=2) + "\n", encoding="utf-8"
        )
        self.selected_gate_rule = selected
        self._freeze(selected, selection_table, precision)
        manifest = {
            "phase": "3A.3",
            "mode": "pilot",
            "status": "development_pilot_completed",
            "n_instruments": len(self.instruments),
            "n_groups": len({run.group_id for run in self.run_specs}),
            "n_runs": len(self.run_specs),
            "n_metric_rows": int(len(metric_frame)),
            "n_prediction_rows": int(len(predictions)),
            "n_prior_runs": int(len(self.prior_rows)),
            "n_candidate_gates": len(self.gate_rules),
            "selected_gate_rule": selected,
            "selected_candidate": "F3_prior_gate" if selected else "F1_prior",
            "evaluation_design": self.evaluation_design,
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "runtime_s": float(time.perf_counter() - self._start_perf),
        }
        (self.results_dir / "phase3a3_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        self._write_metrics_records(self.run_specs, "pilot")
        return manifest

    def _verify_frozen(self, design: Mapping[str, Any]) -> None:
        path = self.project_root / "results" / "phase3a3" / "frozen_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        design_path = self.project_root / "results" / "phase3a3" / "design_frozen.json"
        if _sha256(design_path) != str(manifest["design_sha256"]):
            raise RuntimeError("Frozen design hash mismatch; evaluation refused")
        changed: list[str] = []
        for relative, expected in manifest["frozen_files"].items():
            current = self.project_root / relative
            if not current.is_file() or _sha256(current) != str(expected):
                changed.append(relative)
        if changed:
            raise RuntimeError(f"Frozen files changed before evaluation: {sorted(changed)}")
        if str(design.get("selected_gate_rule")) != str(manifest.get("selected_gate_rule")):
            raise RuntimeError("Frozen selected gate mismatch")
        if dict(design.get("evaluation_design", {})) != dict(manifest.get("evaluation_design", {})):
            raise RuntimeError("Frozen evaluation design mismatch")

    def run_evaluation(self) -> dict[str, Any]:
        complete_marker = self.project_root / "results" / "phase3a3" / "evaluation_complete.json"
        if complete_marker.exists():
            raise RuntimeError("The one-time Phase 3A.3 independent evaluation has already been executed")
        design_path = self.project_root / "results" / "phase3a3" / "design_frozen.json"
        if not design_path.is_file():
            raise FileNotFoundError("Run the development pilot and freeze the design first")
        design = json.loads(design_path.read_text(encoding="utf-8"))
        self._verify_frozen(design)
        self.design = design
        self.selected_gate_rule = (
            None
            if design.get("selected_gate_rule") is None
            else str(design["selected_gate_rule"])
        )
        design_eval = dict(design["evaluation_design"])
        self.augmented = bool(design_eval.get("augmented", False))
        self.mode = self.a3config.mode(
            "evaluation_augmented" if self.augmented else "evaluation"
        )
        self.config = self.a3config.base_for("evaluation", augmented=self.augmented)
        self.results_dir = self.project_root / "results" / "phase3a3" / "evaluation"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "audit", "verification", "statistics"):
            (self.results_dir / name).mkdir(exist_ok=True)
        self._write_environment_and_config()
        frozen_groups_path = self.project_root / "results" / "phase3a3" / "group_assignments" / "evaluation.csv"
        frozen_groups = pd.read_csv(frozen_groups_path)
        self.instruments = build_phase3a3_instruments(
            self.service,
            self.a3config,
            split="evaluation",
            n_instruments=int(design_eval["n_instruments"]),
            augmented=self.augmented,
        )
        self._build_prior_table(self.instruments)
        self.run_specs = build_phase3a3_groups(
            self.project_root,
            self.a3config,
            split="evaluation",
            instruments=self.instruments,
            protocols=self.protocols,
            n_groups=int(design_eval["n_groups"]),
            augmented=self.augmented,
        )
        current_groups = phase3a3_group_assignments(
            self.a3config,
            split="evaluation",
            instruments=self.instruments,
            n_groups=int(design_eval["n_groups"]),
            augmented=self.augmented,
        )
        current = pd.DataFrame(current_groups)
        if len(current) != len(frozen_groups) or not (
            current["group_id"].tolist() == frozen_groups["group_id"].tolist()
            and current["temperature_seed"].tolist() == frozen_groups["temperature_seed"].tolist()
            and current["sample_seed"].tolist() == frozen_groups["sample_seed"].tolist()
            and current["reference_seed"].tolist() == frozen_groups["reference_seed"].tolist()
        ):
            raise RuntimeError("Evaluation group assignments differ from the frozen manifest")
        current.to_csv(self.results_dir / "group_assignments_evaluation.csv", index=False)
        self.active_gate_specs = (
            [("F3_prior_gate", self.selected_gate_rule)]
            if self.selected_gate_rule is not None
            else []
        )
        primary_rule = str(self.config.adaptation.get("primary_rule", "A1_frozen"))
        metrics, predictions, scalar = self._run_stability(
            self.run_specs,
            rule_name=primary_rule,
            measurement_configs=[
                self.config.measurement_primary,
                self.config.measurement_auxiliary,
            ],
            measurement_roles=["primary", "auxiliary"],
        )
        self._save_tables("evaluation", metrics, predictions, scalar)
        self._write_metrics_records(self.run_specs, "evaluation")
        manifest = {
            "phase": "3A.3",
            "mode": "evaluation",
            "status": "one_time_evaluation_completed",
            "selected_gate_rule": self.selected_gate_rule,
            "selected_candidate": "F3_prior_gate" if self.selected_gate_rule else "F1_prior",
            "evaluation_design": design_eval,
            "n_instruments": len(self.instruments),
            "n_groups": len({run.group_id for run in self.run_specs}),
            "n_runs": len(self.run_specs),
            "n_metric_rows": int(len(metrics)),
            "n_prediction_rows": int(len(predictions)),
            "n_prior_runs": int(len(self.prior_rows)),
            "development_used_for_selection": True,
            "evaluation_used_for_selection": False,
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "runtime_s": float(time.perf_counter() - self._start_perf),
        }
        (self.results_dir / "phase3a3_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (self.project_root / "results" / "phase3a3" / "evaluation_complete.json").write_text(
            json.dumps(
                {
                    "phase": "3A.3",
                    "status": "complete",
                    "one_time": True,
                    "selected_gate_rule": self.selected_gate_rule,
                    "evaluation_design": design_eval,
                    "note": "This marker prevents a second independent evaluation without an explicit new protocol.",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest
