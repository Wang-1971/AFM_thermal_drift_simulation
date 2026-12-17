"""Phase 3A.2 staged measurement-aware development and evaluation pipeline."""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

from .phase3_config import file_sha256
from .phase3_pipeline import Phase3ARunner
from .phase3_simulation import (
    stable_seed,
    temperature_history,
)
from .phase3a1_estimation import load_a1_decompositions
from .phase3a2_cache import (
    HistoryAwareTemperatureCache,
    MeasurementHistoryCache,
)
from .phase3a2_config import (
    MeasurementConfig,
    Phase3A2Config,
    config_as_dict,
    load_phase3a2_config,
)
from .phase3a2_estimation import (
    ScalarAdaptationResult,
    apply_adaptation_rule,
    build_scalar_system,
    fit_scalar_base,
    fit_scalar_prior,
    forecast_strategy,
    load_adaptation_rules,
)
from .phase3a2_measurement import make_measurement_history
from .phase3a2_simulation import (
    Phase3A2Instrument,
    Phase3A2PriorSpec,
    Phase3A2RunSpec,
    build_phase3a2_groups,
    build_phase3a2_instruments,
    build_phase3a2_prior_specs,
    phase3a2_group_assignments,
)


@dataclass
class Phase3A2PriorSummary:
    prior_key: str
    instrument_id: str
    split: str
    level_name: str
    f_level_1_per_K: float
    a_mean: float
    a_std: float
    n_runs: int
    duration_s: float
    protocols: tuple[str, ...]
    run_ids: tuple[str, ...]


@dataclass
class Phase3A2Inputs:
    run: Phase3A2RunSpec
    temperature_history: Any
    temperature_context: dict[str, Any]
    true_pixel: np.ndarray
    true_pixel_mask: np.ndarray
    true_horizon: np.ndarray
    scan: Any


class Phase3A2Runner:
    """Run the Phase 3A.2 development pilot or independent evaluation."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        mode: str = "pilot",
        stage: str = "3a2",
    ) -> None:
        if stage != "3a2":
            raise ValueError("Phase3A2Runner requires stage='3a2'")
        self.project_root = Path(project_root).resolve()
        self.config = load_phase3a2_config(self.project_root / "configs" / "phase3a2.yaml")
        self.mode_name = str(mode)
        self.mode = self.config.mode(self.mode_name)
        self.split = "evaluation" if self.mode_name == "evaluation" else "development"
        self.results_dir = self.project_root / "results" / "phase3a2" / self.mode_name
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "audit", "verification", "statistics"):
            (self.results_dir / name).mkdir(exist_ok=True)
        self.service = Phase3ARunner(self.project_root, mode="quick", stage="3a")
        self.protocols = self.service.protocols
        self.decomposition = load_a1_decompositions(self.project_root)[
            self.config.primary_decomposition
        ]
        self.pixel_times = self.service._pixel_times()
        self.horizon_times = self.service.horizon_times_s
        self.rules = load_adaptation_rules(self.config)
        self.temperature_cache = HistoryAwareTemperatureCache(self.service, enabled=True)
        self.measurement_cache = MeasurementHistoryCache(enabled=True)
        self.instruments: list[Phase3A2Instrument] = []
        self.run_specs: list[Phase3A2RunSpec] = []
        self.prior_table: dict[str, Phase3A2PriorSummary] = {}
        self.prior_rows: list[dict[str, Any]] = []
        self.design: dict[str, Any] | None = None
        self._started = time.time()
        self._start_perf = time.perf_counter()

    # ------------------------------------------------------------------
    # Environment, configuration, and group assignments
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
            "phase": "3A.2",
            "mode": self.mode_name,
            "split": self.split,
            "synthetic_only": True,
            "neural_networks_trained": False,
            "sealed_protocols_accessed": False,
            "scan_correction_implemented": False,
            "phase3b_executed": False,
            "phase3c_executed": False,
        }
        (self.results_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
        (self.results_dir / "phase3a2_config.json").write_text(
            json.dumps(config_as_dict(self.config), indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_group_assignments(self) -> None:
        dev_instruments = build_phase3a2_instruments(
            self.service,
            self.config,
            split="development",
            n_instruments=int(self.config.modes["pilot"].n_instruments),
        )
        eval_instruments = build_phase3a2_instruments(
            self.service,
            self.config,
            split="evaluation",
            n_instruments=int(self.config.modes["evaluation"].n_instruments),
        )
        rows = phase3a2_group_assignments(
            self.config,
            split="development",
            instruments=dev_instruments,
            n_groups=int(self.config.modes["pilot"].n_groups),
        ) + phase3a2_group_assignments(
            self.config,
            split="evaluation",
            instruments=eval_instruments,
            n_groups=int(self.config.modes["evaluation"].n_groups),
        )
        frame = pd.DataFrame(rows)
        frame.to_csv(self.results_dir / "group_assignments.csv", index=False)
        evaluation = frame[frame["split"] == "evaluation"]
        development = frame[frame["split"] == "development"]
        payload = {
            "development_group_ids": development["group_id"].tolist(),
            "evaluation_group_ids": evaluation["group_id"].tolist(),
            "development_instrument_ids": dev_instruments[0].instrument_id
            if dev_instruments
            else "",
            "development_instruments": [i.instrument_id for i in dev_instruments],
            "evaluation_instruments": [i.instrument_id for i in eval_instruments],
            "disjoint_noise_seeds": bool(
                set(development["temperature_seed"]).isdisjoint(
                    set(evaluation["temperature_seed"])
                )
            ),
            "preassigned_before_evaluation": True,
            "note": (
                "Development and evaluation groups use distinct instruments and "
                "distinct noise seeds. I0 is retained as a shared fixed reference "
                "instrument; the random variants are independent across splits."
            ),
        }
        (self.results_dir / "split_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Prior-run calibration
    # ------------------------------------------------------------------
    def _build_prior_table(self, instruments: Sequence[Phase3A2Instrument]) -> None:
        specs = build_phase3a2_prior_specs(
            self.config,
            split=self.split,
            instruments=instruments,
            protocols=self.protocols,
            seed_namespace="prior",
        )
        rows: list[dict[str, Any]] = []
        for spec in specs:
            temperature = temperature_history(
                spec.truth,
                decision_time_s=self.config.t0_s,
                latency_s=self.config.temperature_latency_s,
                sigma_C=self.config.temperature_noise_std_C,
                random_seed=int(spec.seeds["temperature"]),
                noise_scale=1.0,
            )
            measurement = self.measurement_cache.get(
                spec.truth,
                self.config.prior_measurement,
                t0_s=self.config.t0_s,
                sample_seed=int(spec.seeds["sample"]),
                reference_seed=int(spec.seeds["reference"]),
            )
            context = self.temperature_cache.get(
                spec.protocol_name,
                self.decomposition.thermal_config,
                temperature,
            )
            system = build_scalar_system(
                self.decomposition,
                theta_times=np.asarray(context["result"].time_s, dtype=float),
                theta=np.asarray(context["theta_t_grid"], dtype=float),
                history=measurement.a1_history,
                t0_s=self.config.t0_s,
            )
            a_hat, a_sd, extra = fit_scalar_prior(
                system,
                prior_a_mean=1.0,
                prior_a_std=float(self.config.prior_calibration.get("broad_prior_std", 10.0)),
            )
            rows.append(
                {
                    "prior_key": spec.prior_key,
                    "instrument_id": spec.instrument_id,
                    "split": spec.split,
                    "level_name": spec.level_name,
                    "f_level_1_per_K": float(spec.f_level_1_per_K),
                    "protocol_name": spec.protocol_name,
                    "replicate": int(spec.replicate),
                    "run_id": spec.run_id,
                    "measurement_name": spec.measurement_name,
                    "temperature_seed": int(spec.seeds["temperature"]),
                    "sample_seed": int(spec.seeds["sample"]),
                    "reference_seed": int(spec.seeds["reference"]),
                    "a_hat_offline": float(a_hat),
                    "a_posterior_sd": float(a_sd),
                    "conditional_information_a": float(
                        system.diagnostics["conditional_information_a"]
                    ),
                    "conditional_se_a": float(system.diagnostics["conditional_se_a"]),
                    "n_observations": int(system.n_obs_per_axis),
                }
            )
        frame = pd.DataFrame(rows)
        frame.to_csv(self.results_dir / "prior_calibration_runs.csv", index=False)
        self.prior_rows = rows
        summaries: list[Phase3A2PriorSummary] = []
        for prior_key, group in frame.groupby("prior_key", sort=True):
            values = group["a_hat_offline"].to_numpy(dtype=float)
            summaries.append(
                Phase3A2PriorSummary(
                    prior_key=str(prior_key),
                    instrument_id=str(group["instrument_id"].iloc[0]),
                    split=str(group["split"].iloc[0]),
                    level_name=str(group["level_name"].iloc[0]),
                    f_level_1_per_K=float(group["f_level_1_per_K"].iloc[0]),
                    a_mean=float(np.mean(values)),
                    a_std=float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                    n_runs=int(values.size),
                    duration_s=float(
                        values.size * float(self.config.prior_calibration.get("duration_s", self.config.t0_s))
                    ),
                    protocols=tuple(sorted(str(v) for v in group["protocol_name"].unique())),
                    run_ids=tuple(str(v) for v in group["run_id"].tolist()),
                )
            )
        self.prior_table = {item.prior_key: item for item in summaries}
        pd.DataFrame([asdict(item) for item in summaries]).to_csv(
            self.results_dir / "prior_calibration.csv", index=False
        )
        (self.results_dir / "prior_calibration.json").write_text(
            json.dumps(
                {
                    "n_prior_runs": int(len(frame)),
                    "n_prior_keys": len(summaries),
                    "runs_per_key": int(
                        self.config.prior_calibration.get("n_replicates", 4)
                    ),
                    "calibration_duration_per_run_s": float(
                        self.config.prior_calibration.get("duration_s", self.config.t0_s)
                    ),
                    "n_prior_experiments_per_key": int(
                        self.config.prior_calibration.get("n_replicates", 4)
                    ),
                    "measurement_config": self.config.prior_measurement.name,
                    "isolation": {
                        "current_evaluation_runs_excluded": True,
                        "prior_run_id_prefix": "prior|",
                        "prior_seed_namespace": "prior",
                    },
                    "keys": [asdict(item) for item in summaries],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _prior_mean(self, run: Phase3A2RunSpec) -> float:
        item = self.prior_table.get(run.prior_key)
        if item is None:
            return 1.0
        return float(item.a_mean)

    # ------------------------------------------------------------------
    # Causal inputs and per-measurement evaluation
    # ------------------------------------------------------------------
    def _build_inputs(self, run: Phase3A2RunSpec) -> Phase3A2Inputs:
        temperature = temperature_history(
            run.truth,
            decision_time_s=self.config.t0_s,
            latency_s=self.config.temperature_latency_s,
            sigma_C=self.config.temperature_noise_std_C,
            random_seed=int(run.seeds["temperature"]),
            noise_scale=1.0,
        )
        context = self.temperature_cache.get(
            run.protocol_name,
            self.decomposition.thermal_config,
            temperature,
        )
        scan = self.service._truth_scan(run)
        true_pixel = scan.drift_nm.reshape(-1, 3)[:, :2].copy()
        valid = scan.valid_mask.reshape(-1).copy()
        true_horizon = self.service._truth_horizon_increment(run)[:, :2].copy()
        return Phase3A2Inputs(
            run=run,
            temperature_history=temperature,
            temperature_context=context,
            true_pixel=true_pixel,
            true_pixel_mask=valid,
            true_horizon=true_horizon,
            scan=scan,
        )

    def _measurement(
        self,
        inputs: Phase3A2Inputs,
        measurement_config: MeasurementConfig,
    ) -> Any:
        return self.measurement_cache.get(
            inputs.run.truth,
            measurement_config,
            t0_s=self.config.t0_s,
            sample_seed=int(inputs.run.seeds["sample"]),
            reference_seed=int(inputs.run.seeds["reference"]),
        )

    def _metric_values(
        self,
        *,
        pred_pixel: np.ndarray,
        true_pixel: np.ndarray,
        valid: np.ndarray,
    ) -> dict[str, Any]:
        error = pred_pixel - true_pixel
        error_valid = error[valid]
        euclid = np.hypot(error_valid[:, 0], error_valid[:, 1])
        return {
            "pixel_rmse_xy_nm": float(np.sqrt(np.mean(np.sum(error_valid**2, axis=1)))),
            "pixel_rmse_x_nm": float(np.sqrt(np.mean(error_valid[:, 0] ** 2))),
            "pixel_rmse_y_nm": float(np.sqrt(np.mean(error_valid[:, 1] ** 2))),
            "pixel_p95_xy_nm": float(np.percentile(euclid, 95.0)),
            "max_intra_scan_error_xy_nm": float(np.max(euclid)),
            "endpoint_error_xy_nm": float(
                np.hypot(error_valid[-1, 0], error_valid[-1, 1])
            ),
            "valid_fraction": float(np.mean(valid)),
        }

    def evaluate_measurement(
        self,
        run: Phase3A2RunSpec,
        measurement_config: MeasurementConfig,
        inputs: Phase3A2Inputs,
        *,
        rule_name: str,
        measurement_role: str,
        experiment: str,
        prior_a: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        rule = self.rules[rule_name]
        if prior_a is None:
            prior_a = self._prior_mean(run)
        measurement = self._measurement(inputs, measurement_config)
        system = build_scalar_system(
            self.decomposition,
            theta_times=np.asarray(inputs.temperature_context["result"].time_s, dtype=float),
            theta=np.asarray(inputs.temperature_context["theta_t_grid"], dtype=float),
            history=measurement.a1_history,
            t0_s=self.config.t0_s,
        )
        prior_std = float(self.config.adaptation.get("a_prior_std", 0.5))
        base_f2 = fit_scalar_base(system, prior_a_mean=1.0, prior_a_std=prior_std)
        base_f3 = fit_scalar_base(system, prior_a_mean=float(prior_a), prior_a_std=prior_std)
        result_f2 = apply_adaptation_rule(
            base_f2, rule=rule, measurement_summary=measurement.summary
        )
        result_f3 = apply_adaptation_rule(
            base_f3, rule=rule, measurement_summary=measurement.summary
        )
        run_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        base_row = {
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
            "experiment": experiment,
            "measurement_name": measurement_config.name,
            "measurement_mode": measurement_config.mode,
            "measurement_role": measurement_role,
            "measurement_auxiliary": bool(measurement_config.auxiliary),
            "measurement_sweep": measurement_config.sweep,
            "rule_name": rule_name,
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
            "conditional_information_a": float(
                system.diagnostics["conditional_information_a"]
            ),
            "conditional_se_a": float(system.diagnostics["conditional_se_a"]),
            "normalized_residual_rms": float(base_f2.normalized_residual_rms),
            "condition_number": float(base_f2.condition_number),
        }
        strategy_map = {
            "F2_online_nominal": result_f2,
            "F3_online_prior": result_f3,
        }
        for strategy in self.config.strategies:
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
            metrics = self._metric_values(
                pred_pixel=pred_pixel,
                true_pixel=inputs.true_pixel,
                valid=inputs.true_pixel_mask,
            )
            result = strategy_map.get(strategy)
            if result is None:
                a_issued = {
                    "F0_nominal": 1.0,
                    "F1_prior": float(prior_a),
                    "M3_matched_base": 0.0,
                    "F4_persistence": float("nan"),
                    "F4_constant_velocity": float("nan"),
                }.get(strategy, float("nan"))
                a_fit = float("nan")
                fallback = False
                fallback_reason = ""
                acceptance_reason = ""
                a_posterior_sd = float("nan")
            else:
                a_issued = float(result.a_issued)
                a_fit = float(result.a_fit)
                fallback = bool(result.fallback)
                fallback_reason = str(result.fallback_reason)
                acceptance_reason = str(result.acceptance_reason)
                a_posterior_sd = float(result.a_posterior_sd)
            row = {
                **base_row,
                "strategy": strategy,
                "a_fit": float(a_fit),
                "a_issued": float(a_issued),
                "a_posterior_sd": float(a_posterior_sd),
                "fallback": fallback,
                "fallback_reason": fallback_reason,
                "acceptance_reason": acceptance_reason,
                **metrics,
            }
            if result is not None:
                row.update(
                    {
                        "n_released_observations": int(result.n_obs_per_axis),
                        "n_independent_contrasts": int(
                            result.n_independent_contrasts
                        ),
                        "latest_effective_age_s": float(result.latest_effective_age_s),
                        "latest_release_age_s": float(result.latest_release_age_s),
                        "effective_history_duration_s": float(
                            result.effective_history_duration_s
                        ),
                        "conditional_information_a": float(
                            result.conditional_information_a
                        ),
                        "conditional_se_a": float(result.conditional_se_a),
                        "normalized_residual_rms": float(
                            result.normalized_residual_rms
                        ),
                        "condition_number": float(result.condition_number),
                    }
                )
            run_rows.append(row)
            for h, horizon in enumerate(self.config.horizons_s):
                prediction_rows.append(
                    {
                        **base_row,
                        "strategy": strategy,
                        "horizon_s": float(horizon),
                        "true_x_nm": float(inputs.true_horizon[h, 0]),
                        "true_y_nm": float(inputs.true_horizon[h, 1]),
                        "pred_x_nm": float(pred_horizon[h, 0]),
                        "pred_y_nm": float(pred_horizon[h, 1]),
                        "error_xy_nm": float(
                            np.hypot(
                                pred_horizon[h, 0] - inputs.true_horizon[h, 0],
                                pred_horizon[h, 1] - inputs.true_horizon[h, 1],
                            )
                        ),
                    }
                )
        return run_rows, prediction_rows, asdict(result_f2)

    # ------------------------------------------------------------------
    # Staged sweeps
    # ------------------------------------------------------------------
    def _timing_configs(self) -> list[MeasurementConfig]:
        configs: list[MeasurementConfig] = []
        for entries in self.config.measurement_sweeps.values():
            configs.extend(entries)
        return configs

    def _run_timing_sweep(
        self,
        groups: Sequence[Phase3A2RunSpec],
        *,
        rule_name: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        stable_runs = [run for run in groups if run.category == "stable"]
        metrics: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []
        configs = self._timing_configs()
        for run in stable_runs:
            inputs = self._build_inputs(run)
            for measurement_config in configs:
                m, p, _ = self.evaluate_measurement(
                    run,
                    measurement_config,
                    inputs,
                    rule_name=rule_name,
                    measurement_role="timing",
                    experiment="timing",
                )
                metrics.extend(m)
                predictions.extend(p)
        return metrics, predictions

    def _run_stability(
        self,
        groups: Sequence[Phase3A2RunSpec],
        *,
        rule_name: str,
        measurement_configs: Iterable[MeasurementConfig],
        measurement_roles: Iterable[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        metrics: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []
        scalar_rows: list[dict[str, Any]] = []
        for run in groups:
            inputs = self._build_inputs(run)
            for measurement_config, role in zip(measurement_configs, measurement_roles):
                m, p, scalar = self.evaluate_measurement(
                    run,
                    measurement_config,
                    inputs,
                    rule_name=rule_name,
                    measurement_role=role,
                    experiment="stability",
                )
                metrics.extend(m)
                predictions.extend(p)
                scalar_rows.append(
                    {
                        "group_id": run.group_id,
                        "run_id": run.run_id,
                        "split": run.split,
                        "instrument_id": run.instrument_id,
                        "protocol_name": run.protocol_name,
                        "category": run.category,
                        "subcategory": run.subcategory,
                        "level_name": run.level_name,
                        "measurement_name": measurement_config.name,
                        "measurement_role": role,
                        "measurement_sweep": measurement_config.sweep,
                        "prior_key": run.prior_key,
                        **scalar,
                    }
                )
        return metrics, predictions, scalar_rows

    # ------------------------------------------------------------------
    # Comparison and acceptance-rule selection
    # ------------------------------------------------------------------
    def _frame_for_comparison(
        self,
        metrics: pd.DataFrame,
        comparison: Mapping[str, Any],
    ) -> tuple[pd.Series, pd.Series] | None:
        role = str(comparison["measurement"])
        category = str(comparison["category"])
        subcategory = comparison.get("subcategory")
        level = str(comparison["level"])
        selected = metrics[
            (metrics["experiment"] == "stability")
            & (metrics["measurement_role"] == role)
            & (metrics["category"] == category)
            & (metrics["level_name"] == level)
        ]
        instrument_filter = str(comparison.get("instrument_filter", "all"))
        if instrument_filter != "all":
            selected = selected[selected["instrument_id"] == instrument_filter]
        if subcategory is not None:
            selected = selected[selected["subcategory"] == str(subcategory)]
        base = selected[selected["strategy"] == str(comparison["baseline"])]
        candidate = selected[selected["strategy"] == str(comparison["candidate"])]
        if base.empty or candidate.empty:
            return None
        baseline_group = base.groupby("group_id")["pixel_rmse_xy_nm"].mean()
        candidate_group = candidate.groupby("group_id")["pixel_rmse_xy_nm"].mean()
        common = baseline_group.index.intersection(candidate_group.index)
        if len(common) == 0:
            return None
        return baseline_group.loc[common], candidate_group.loc[common]

    def _comparison_mean(
        self,
        metrics: pd.DataFrame,
        comparison: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        frame = self._frame_for_comparison(metrics, comparison)
        if frame is None:
            return None
        baseline, candidate = frame
        improvement = baseline - candidate
        return {
            "name": str(comparison["name"]),
            "label": str(comparison.get("label", "")),
            "n_groups": int(len(improvement)),
            "mean_baseline_nm": float(baseline.mean()),
            "mean_candidate_nm": float(candidate.mean()),
            "mean_improvement_nm": float(improvement.mean()),
            "median_improvement_nm": float(improvement.median()),
            "win_fraction": float(np.mean(improvement > 0.0)),
            "worst_group_degradation_nm": float(improvement.min()),
            "baseline_strategy": str(comparison["baseline"]),
            "candidate_strategy": str(comparison["candidate"]),
            "measurement_role": str(comparison["measurement"]),
            "category": str(comparison["category"]),
            "subcategory": comparison.get("subcategory"),
            "level_name": str(comparison["level"]),
        }

    def _rule_coverage(
        self,
        metrics: pd.DataFrame,
        *,
        strategy: str,
        measurement_role: str = "primary",
    ) -> float:
        selected = metrics[
            (metrics["experiment"] == "stability")
            & (metrics["measurement_role"] == measurement_role)
            & (metrics["strategy"] == strategy)
        ]
        if selected.empty:
            return float("nan")
        return float(np.mean(~selected["fallback"].astype(bool)))

    def select_rule(
        self,
        rule_metrics: dict[str, pd.DataFrame],
    ) -> tuple[str, pd.DataFrame]:
        selection = self.config.rule_selection
        safety_names = [
            str(v)
            for v in selection.get(
                "safety_comparisons",
                [selection.get("safety_comparison", "safety_F2_vs_F0_nominal_frame")]
            )
        ]
        objective_names = [str(v) for v in selection.get("objective_comparisons", [])]
        max_degradation = float(selection.get("max_matched_degradation_nm", 0.05))
        min_coverage = float(selection.get("min_coverage", 0.25))
        rows: list[dict[str, Any]] = []
        for rule_name, metrics in rule_metrics.items():
            comparison_rows = [
                self._comparison_mean(metrics, item) for item in self.config.comparisons
            ]
            comparison_rows = [row for row in comparison_rows if row is not None]
            safety_values = []
            for name in safety_names:
                row = next((item for item in comparison_rows if item["name"] == name), None)
                safety_values.append(
                    float(row["mean_improvement_nm"])
                    if row is not None
                    else float("nan")
                )
            objective_values = []
            for name in objective_names:
                row = next((item for item in comparison_rows if item["name"] == name), None)
                if row is not None:
                    objective_values.append(float(row["mean_improvement_nm"]))
            coverage = self._rule_coverage(
                metrics, strategy="F2_online_nominal", measurement_role="primary"
            )
            safety_pass = bool(
                safety_values
                and all(
                    np.isfinite(value) and value >= -max_degradation
                    for value in safety_values
                )
            )
            rows.append(
                {
                    "rule_name": rule_name,
                    "safety_comparisons": json.dumps(safety_names),
                    "safety_improvements_nm": json.dumps(safety_values),
                    "max_matched_degradation_nm": max_degradation,
                    "safety_pass": safety_pass,
                    "coverage": coverage,
                    "min_coverage": min_coverage,
                    "coverage_pass": bool(
                        np.isfinite(coverage) and coverage >= min_coverage
                    ),
                    "objective_improvement_nm": float(np.mean(objective_values))
                    if objective_values
                    else float("nan"),
                    "objective_values": json.dumps(objective_values),
                }
            )
        frame = pd.DataFrame(rows)
        eligible = frame[frame["safety_pass"] & frame["coverage_pass"]].copy()
        if eligible.empty:
            selected = str(self.config.adaptation.get("primary_rule", "A1_frozen"))
            frame["selected"] = frame["rule_name"] == selected
            return selected, frame
        eligible = eligible.sort_values(
            ["objective_improvement_nm", "coverage"], ascending=[False, False]
        )
        selected = str(eligible.iloc[0]["rule_name"])
        frame["selected"] = frame["rule_name"] == selected
        return selected, frame

    # ------------------------------------------------------------------
    # Design freeze and run entry points
    # ------------------------------------------------------------------
    def _freeze_design(self, selected_rule: str, rule_table: pd.DataFrame) -> None:
        payload = {
            "phase": "3A.2",
            "status": "frozen_before_independent_evaluation",
            "development_split": "development",
            "evaluation_split": "evaluation",
            "selected_acceptance_rule": selected_rule,
            "primary_rule_baseline": str(
                self.config.adaptation.get("primary_rule", "A1_frozen")
            ),
            "measurement_primary": asdict(self.config.measurement_primary),
            "measurement_auxiliary": asdict(self.config.measurement_auxiliary),
            "primary_metric": self.config.primary_metric,
            "comparisons": self.config.comparisons,
            "thresholds": self.config.thresholds,
            "bootstrap": self.config.bootstrap,
            "rule_selection": self.config.rule_selection,
            "rule_selection_table": rule_table.to_dict(orient="records"),
            "strategies": list(self.config.strategies),
            "prior_calibration": {
                "n_replicates": self.config.prior_calibration.get("n_replicates", 4),
                "protocols": self.config.prior_calibration.get("protocols", []),
                "measurement": asdict(self.config.prior_measurement),
                "duration_s": self.config.prior_calibration.get("duration_s", self.config.t0_s),
            },
            "group_split": {
                "n_development_groups": int(self.config.modes["pilot"].n_groups),
                "n_evaluation_groups": int(self.config.modes["evaluation"].n_groups),
                "development_seed": self.config.development_seed,
                "evaluation_seed": self.config.evaluation_seed,
            },
            "fixed_before_evaluation": True,
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
        }
        (self.results_dir / "design_frozen.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        if self.mode_name == "pilot":
            root_design = self.project_root / "results" / "phase3a2" / "design_frozen.json"
            root_design.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self.design = payload

    def _save_tables(
        self,
        prefix: str,
        metrics: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        scalar_rows: list[dict[str, Any]] | None = None,
    ) -> pd.DataFrame:
        frame = pd.DataFrame(metrics)
        pred = pd.DataFrame(predictions)
        frame.to_csv(self.results_dir / f"{prefix}_metrics.csv", index=False)
        pred.to_csv(self.results_dir / f"{prefix}_predictions.csv", index=False)
        if scalar_rows is not None:
            pd.DataFrame(scalar_rows).to_csv(
                self.results_dir / f"{prefix}_scalar_fits.csv", index=False
            )
        return frame

    def run_pilot(self) -> dict[str, Any]:
        self._write_environment_and_config()
        self._write_group_assignments()
        self.instruments = build_phase3a2_instruments(
            self.service,
            self.config,
            split="development",
            n_instruments=int(self.mode.n_instruments),
        )
        if self.mode.include_prior:
            self._build_prior_table(self.instruments)
        else:
            self.prior_table = {}
        self.run_specs = build_phase3a2_groups(
            self.project_root,
            self.config,
            split="development",
            instruments=self.instruments,
            protocols=self.protocols,
            n_groups=int(self.mode.n_groups),
        )
        primary_rule = str(self.config.adaptation.get("primary_rule", "A1_frozen"))
        timing_metrics: list[dict[str, Any]] = []
        timing_predictions: list[dict[str, Any]] = []
        if self.mode.include_timing:
            timing_metrics, timing_predictions = self._run_timing_sweep(
                self.run_specs, rule_name=primary_rule
            )
            self._save_tables("pilot_timing", timing_metrics, timing_predictions)
        stability_metrics, stability_predictions, stability_scalar = self._run_stability(
            self.run_specs,
            rule_name=primary_rule,
            measurement_configs=[self.config.measurement_primary, self.config.measurement_auxiliary],
            measurement_roles=["primary", "auxiliary"],
        )
        self._save_tables(
            "pilot_stability",
            stability_metrics,
            stability_predictions,
            stability_scalar,
        )
        rule_metrics: dict[str, pd.DataFrame] = {}
        for rule_name in self.rules:
            if rule_name == primary_rule:
                candidate = pd.DataFrame(stability_metrics)
                candidate = candidate[candidate["measurement_role"] == "primary"]
            else:
                metrics, _, _ = self._run_stability(
                    self.run_specs,
                    rule_name=rule_name,
                    measurement_configs=[self.config.measurement_primary],
                    measurement_roles=["primary"],
                )
                candidate = pd.DataFrame(metrics)
            rule_metrics[rule_name] = candidate
        selected_rule, rule_table = self.select_rule(rule_metrics)
        rule_table.to_csv(self.results_dir / "acceptance_rule_selection.csv", index=False)
        self._freeze_design(selected_rule, rule_table)
        manifest = {
            "phase": "3A.2",
            "mode": "pilot",
            "status": "development_pilot_completed",
            "n_instruments": len(self.instruments),
            "n_groups": len({run.group_id for run in self.run_specs}),
            "n_runs": len(self.run_specs),
            "n_timing_runs": int(len(pd.DataFrame(timing_metrics))) if timing_metrics else 0,
            "n_stability_rows": int(len(stability_metrics)),
            "selected_rule": selected_rule,
            "primary_rule_baseline": primary_rule,
            "prior_calibration_runs": int(len(self.prior_rows)),
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "runtime_s": float(time.perf_counter() - self._start_perf),
        }
        (self.results_dir / "phase3a2_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        self._write_metrics_records(self.run_specs, "pilot")
        return manifest

    def run_evaluation(self) -> dict[str, Any]:
        design_path = self.project_root / "results" / "phase3a2" / "design_frozen.json"
        if not design_path.exists():
            raise FileNotFoundError(
                "Run the development pilot and freeze design_frozen.json before evaluation"
            )
        self.design = json.loads(design_path.read_text(encoding="utf-8"))
        self._write_environment_and_config()
        self._write_group_assignments()
        self.instruments = build_phase3a2_instruments(
            self.service,
            self.config,
            split="evaluation",
            n_instruments=int(self.mode.n_instruments),
        )
        self._build_prior_table(self.instruments)
        self.run_specs = build_phase3a2_groups(
            self.project_root,
            self.config,
            split="evaluation",
            instruments=self.instruments,
            protocols=self.protocols,
            n_groups=int(self.mode.n_groups),
        )
        selected_rule = str(self.design["selected_acceptance_rule"])
        metrics, predictions, scalar_rows = self._run_stability(
            self.run_specs,
            rule_name=selected_rule,
            measurement_configs=[self.config.measurement_primary, self.config.measurement_auxiliary],
            measurement_roles=["primary", "auxiliary"],
        )
        self._save_tables("evaluation", metrics, predictions, scalar_rows)
        self._write_metrics_records(self.run_specs, "evaluation")
        manifest = {
            "phase": "3A.2",
            "mode": "evaluation",
            "status": "independent_evaluation_completed",
            "selected_rule": selected_rule,
            "n_instruments": len(self.instruments),
            "n_groups": len({run.group_id for run in self.run_specs}),
            "n_runs": len(self.run_specs),
            "n_metric_rows": int(len(metrics)),
            "n_prediction_rows": int(len(predictions)),
            "n_prior_runs": int(len(self.prior_rows)),
            "development_groups_not_used_for_selection": True,
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "runtime_s": float(time.perf_counter() - self._start_perf),
        }
        (self.results_dir / "phase3a2_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    def _write_metrics_records(
        self,
        specs: Sequence[Phase3A2RunSpec],
        prefix: str,
    ) -> None:
        rows = [
            {
                "group_id": spec.group_id,
                "run_id": spec.run_id,
                "split": spec.split,
                "instrument_id": spec.instrument_id,
                "protocol_name": spec.protocol_name,
                "category": spec.category,
                "subcategory": spec.subcategory,
                "level_name": spec.level_name,
                "f_level_1_per_K": float(spec.f_level_1_per_K),
                "f_run_offset_1_per_K": float(spec.f_run_offset_1_per_K),
                "f_at_origin_1_per_K": float(
                    spec.truth.metadata.get("phase3a2_f_at_origin", float("nan"))
                ),
                "f_min_1_per_K": float(
                    spec.truth.metadata.get("phase3a2_f_min", float("nan"))
                ),
                "f_max_1_per_K": float(
                    spec.truth.metadata.get("phase3a2_f_max", float("nan"))
                ),
                "prior_key": spec.prior_key,
            }
            for spec in specs
        ]
        pd.DataFrame(rows).to_csv(
            self.results_dir / f"{prefix}_run_cases.csv", index=False
        )
