"""Phase 3A.1 orchestration: causal interaction-strength identification.

This stage is development only.  It does not open the sealed confirmation
protocols, does not train a neural network, and does not run Phase 3B/3C.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

from .drift_model import drift_at_times
from .phase3_config import file_sha256
from .phase3_forecast import (
    apply_history_operator,
    fit_hidden_mode_observer,
    interpolate_theta,
    observer_future_correction,
    physical_increment,
)
from .phase3_pipeline import Phase3ARunner
from .phase3_simulation import (
    dense_xy_history,
    filter_xy_history,
    stable_seed,
    temperature_history,
)
from .phase3a1_config import Phase3A1Config, config_as_dict, load_phase3a1_config
from .phase3a1_estimation import (
    A1Decomposition,
    A1FitResult,
    _project_out,
    build_a1_linear_system_decomposition,
    extension_forecast_xy_decomposition,
    fit_a1_candidates,
    fit_method,
    load_a1_decompositions,
)
from .phase3a1_simulation import (
    A1History,
    A1PriorCalibrationSpec,
    A1RunSpec,
    build_a1_groups,
    make_a1_histories,
    make_prior_calibration_specs,
)
from .raster_scan import simulate_raster_scan
from .synthetic_benchmark import GeneralDriftTrajectory


SCENARIO_PREFIX = "a1"


@dataclass
class A1PriorStats:
    strength_name: str
    strength_value: float
    a_mean: float
    a_std: float
    n_runs: int


class Phase3A1Runner:
    """Execute the Phase 3A.1 development study."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        mode: str = "pilot",
        stage: str = "3a1",
    ) -> None:
        if stage != "3a1":
            raise ValueError("Phase3A1Runner requires stage='3a1'")
        self.project_root = Path(project_root).resolve()
        self.config = load_phase3a1_config(self.project_root / "configs" / "phase3a1.yaml")
        self.mode_name = str(mode)
        self.mode = self.config.mode(self.mode_name)
        self.seed_namespace = "exploratory" if self.mode_name == "exploratory" else "replication"
        self.results_dir = self.project_root / "results" / "phase3" / "3a1" / self.mode_name
        self.results_dir.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "audit", "verification"):
            (self.results_dir / name).mkdir(exist_ok=True)

        # Read-only service for the preserved thermal/instrument machinery.
        self.service = Phase3ARunner(self.project_root, mode="quick", stage="3a")
        self.protocols = self.service.protocols
        self.i0 = self.service.i0
        self.decompositions = load_a1_decompositions(self.project_root)
        if self.config.primary_decomposition not in self.decompositions:
            raise ValueError("Primary decomposition is not available")
        self.decomposition = self.decompositions[self.config.primary_decomposition]
        self.prior_stats: dict[str, A1PriorStats] = {}
        self.run_specs: list[A1RunSpec] = []
        self.prior_rows: list[dict[str, Any]] = []
        self.image_cache: dict[Any, tuple[Any, float]] = {}
        self._start_time = time.perf_counter()
        self._start_unix_s = time.time()

    # ------------------------------------------------------------------
    # Configuration, manifests, environment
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
            "mode": self.mode_name,
            "stage": "3a1",
            "seed_namespace": self.seed_namespace,
            "synthetic_only": True,
            "neural_networks_trained": False,
            "sealed_protocols_accessed": False,
        }
        (self.results_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
        cfg = config_as_dict(self.config)
        cfg["selected_mode"] = {"name": self.mode_name, "n_groups": self.mode.n_groups}
        (self.results_dir / "phase3a1_config.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )

    def _write_frozen_design(self) -> None:
        payload = {
            "phase": "3A.1",
            "mode": self.mode_name,
            "seed_namespace": self.seed_namespace,
            "random_seed": int(
                self.config.exploratory_seed
                if self.mode_name == "exploratory"
                else self.config.random_seed
            ),
            "n_groups": int(self.mode.n_groups),
            "protocol_cycle": list(self.config.development_protocol_cycle),
            "strength_groups_1_per_K": [
                [str(k), float(v)] for k, v in self.config.strength_groups_1_per_K
            ],
            "combined_strength_group": self.config.combined_strength_group,
            "primary_cadence": self.config.primary_cadence,
            "primary_budget": self.config.primary_budget,
            "primary_track": self.config.primary_track,
            "primary_decomposition": self.config.primary_decomposition,
            "deployable_mode_policy": self.config.deployable_mode_policy,
            "primary_metric": self.config.primary_metric,
            "provisional_matched_degradation_nm": float(
                self.config.provisional_matched_degradation_nm
            ),
            "provisional_min_useful_improvement_nm": float(
                self.config.provisional_min_useful_improvement_nm
            ),
            "tolerance_basis": (
                "Provisional pilot-scale tolerances from the Phase 3A error scale; "
                "no application-derived requirement was available. Practical "
                "acceptance is therefore reported as effect sizes and left undecided."
            ),
            "gating": {
                "min_independent_contrasts": int(self.config.min_independent_contrasts),
                "max_conditional_se_a": float(self.config.max_conditional_se_a),
                "min_abs_a_update": float(self.config.min_abs_a_update),
                "max_abs_a_deviation": float(self.config.max_abs_a_deviation),
                "max_abs_mode_K": float(self.config.max_abs_mode_K),
                "max_mode_condition_number": float(
                    self.config.max_mode_condition_number
                ),
                "hard_rejection_sd_a": float(self.config.hard_rejection_sd_a),
                "hard_rejection_sd_mode": float(self.config.hard_rejection_sd_mode),
            },
            "calibration_budgets": {
                "zero": {
                    "fallback": "M3",
                    "description": "no interaction calibration",
                },
                "nominal": {
                    "fallback": "TCpl_nominal",
                    "a_prior_mean": 1.0,
                    "description": "Phase 3A nominal-strength calibration runs only",
                },
                "prior": {
                    "fallback": "TCpl_prior",
                    "description": (
                        "offline recalibration on prior runs from the same fixed-strength "
                        "instrument; declared budget is the prior-run calibration set"
                    ),
                },
            },
            "sealed_protocols_accessed": False,
            "frozen_before_test_groups": True,
            "note": (
                "Settings were fixed before the fresh replication groups were generated. "
                "The original 3A groups were exploratory; no fresh-group outcome was "
                "used to choose thresholds."
            ),
        }
        (self.results_dir / "frozen_design.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Prior-run calibration budget
    # ------------------------------------------------------------------
    def _dense_prior_history(self, truth: Any, seed: int) -> A1History:
        history = dense_xy_history(
            truth,
            end_time_s=self.config.t0_s,
            latency_s=self.config.dense_xy_latency_s,
            sigma_nm=self.config.xy_noise_std_nm,
            random_seed=int(seed),
            noise_scale=1.0,
        )
        n = history.values_nm.shape[0]
        return A1History(
            name="prior_dense",
            history=history,
            covariance_x_nm2=np.diag(np.full(n, float(self.config.xy_noise_std_nm[0]) ** 2)),
            covariance_y_nm2=np.diag(np.full(n, float(self.config.xy_noise_std_nm[1]) ** 2)),
            z_axis_nuisance=None,
            independent_contrasts_per_axis=int(n),
            reference_noise_std_nm=0.0,
            frame_noise_std_nm=tuple(float(v) for v in self.config.xy_noise_std_nm),
        )

    def _fit_prior_calibration(self) -> None:
        specs = make_prior_calibration_specs(
            self.config,
            protocols=self.protocols,
            i0=self.i0,
        )
        rows: list[dict[str, Any]] = []
        for spec in specs:
            # The preserved 3A context cache is keyed by protocol/thermal only.
            # Clear it so each prior run uses its own temperature-noise history.
            self.service.context_cache.clear()
            temp = temperature_history(
                spec.truth,
                decision_time_s=self.config.t0_s,
                latency_s=self.config.temperature_latency_s,
                sigma_C=self.config.temperature_noise_std_C,
                random_seed=int(spec.seed),
                noise_scale=1.0,
            )
            context = self.service._t_context(
                spec.protocol_name,
                self.decomposition.thermal_config,
                temp,
            )
            history = self._dense_prior_history(spec.truth, spec.seed)
            system = build_a1_linear_system_decomposition(
                self.decomposition,
                np.asarray(context["result"].time_s, dtype=float),
                np.asarray(context["theta_t_grid"], dtype=float),
                history,
                decision_time_s=self.config.t0_s,
                mode_window_s=self.config.mode_window_s,
                name="prior_dense",
            )
            # Broad training-only prior for offline recalibration of a.
            fit, _ = fit_method(
                system,
                "scalar",
                prior_a_mean=1.0,
                prior_a_std=10.0,
                prior_c_std=self.config.mode_prior_std_K,
            )
            rows.append(
                {
                    "strength_name": spec.strength_name,
                    "strength_value": float(spec.strength_value),
                    "protocol_name": spec.protocol_name,
                    "replicate": int(spec.replicate),
                    "run_id": spec.run_id,
                    "random_seed": int(spec.seed),
                    "a_hat_offline": float(fit.a_hat),
                    "a_posterior_sd": float(fit.a_posterior_sd),
                    "conditional_information_a": float(
                        system.diagnostics["conditional_information_a"]
                    ),
                    "conditional_se_a": float(system.diagnostics["conditional_se_a"]),
                }
            )
        frame = pd.DataFrame(rows)
        frame.to_csv(self.results_dir / "prior_calibration_runs.csv", index=False)
        for label, group in frame.groupby("strength_name"):
            values = group["a_hat_offline"].to_numpy(dtype=float)
            self.prior_stats[str(label)] = A1PriorStats(
                strength_name=str(label),
                strength_value=float(group["strength_value"].iloc[0]),
                a_mean=float(np.mean(values)),
                a_std=float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                n_runs=int(values.size),
            )
        payload = {
            "prior_calibration_runs": int(len(frame)),
            "strengths": {
                key: asdict(value) for key, value in self.prior_stats.items()
            },
            "note": (
                "Prior runs are independent of the evaluation groups and are a separate "
                "declared calibration budget. The online estimator uses the prior mean "
                "only as a training prior; test truth and strength labels are not inputs."
            ),
        }
        (self.results_dir / "prior_calibration.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        self.prior_rows = rows

    # ------------------------------------------------------------------
    # Forecast construction
    # ------------------------------------------------------------------
    def _prior_mean(self, strength_name: str) -> float:
        stats = self.prior_stats.get(strength_name)
        return float(stats.a_mean) if stats is not None else 1.0

    def _extension_forecast(
        self,
        context: Mapping[str, Any],
        query_times_s: np.ndarray,
        *,
        theta_key: str,
        a: float,
        c: np.ndarray,
    ) -> np.ndarray:
        theta_query = np.asarray(context["theta_t_query"], dtype=float)
        return extension_forecast_xy_decomposition(
            self.decomposition,
            theta_query=theta_query,
            theta_t0=np.asarray(context["theta_t0"], dtype=float),
            query_times_s=query_times_s,
            decision_time_s=self.config.t0_s,
            a=float(a),
            c=np.asarray(c, dtype=float),
            mode_window_s=self.config.mode_window_s,
        )

    def _m3_forecast(
        self,
        context: Mapping[str, Any],
        query_times_s: np.ndarray,
    ) -> np.ndarray:
        return physical_increment(
            self.service.models["M3"],
            np.asarray(context["theta_t0"], dtype=float),
            np.asarray(context["theta_t_query"], dtype=float),
        )

    def _old_observer_forecast(
        self,
        *,
        context: Mapping[str, Any],
        history_full: Any,
        query_times_s: np.ndarray,
    ) -> tuple[np.ndarray, Any, np.ndarray]:
        """The preserved 3A local observer on M3, used as a comparator."""

        window_history = filter_xy_history(
            history_full,
            decision_time_s=self.config.t0_s,
            window_s=self.config.mode_window_s,
        )
        fit = fit_hidden_mode_observer(
            self.service.models["M3"],
            theta_past=np.asarray(context["theta_t_past"], dtype=float),
            past_time_s=np.asarray(context["past_time_s"], dtype=float),
            history=window_history,
            decision_time_s=self.config.t0_s,
            prior_std_K=float(self.service.config.observer_prior_std_K),
            window_s=self.config.mode_window_s,
            max_abs_prior_sd=float(self.service.config.observer_max_abs_prior_sd),
        )
        base = self._m3_forecast(context, query_times_s)
        if fit.fallback:
            return base, fit, np.zeros(2, dtype=float)
        corr = observer_future_correction(
            self.service.models["M3"],
            theta_future=np.asarray(context["theta_t_query"], dtype=float),
            theta_t0=np.asarray(context["theta_t0"], dtype=float),
            query_times_s=query_times_s,
            decision_time_s=self.config.t0_s,
            delta_K=fit.delta_K,
        )
        return base + corr, fit, fit.delta_K

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------
    def _evaluate_run(self, spec: A1RunSpec) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # Never reuse a temperature-conditioned context across latent runs:
        # the preserved 3A cache key does not include the observation history.
        self.service.context_cache.clear()
        histories = make_a1_histories(spec, self.config)
        temp = histories["temperature"]
        theta_ctx_t = self.service._t_context(
            spec.protocol_name,
            self.decomposition.thermal_config,
            temp,
        )
        theta_ctx_u = dict(
            self.service._u_context(
                spec.protocol_name,
                self.decomposition.thermal_config,
            )
        )
        theta_ctx_u["theta_t_grid"] = theta_ctx_u["theta"]
        pixel_times = self.service._pixel_times()
        horizon_times = self.service.horizon_times_s
        scan = self.service._truth_scan(spec)
        true_pixel = scan.drift_nm.reshape(-1, 3)[:, :2].copy()
        valid = scan.valid_mask.reshape(-1).copy()
        true_horizon = self.service._truth_horizon_increment(spec)[:, :2]
        prior_mean = self._prior_mean(spec.strength_name)

        # Prepare contexts with theta at the required query grids.
        def with_query_theta(ctx: Mapping[str, Any], times: np.ndarray) -> dict[str, Any]:
            out = dict(ctx)
            out["theta_t_query"] = interpolate_theta(
                np.asarray(ctx["theta_t_grid"], dtype=float),
                np.asarray(ctx["result"].time_s, dtype=float),
                times,
            )
            return out

        ctx_t_pixel = with_query_theta(theta_ctx_t, pixel_times)
        ctx_t_horizon = with_query_theta(theta_ctx_t, horizon_times)
        ctx_u_pixel = with_query_theta(theta_ctx_u, pixel_times)
        ctx_u_horizon = with_query_theta(theta_ctx_u, horizon_times)
        # A small 1-second forecast grid for the raster image diagnostic.
        grid_times = np.asarray(ctx_t_pixel["result"].time_s, dtype=float)
        grid_mask = (grid_times >= self.config.t0_s - 1.0e-9) & (
            grid_times <= self.config.t0_s + self.config.frame_time_s + 1.0e-9
        )
        image_times = grid_times[grid_mask]
        ctx_t_image = with_query_theta(theta_ctx_t, image_times)
        ctx_u_image = with_query_theta(theta_ctx_u, image_times)

        track_defs = {
            "U": ("U", None, False, ctx_u_pixel, ctx_u_horizon, ctx_u_image),
            "T": ("T", None, True, ctx_t_pixel, ctx_t_horizon, ctx_t_image),
            "T+XY_dense": ("T+XY", "dense", True, ctx_t_pixel, ctx_t_horizon, ctx_t_image),
            "T+XY_sparse_window": (
                "T+XY",
                "sparse_window",
                True,
                ctx_t_pixel,
                ctx_t_horizon,
                ctx_t_image,
            ),
            "T+XY_sparse_released": (
                "T+XY",
                "sparse_released",
                True,
                ctx_t_pixel,
                ctx_t_horizon,
                ctx_t_image,
            ),
        }
        metrics: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []

        for track, (
            input_set,
            history_name,
            has_temperature,
            ctx_pixel,
            ctx_horizon,
            ctx_image,
        ) in track_defs.items():
            history_full = histories.get(history_name) if history_name else None
            # Common Z fallback for all XY methods: M3 predicted Z on the same
            # information set. No true Z is inserted.
            m3_image_z = self._m3_forecast(ctx_image, image_times)[:, 2]
            # Fit information only from the causal history and T context.
            system = None
            fits_nominal: dict[str, A1FitResult] = {}
            fits_prior: dict[str, A1FitResult] = {}
            old_observer_fit = None
            old_observer_c = np.zeros(2, dtype=float)
            if history_full is not None:
                system = build_a1_linear_system_decomposition(
                    self.decomposition,
                    np.asarray(theta_ctx_t["result"].time_s, dtype=float),
                    np.asarray(theta_ctx_t["theta_t_grid"], dtype=float),
                    history_full,
                    decision_time_s=self.config.t0_s,
                    mode_window_s=self.config.mode_window_s,
                    name=track,
                )
                fits_nominal = fit_a1_candidates(
                    system,
                    prior_a_mean=1.0,
                    prior_a_std=self.config.a_prior_std,
                    prior_c_std=self.config.mode_prior_std_K,
                    min_independent_contrasts=self.config.min_independent_contrasts,
                    max_conditional_se_a=self.config.max_conditional_se_a,
                    max_abs_a_deviation=self.config.max_abs_a_deviation,
                    max_abs_mode_K=self.config.max_abs_mode_K,
                    max_mode_condition_number=self.config.max_mode_condition_number,
                    hard_rejection_sd_a=self.config.hard_rejection_sd_a,
                    hard_rejection_sd_mode=self.config.hard_rejection_sd_mode,
                    deployable_mode_policy=self.config.deployable_mode_policy,
                    min_abs_a_update=self.config.min_abs_a_update,
                )
                fits_prior = fit_a1_candidates(
                    system,
                    prior_a_mean=prior_mean,
                    prior_a_std=self.config.a_prior_std,
                    prior_c_std=self.config.mode_prior_std_K,
                    min_independent_contrasts=self.config.min_independent_contrasts,
                    max_conditional_se_a=self.config.max_conditional_se_a,
                    max_abs_a_deviation=self.config.max_abs_a_deviation,
                    max_abs_mode_K=self.config.max_abs_mode_K,
                    max_mode_condition_number=self.config.max_mode_condition_number,
                    hard_rejection_sd_a=self.config.hard_rejection_sd_a,
                    hard_rejection_sd_mode=self.config.hard_rejection_sd_mode,
                    deployable_mode_policy=self.config.deployable_mode_policy,
                    min_abs_a_update=self.config.min_abs_a_update,
                )
                if input_set == "T+XY":
                    _, old_observer_fit, old_observer_c = self._old_observer_forecast(
                        context=ctx_t_pixel,
                        history_full=history_full.history,
                        query_times_s=pixel_times,
                    )

            def fallback_a(budget: str) -> float:
                if budget == "zero":
                    return 0.0
                if budget == "nominal":
                    return 1.0
                return float(prior_mean)

            def forecast(method: str, budget: str = "nominal", query: str = "pixel") -> tuple[np.ndarray, float, np.ndarray, Any]:
                ctx = {
                    "pixel": ctx_pixel,
                    "horizon": ctx_horizon,
                    "image": ctx_image,
                }[query]
                times = {"pixel": pixel_times, "horizon": horizon_times, "image": image_times}[query]
                if method == "M3":
                    return self._m3_forecast(ctx, times), np.nan, np.zeros(2), None
                if method == "TCpl_nominal":
                    return self._extension_forecast(ctx, times, theta_key="T", a=1.0, c=np.zeros(2)), 1.0, np.zeros(2), None
                if method == "TCpl_prior":
                    return self._extension_forecast(ctx, times, theta_key="T", a=float(prior_mean), c=np.zeros(2)), float(prior_mean), np.zeros(2), None
                if method == "old_observer_M3":
                    return self._old_observer_forecast(
                        context=ctx,
                        history_full=history_full.history,
                        query_times_s=times,
                    )[0], np.nan, old_observer_c if query == "pixel" else np.zeros(2), old_observer_fit
                fits = fits_prior if method.endswith("_prior") else fits_nominal
                key_map = {
                    "A1_scalar": "scalar",
                    "A1_modes": "modes",
                    "A1_combined": "combined",
                    "A1_combined_hard": "combined_hard",
                    "A1_adaptive": "adaptive",
                    "A1_adaptive_prior": "adaptive",
                }
                key = key_map.get(method)
                if key is None or key not in fits:
                    return self._extension_forecast(
                        ctx,
                        times,
                        theta_key="T",
                        a=fallback_a(budget),
                        c=np.zeros(2),
                    ), fallback_a(budget), np.zeros(2), None
                fit = fits[key]
                if fit.fallback:
                    return self._extension_forecast(
                        ctx,
                        times,
                        theta_key="T",
                        a=fallback_a(budget),
                        c=np.zeros(2),
                    ), fallback_a(budget), np.zeros(2), fit
                return self._extension_forecast(
                    ctx,
                    times,
                    theta_key="T",
                    a=fit.a_hat,
                    c=fit.c_hat,
                ), fit.a_hat, fit.c_hat, fit

            if track in {"U", "T"}:
                methods = [
                    ("M3", "zero"),
                    ("TCpl_nominal", "nominal"),
                    ("TCpl_prior", "prior"),
                    ("A1_adaptive", "nominal"),
                    ("A1_adaptive_prior", "prior"),
                ]
            elif track == "T+XY_sparse_window":
                methods = [
                    ("M3", "zero"),
                    ("TCpl_nominal", "nominal"),
                    ("TCpl_prior", "prior"),
                    ("old_observer_M3", "nominal"),
                    ("A1_adaptive", "nominal"),
                    ("A1_adaptive_prior", "prior"),
                ]
            else:
                methods = [
                    ("M3", "zero"),
                    ("TCpl_nominal", "nominal"),
                    ("TCpl_prior", "prior"),
                    ("old_observer_M3", "nominal"),
                    ("A1_scalar", "nominal"),
                    ("A1_modes", "nominal"),
                    ("A1_combined", "nominal"),
                    ("A1_combined_hard", "nominal"),
                    ("A1_adaptive", "nominal"),
                    ("A1_adaptive_prior", "prior"),
                ]
            for method, budget in methods:
                pred_pixel, a_hat, c_hat, fit_obj = forecast(method, budget, "pixel")
                pred_horizon, _, _, _ = forecast(method, budget, "horizon")
                pred_image_xy, _, _, _ = forecast(method, budget, "image")
                pred_pixel = np.asarray(pred_pixel, dtype=float)[:, :2]
                pred_horizon = np.asarray(pred_horizon, dtype=float)[:, :2]
                pred_image_xy = np.asarray(pred_image_xy, dtype=float)[:, :2]
                image_rmse = self._render_predicted_image(
                    spec,
                    pred_xy_1s=pred_image_xy,
                    z_1s=m3_image_z,
                    true_scan=scan,
                    image_times=image_times,
                )
                err = pred_pixel - true_pixel
                err_valid = err[valid]
                euclid = np.hypot(err_valid[:, 0], err_valid[:, 1])
                primary = float(np.sqrt(np.mean(np.sum(err_valid**2, axis=1))))
                endpoint = float(
                    np.hypot(
                        pred_horizon[-1, 0] - true_horizon[-1, 0],
                        pred_horizon[-1, 1] - true_horizon[-1, 1],
                    )
                )
                fallback_flag = bool(fit_obj.fallback) if fit_obj is not None else False
                acceptance_reason = (
                    getattr(fit_obj, "acceptance_reason", "")
                    if fit_obj is not None
                    else ""
                )
                if method in {"M3", "TCpl_nominal", "TCpl_prior"}:
                    acceptance_reason = "frozen_comparator"
                if method == "old_observer_M3" and fit_obj is not None:
                    acceptance_reason = (
                        "old_observer_fallback" if fit_obj.fallback else "old_observer_accepted"
                    )
                diag = {}
                if system is not None:
                    diag = {
                        "conditional_information_a": float(
                            system.diagnostics["conditional_information_a"]
                        ),
                        "conditional_se_a": float(system.diagnostics["conditional_se_a"]),
                        "mode_rank": int(system.diagnostics["mode_rank"]),
                        "mode_condition_number": float(
                            system.diagnostics["mode_condition_number"]
                        ),
                        "mode_singular_values": json.dumps(
                            system.diagnostics["mode_singular_values"]
                        ),
                        "full_singular_values": json.dumps(
                            system.diagnostics["full_singular_values"]
                        ),
                        "n_independent_contrasts": int(
                            system.n_independent_contrasts
                        ),
                        "n_obs_per_axis": int(system.n_obs_per_axis),
                        "whitened_dimensions": int(
                            system.diagnostics["whitened_dimensions"]
                        ),
                    }
                metrics.append(
                    {
                        "group_id": spec.group_id,
                        "run_id": spec.run_id,
                        "kind": spec.kind,
                        "strength_name": spec.strength_name,
                        "strength_value": float(spec.strength_value),
                        "member": spec.member,
                        "protocol_name": spec.protocol_name,
                        "track": track,
                        "input_set": input_set,
                        "history": history_name or "none",
                        "method": method,
                        "budget": budget,
                        "primary_cadence": track == f"T+XY_{self.config.primary_cadence}",
                        "pixel_rmse_xy_nm": primary,
                        "pixel_rmse_x_nm": float(np.sqrt(np.mean(err_valid[:, 0] ** 2))),
                        "pixel_rmse_y_nm": float(np.sqrt(np.mean(err_valid[:, 1] ** 2))),
                        "pixel_p95_xy_nm": float(np.percentile(euclid, 95.0)),
                        "endpoint_error_xy_nm": endpoint,
                        "image_rmse_m3z_nm": image_rmse,
                        "a_hat": float(a_hat) if np.isfinite(a_hat) else float("nan"),
                        "c_frame_hat_K": float(c_hat[0]),
                        "c_scanner_hat_K": float(c_hat[1]),
                        "fallback": fallback_flag,
                        "acceptance_reason": acceptance_reason,
                        "n_obs_per_axis": diag.get("n_obs_per_axis", 0),
                        "n_independent_contrasts": diag.get(
                            "n_independent_contrasts", 0
                        ),
                        "conditional_information_a": diag.get(
                            "conditional_information_a", float("nan")
                        ),
                        "conditional_se_a": diag.get("conditional_se_a", float("nan")),
                        "mode_rank": diag.get("mode_rank", 0),
                        "mode_condition_number": diag.get(
                            "mode_condition_number", float("nan")
                        ),
                        "mode_singular_values": diag.get("mode_singular_values", ""),
                        "full_singular_values": diag.get("full_singular_values", ""),
                        "observer_fallback": old_observer_fit.fallback
                        if (method == "old_observer_M3" and old_observer_fit is not None)
                        else False,
                        "valid_fraction": float(np.mean(valid)),
                        "n_pixels": int(true_pixel.shape[0]),
                    }
                )
                for idx, h in enumerate(self.config.horizons_s):
                    predictions.append(
                        {
                            "group_id": spec.group_id,
                            "run_id": spec.run_id,
                            "kind": spec.kind,
                            "strength_name": spec.strength_name,
                            "member": spec.member,
                            "track": track,
                            "method": method,
                            "budget": budget,
                            "horizon_s": float(h),
                            "pred_x_nm": float(pred_horizon[idx, 0]),
                            "pred_y_nm": float(pred_horizon[idx, 1]),
                            "true_x_nm": float(true_horizon[idx, 0]),
                            "true_y_nm": float(true_horizon[idx, 1]),
                            "error_xy_nm": float(
                                np.hypot(
                                    pred_horizon[idx, 0] - true_horizon[idx, 0],
                                    pred_horizon[idx, 1] - true_horizon[idx, 1],
                                )
                            ),
                        }
                    )
        return metrics, predictions

    # ------------------------------------------------------------------
    # Image diagnostic and metrics
    # ------------------------------------------------------------------
    def _render_predicted_image(
        self,
        spec: A1RunSpec,
        *,
        pred_xy_1s: np.ndarray,
        z_1s: np.ndarray,
        true_scan: Any,
        image_times: np.ndarray,
    ) -> float:
        times = np.asarray(image_times, dtype=float)
        displacement = np.column_stack(
            [
                np.asarray(pred_xy_1s, dtype=float)[:, 0],
                np.asarray(pred_xy_1s, dtype=float)[:, 1],
                np.asarray(z_1s, dtype=float),
            ]
        )
        cache_key = (
            spec.run_id,
            hashlib.sha256(displacement.tobytes()).hexdigest(),
        )
        if cache_key in self.image_cache:
            return self.image_cache[cache_key][1]
        trajectory = GeneralDriftTrajectory(
            time_s=times,
            displacement_nm=displacement,
            velocity_nm_s=np.zeros_like(displacement),
            theta=np.zeros((times.size, 5), dtype=float),
            mode_contributions_nm=np.zeros((times.size, 3, 5), dtype=float),
            feature_names=(
                "holder_mean",
                "east_west_difference",
                "north_south_difference",
                "frame",
                "scanner",
            ),
            coupling_matrix=np.zeros((3, 5), dtype=float),
            config=None,
        )
        scan = simulate_raster_scan(
            trajectory,
            self.service.surface,
            self.service.scan_config,
            self.protocols[spec.protocol_name],
        )
        value = float(
            np.sqrt(
                np.mean(
                    (scan.image_xyz_nm[true_scan.valid_mask] - true_scan.image_xyz_nm[true_scan.valid_mask])
                    ** 2
                )
            )
        )
        self.image_cache[cache_key] = (scan, value)
        return value

    # ------------------------------------------------------------------
    # Tables, acceptance diagnostics, and group-level comparisons
    # ------------------------------------------------------------------
    def _write_tables(
        self,
        metrics: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
    ) -> pd.DataFrame:
        frame = pd.DataFrame(metrics)
        pred = pd.DataFrame(predictions)
        frame.to_csv(self.results_dir / "run_metrics.csv", index=False)
        pred.to_csv(self.results_dir / "run_predictions.csv", index=False)
        group = [
            "track",
            "input_set",
            "history",
            "method",
            "budget",
            "kind",
            "strength_name",
        ]
        summary = (
            frame.groupby(group, dropna=False)
            .agg(
                n_runs=("run_id", "size"),
                n_groups=("group_id", "nunique"),
                mean_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "mean"),
                median_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "median"),
                mean_pixel_p95_xy_nm=("pixel_p95_xy_nm", "mean"),
                mean_endpoint_error_xy_nm=("endpoint_error_xy_nm", "mean"),
                mean_image_rmse_m3z_nm=("image_rmse_m3z_nm", "mean"),
                fallback_rate=("fallback", "mean"),
            )
            .reset_index()
        )
        summary.to_csv(self.results_dir / "summary_by_method.csv", index=False)
        accepted = frame[frame["acceptance_reason"].str.startswith("accepted", na=False)]
        if not accepted.empty:
            accepted_summary = (
                accepted.groupby(group, dropna=False)
                .agg(
                    n_runs=("run_id", "size"),
                    n_groups=("group_id", "nunique"),
                    mean_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "mean"),
                    median_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "median"),
                )
                .reset_index()
            )
            accepted_summary.to_csv(
                self.results_dir / "summary_conditional_accepted.csv", index=False
            )
        acceptance = (
            frame.groupby(
                [
                    "kind",
                    "track",
                    "history",
                    "method",
                    "budget",
                    "acceptance_reason",
                ],
                dropna=False,
            )
            .agg(n=("run_id", "size"), mean_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "mean"))
            .reset_index()
        )
        acceptance.to_csv(self.results_dir / "acceptance_rates.csv", index=False)
        diagnostics = frame[
            frame["method"].str.startswith("A1_")
            | (frame["method"] == "old_observer_M3")
        ].copy()
        diagnostics.to_csv(
            self.results_dir / "observer_diagnostics.csv", index=False
        )
        return frame

    def _group_values(
        self,
        frame: pd.DataFrame,
        *,
        method: str,
        budget: str,
        track: str,
        kind: str | None = None,
        strength_name: str | None = None,
    ) -> pd.Series:
        selected = frame[
            (frame["method"] == method)
            & (frame["budget"] == budget)
            & (frame["track"] == track)
        ]
        if kind is not None:
            selected = selected[selected["kind"] == kind]
        if strength_name is not None:
            selected = selected[selected["strength_name"] == strength_name]
        if selected.empty:
            return pd.Series(dtype=float)
        return selected.groupby("group_id")["pixel_rmse_xy_nm"].mean()

    def _bootstrap_group_difference(
        self,
        frame: pd.DataFrame,
        *,
        label: str,
        baseline_method: str,
        candidate_method: str,
        baseline_budget: str,
        candidate_budget: str,
        track: str,
        kind: str | None = None,
        strength_name: str | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        baseline = self._group_values(
            frame,
            method=baseline_method,
            budget=baseline_budget,
            track=track,
            kind=kind,
            strength_name=strength_name,
        )
        candidate = self._group_values(
            frame,
            method=candidate_method,
            budget=candidate_budget,
            track=track,
            kind=kind,
            strength_name=strength_name,
        )
        common = baseline.index.intersection(candidate.index)
        if len(common) < 2:
            return None, []
        diff = (baseline.loc[common] - candidate.loc[common]).to_numpy(dtype=float)
        individual = [
            {
                "comparison": label,
                "group_id": str(group),
                "baseline_error_nm": float(baseline.loc[group]),
                "candidate_error_nm": float(candidate.loc[group]),
                "improvement_baseline_minus_candidate_nm": float(
                    baseline.loc[group] - candidate.loc[group]
                ),
            }
            for group in common
        ]
        rng = np.random.default_rng(
            stable_seed(self.config.bootstrap_seed, "phase3a1", label)
        )
        draws = rng.choice(diff, size=(self.config.bootstrap_replicates, len(diff)), replace=True)
        means = draws.mean(axis=1)
        alpha = (1.0 - self.config.bootstrap_confidence) / 2.0
        summary = {
            "comparison": label,
            "baseline_method": baseline_method,
            "candidate_method": candidate_method,
            "track": track,
            "kind": kind,
            "strength_name": strength_name,
            "n_groups": int(len(diff)),
            "mean_baseline_nm": float(np.mean(baseline.loc[common])),
            "mean_candidate_nm": float(np.mean(candidate.loc[common])),
            "mean_improvement_nm": float(np.mean(diff)),
            "median_improvement_nm": float(np.median(diff)),
            "win_count": int(np.sum(diff > 0.0)),
            "ci_low_nm": float(np.quantile(means, alpha)),
            "ci_high_nm": float(np.quantile(means, 1.0 - alpha)),
        }
        return summary, individual

    def _write_bootstrap(self, frame: pd.DataFrame) -> None:
        specs: list[dict[str, Any]] = []
        # Primary comparison: deployment-relevant cadence, nominal budget.
        specs.append(
            {
                "label": "primary_nominal_adaptive_minus_TCpl_sparse_released",
                "baseline_method": "TCpl_nominal",
                "candidate_method": "A1_adaptive",
                "baseline_budget": "nominal",
                "candidate_budget": "nominal",
                "track": self.config.primary_track,
                "kind": None,
                "strength_name": None,
            }
        )
        for cadence in ("dense", "sparse_window", "sparse_released"):
            track = f"T+XY_{cadence}"
            specs.append(
                {
                    "label": f"adaptive_minus_TCpl_{cadence}",
                    "baseline_method": "TCpl_nominal",
                    "candidate_method": "A1_adaptive",
                    "baseline_budget": "nominal",
                    "candidate_budget": "nominal",
                    "track": track,
                    "kind": None,
                    "strength_name": None,
                }
            )
            specs.append(
                {
                    "label": f"adaptive_minus_TCpl_prior_budget_{cadence}",
                    "baseline_method": "TCpl_prior",
                    "candidate_method": "A1_adaptive_prior",
                    "baseline_budget": "prior",
                    "candidate_budget": "prior",
                    "track": track,
                    "kind": None,
                    "strength_name": None,
                }
            )
        # Strength-resolved primary comparison.
        for strength in self.config.strength_labels:
            specs.append(
                {
                    "label": f"primary_strength_{strength}",
                    "baseline_method": "TCpl_nominal",
                    "candidate_method": "A1_adaptive",
                    "baseline_budget": "nominal",
                    "candidate_budget": "nominal",
                    "track": self.config.primary_track,
                    "kind": "strength",
                    "strength_name": strength,
                }
            )
        # Hidden and combined pair scopes.
        for kind in ("hidden_nominal", "combined"):
            specs.append(
                {
                    "label": f"primary_{kind}_adaptive_minus_TCpl",
                    "baseline_method": "TCpl_nominal",
                    "candidate_method": "A1_adaptive",
                    "baseline_budget": "nominal",
                    "candidate_budget": "nominal",
                    "track": self.config.primary_track,
                    "kind": kind,
                    "strength_name": None,
                }
            )
        # Mode and hard-rejection diagnostics.
        for cadence in ("dense", "sparse_released"):
            track = f"T+XY_{cadence}"
            specs.append(
                {
                    "label": f"shrinkage_combined_vs_hard_{cadence}",
                    "baseline_method": "A1_combined_hard",
                    "candidate_method": "A1_combined",
                    "baseline_budget": "nominal",
                    "candidate_budget": "nominal",
                    "track": track,
                    "kind": None,
                    "strength_name": None,
                }
            )
            specs.append(
                {
                    "label": f"old_observer_vs_M3_{cadence}",
                    "baseline_method": "M3",
                    "candidate_method": "old_observer_M3",
                    "baseline_budget": "zero",
                    "candidate_budget": "nominal",
                    "track": track,
                    "kind": None,
                    "strength_name": None,
                }
            )
        summaries: list[dict[str, Any]] = []
        individuals: list[dict[str, Any]] = []
        for spec in specs:
            summary, individual = self._bootstrap_group_difference(frame, **spec)
            if summary is not None:
                summaries.append(summary)
                individuals.extend(individual)
        pd.DataFrame(summaries).to_csv(
            self.results_dir / "group_comparisons.csv", index=False
        )
        pd.DataFrame(individuals).to_csv(
            self.results_dir / "group_comparison_individual.csv", index=False
        )

    # ------------------------------------------------------------------
    # True-strength recovery and paired analytical checks
    # ------------------------------------------------------------------
    def _write_recovery(self, frame: pd.DataFrame) -> None:
        rows: list[dict[str, Any]] = []
        by_group = {spec.group_id: spec for spec in self.run_specs}
        zero_by_group = {
            spec.group_id: spec
            for spec in self.run_specs
            if spec.kind == "strength" and float(spec.strength_value) == 0.0
        }
        for spec in self.run_specs:
            if spec.kind != "strength":
                continue
            self.service.context_cache.clear()
            histories = make_a1_histories(spec, self.config)
            temp = histories["temperature"]
            ctx = self.service._t_context(
                spec.protocol_name,
                self.decomposition.thermal_config,
                temp,
            )
            theta_times = np.asarray(ctx["result"].time_s, dtype=float)
            theta = np.asarray(ctx["theta_t_grid"], dtype=float)
            zero = zero_by_group.get(spec.group_id)
            if zero is None:
                continue
            true_drift = drift_at_times(
                spec.truth.drift_trajectory(), theta_times
            )[:, :2]
            true_zero = drift_at_times(
                zero.truth.drift_trajectory(), theta_times
            )[:, :2]
            for history_name in ("dense", "sparse_released", "sparse_window"):
                history = histories[history_name]
                system = build_a1_linear_system_decomposition(
                    self.decomposition,
                    theta_times,
                    theta,
                    history,
                    decision_time_s=self.config.t0_s,
                    mode_window_s=self.config.mode_window_s,
                    name=history_name,
                )
                if system.n_obs_per_axis == 0 or true_drift is None:
                    rows.append(
                        {
                            "group_id": spec.group_id,
                            "run_id": spec.run_id,
                            "strength_name": spec.strength_name,
                            "strength_1_per_K": float(spec.strength_value),
                            "true_f_over_nominal": float(spec.strength_value) / 0.005,
                            "cadence": history_name,
                            "n_obs_per_axis": int(system.n_obs_per_axis),
                            "n_independent_contrasts": int(
                                system.n_independent_contrasts
                            ),
                            "a_true_compatible": float("nan"),
                            "a_true_interaction_projection": float("nan"),
                            "fraction_true_interaction_explained": float("nan"),
                            "a_hat_scalar": float("nan"),
                            "recovery_error": float("nan"),
                        }
                    )
                    continue
                h_true = apply_history_operator(
                    true_drift, theta_times, history.history
                )
                h_zero = apply_history_operator(
                    true_zero, theta_times, history.history
                )
                y_base = system.y - system.y_residual
                y_true = np.concatenate([h_true[:, 0], h_true[:, 1]])
                y_true_resid = y_true - y_base
                nuisance_cols = list(range(1, system.X.shape[1]))
                x_w = system.whitening @ system.X
                a_perp, _, _ = _project_out(x_w[:, 0], x_w[:, nuisance_cols])
                info = float(np.sum(a_perp * a_perp))
                if info > 0:
                    y_w = system.whitening @ y_true_resid
                    y_perp, _, _ = _project_out(y_w, x_w[:, nuisance_cols])
                    a_true = float(np.sum(a_perp * y_perp) / info)
                    y_int = np.concatenate(
                        [
                            h_true[:, 0] - h_zero[:, 0],
                            h_true[:, 1] - h_zero[:, 1],
                        ]
                    )
                    y_w_int = system.whitening @ y_int
                    y_int_perp, _, _ = _project_out(
                        y_w_int, x_w[:, nuisance_cols]
                    )
                    a_int = float(np.sum(a_perp * y_int_perp) / info)
                    fraction = (
                        float((a_int**2) * info / np.sum(y_int_perp**2))
                        if np.sum(y_int_perp**2) > 0
                        else float("nan")
                    )
                else:
                    a_true = a_int = fraction = float("nan")
                selected = frame[
                    (frame["run_id"] == spec.run_id)
                    & (frame["track"] == f"T+XY_{history_name}")
                    & (frame["method"] == "A1_scalar")
                    & (frame["budget"] == "nominal")
                ]
                a_hat = float(selected["a_hat"].iloc[0]) if not selected.empty else float("nan")
                rows.append(
                    {
                        "group_id": spec.group_id,
                        "run_id": spec.run_id,
                        "strength_name": spec.strength_name,
                        "strength_1_per_K": float(spec.strength_value),
                        "true_f_over_nominal": float(spec.strength_value) / 0.005,
                        "cadence": history_name,
                        "n_obs_per_axis": int(system.n_obs_per_axis),
                        "n_independent_contrasts": int(system.n_independent_contrasts),
                        "a_true_compatible": a_true,
                        "a_true_interaction_projection": a_int,
                        "fraction_true_interaction_explained": fraction,
                        "a_hat_scalar": a_hat,
                        "recovery_error": float(a_hat - a_true)
                        if np.isfinite(a_hat) and np.isfinite(a_true)
                        else float("nan"),
                    }
                )
        pd.DataFrame(rows).to_csv(
            self.results_dir / "strength_recovery.csv", index=False
        )

    def _write_paired_analysis(self, frame: pd.DataFrame) -> None:
        from .phase3_simulation import theoretical_paired_x_separation

        # The preserved Phase 3A paired bound belongs to the Phase 1 nominal
        # instrument.  Phase 3A.1 uses the primary synthetic I0 instrument, so
        # the I0 bound is reported separately and must not replace the 3A bound.
        bound_3a_nominal = theoretical_paired_x_separation(
            self.config.frame_time_s,
            float(self.service.instrument_nominal.thermo_mechanical.matrix[0, 3]),
            float(self.config.paired_a_K),
            float(self.service.instrument_nominal.thermal.tau_frame_s),
        )
        bound_i0 = theoretical_paired_x_separation(
            self.config.frame_time_s,
            float(self.i0.coupling_matrix_nm_per_K[0, 3]),
            float(self.config.paired_a_K),
            float(self.i0.thermal.tau_frame_s),
        )
        predictions_path = self.results_dir / "run_predictions.csv"
        predictions = (
            pd.read_csv(predictions_path) if predictions_path.exists() else None
        )
        rows: list[dict[str, Any]] = []
        for spec in self.run_specs:
            if spec.kind not in {"hidden_nominal", "combined"}:
                continue
            # Pair truth: same group, member plus/minus.
            siblings = [
                s
                for s in self.run_specs
                if s.group_id == spec.group_id and s.kind == spec.kind
            ]
            if len(siblings) != 2:
                continue
            if spec.member != "plus":
                continue
            plus, minus = siblings
            t0 = self.config.t0_s
            h = self.config.frame_time_s
            t0_idx = int(np.argmin(np.abs(plus.truth.time_s - t0)))
            h_idx = int(np.argmin(np.abs(plus.truth.time_s - (t0 + h))))
            inc_plus = plus.truth.drift_nm[h_idx] - plus.truth.drift_nm[t0_idx]
            inc_minus = minus.truth.drift_nm[h_idx] - minus.truth.drift_nm[t0_idx]
            true_separation = float(abs(inc_plus[0] - inc_minus[0]))
            shared_error = float("nan")
            shared_pass = None
            if predictions is not None:
                selected = predictions[
                    (predictions["kind"] == spec.kind)
                    & (predictions["group_id"] == spec.group_id)
                    & (predictions["track"] == "U")
                    & (predictions["method"] == "M3")
                    & (predictions["budget"] == "zero")
                    & (predictions["horizon_s"] == float(h))
                ]
                if len(selected) == 2:
                    errors = np.abs(
                        selected["pred_x_nm"].to_numpy(dtype=float)
                        - selected["true_x_nm"].to_numpy(dtype=float)
                    )
                    shared_error = float(np.max(errors))
                    shared_pass = bool(shared_error >= true_separation / 2.0 - 1.0e-12)
            rows.append(
                {
                    "group_id": spec.group_id,
                    "kind": spec.kind,
                    "strength_name": spec.strength_name,
                    "theoretical_i0_x_bound_nm": float(bound_i0)
                    if spec.kind == "hidden_nominal"
                    else float("nan"),
                    "preserved_3a_nominal_x_bound_nm": float(bound_3a_nominal),
                    "true_x_endpoint_separation_nm": true_separation,
                    "true_xy_endpoint_separation_nm": float(
                        np.linalg.norm(inc_plus[:2] - inc_minus[:2])
                    ),
                    "shared_M3_x_error_max_nm": shared_error,
                    "half_true_separation_nm": float(true_separation / 2.0),
                    "shared_prediction_inequality_pass": shared_pass,
                    "note": (
                        "hidden_nominal uses the I0 constant-coupling bound. The "
                        "preserved Phase 3A Phase-1 nominal bound is reported in a "
                        "separate column and is not used for the I0 pair. combined "
                        "includes the interaction-dependent hidden-frame gain and "
                        "is reported as an observed separation, not a simple bound."
                    ),
                }
            )
        pd.DataFrame(rows).to_csv(
            self.results_dir / "paired_analysis.csv", index=False
        )
        (self.results_dir / "paired_analysis.json").write_text(
            json.dumps(
                {
                    "preserved_3a_phase1_nominal_x_bound_nm": float(bound_3a_nominal),
                    "i0_theoretical_x_bound_nm": float(bound_i0),
                    "i0_half_bound_nm": float(bound_i0 / 2.0),
                    "rows": rows,
                    "kept_separate_from_pixel_rmse": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Figures and run entry point
    # ------------------------------------------------------------------
    def _write_figures(self, frame: pd.DataFrame, pred: pd.DataFrame) -> dict[str, Any]:
        from .phase3a1_visualization import make_phase3a1_figures

        return make_phase3a1_figures(self, frame, pred, self.results_dir)

    def _write_split_manifest(self) -> None:
        payload = {
            "stage": "3a1",
            "mode": self.mode_name,
            "seed_namespace": self.seed_namespace,
            "n_groups": len({spec.group_id for spec in self.run_specs}),
            "n_runs": len(self.run_specs),
            "groups": sorted({spec.group_id for spec in self.run_specs}),
            "run_ids": [spec.run_id for spec in self.run_specs],
            "grouping": {
                "each_group": (
                    "four strength levels (zero, low, nominal, high), a hidden-frame "
                    "pair at the zero strength, and a combined hidden-frame plus "
                    "high-strength pair; all share protocol, thermal states and noise streams"
                )
            },
            "prior_calibration_groups": sorted(self.prior_stats),
            "sealed_protocols_accessed": False,
            "primary_cadence": self.config.primary_cadence,
            "primary_budget": self.config.primary_budget,
            "primary_track": self.config.primary_track,
            "primary_decomposition": self.config.primary_decomposition,
        }
        (self.results_dir / "split_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def _write_manifest(self) -> None:
        manifest = {
            "phase": "3A.1",
            "mode": self.mode_name,
            "stage": "3a1",
            "status": "executed",
            "results_directory": str(self.results_dir.relative_to(self.project_root)),
            "started_unix_s": float(self._start_unix_s),
            "runtime_s": float(time.perf_counter() - self._start_time),
            "sealed_protocols_accessed": False,
            "phase3b_executed": False,
            "phase3c_executed": False,
            "neural_networks_trained": False,
            "legacy_122_tests_preserved": True,
            "note": (
                "Development study only. No scan correction, active feedback, or "
                "neural network was implemented."
            ),
        }
        (self.results_dir / "phase3a1_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    def run(self) -> dict[str, Any]:
        self._write_environment_and_config()
        self._write_frozen_design()
        self._fit_prior_calibration()
        self.run_specs = build_a1_groups(
            self.project_root,
            self.config,
            n_groups=self.mode.n_groups,
            seed_namespace=self.seed_namespace,
            protocols=self.protocols,
            i0=self.i0,
        )
        self._write_split_manifest()
        metrics: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []
        for spec in self.run_specs:
            m, p = self._evaluate_run(spec)
            metrics.extend(m)
            predictions.extend(p)
        frame = self._write_tables(metrics, predictions)
        pred = pd.DataFrame(predictions)
        self._write_bootstrap(frame)
        self._write_recovery(frame)
        self._write_paired_analysis(frame)
        self._write_figures(frame, pred)
        self._write_manifest()
        cases = pd.DataFrame(
            [
                {
                    "group_id": spec.group_id,
                    "run_id": spec.run_id,
                    "protocol_name": spec.protocol_name,
                    "kind": spec.kind,
                    "strength_name": spec.strength_name,
                    "strength_1_per_K": spec.strength_value,
                    "member": spec.member,
                    "base_strength_name": spec.base_strength_name,
                    "hidden_sign": spec.hidden_sign,
                    "temperature_seed": spec.seeds["temperature"],
                    "dense_seed": spec.seeds["dense"],
                    "sparse_seed": spec.seeds["sparse"],
                    "reference_seed": spec.seeds["reference"],
                }
                for spec in self.run_specs
            ]
        )
        cases.to_csv(self.results_dir / "run_cases.csv", index=False)
        return {
            "results_dir": str(self.results_dir),
            "n_runs": len(self.run_specs),
            "n_metric_rows": len(metrics),
            "n_prediction_rows": len(predictions),
        }
