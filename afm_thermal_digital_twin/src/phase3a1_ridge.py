"""Optional Phase 3A.1 conditional Ridge residual screen.

The screen is deliberately small and clearly synthetic.  It is not Phase 3B:
no neural network is trained.  The classical deployment candidate (gated
scalar strength adaptation) is the baseline.  A multi-output ridge predicts
the remaining future-increment residual at the five horizon knots; the origin
residual is constrained to zero.  Settings are selected on the exploratory
A1 groups only and then applied to the fresh pilot groups.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .phase3_forecast import interpolate_theta, physical_increment
from .phase3a1_config import load_phase3a1_config
from .phase3a1_estimation import extension_forecast_xy_decomposition
from .phase3a1_pipeline import Phase3A1Runner
from .phase3a1_simulation import build_a1_groups, make_a1_histories


PROJECT_ROOT = Path(__file__).resolve().parents[1]
A1_RESULTS = PROJECT_ROOT / "results" / "phase3" / "3a1"
PILOT_MODE = "pilot"
EXPLORATORY_MODE = "exploratory"

FEATURES = [
    "a_hat_adaptive",
    "a_hat_scalar",
    "fallback",
    "conditional_se_a",
    "log_conditional_information_a",
    "n_obs_per_axis",
    "n_independent_contrasts",
    "mode_rank",
    "c_frame_hat_K",
    "c_scanner_hat_K",
    "target_temperature_C",
    "heating_duration_s",
    "holding_duration_s",
    "cooling_duration_s",
    "recovery_duration_s",
]


def _ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    mu = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1.0e-12, 1.0, scale)
    y_mean = Y.mean(axis=0)
    Xc = (X - mu) / scale
    Yc = Y - y_mean
    n_features = Xc.shape[1]
    coef = np.linalg.solve(
        Xc.T @ Xc + float(alpha) * np.eye(n_features),
        Xc.T @ Yc,
    )
    return {"mu": mu, "scale": scale, "y_mean": y_mean, "coef": coef, "alpha": np.asarray(float(alpha))}


def _ridge_predict(model: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return (
        model["y_mean"]
        + ((X - model["mu"]) / model["scale"]) @ model["coef"]
    )


def _group_cv_mse(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    alpha: float,
) -> float:
    errors = []
    for group in np.unique(groups):
        train = groups != group
        test = groups == group
        if not np.any(train) or not np.any(test):
            continue
        model = _ridge_fit(X[train], Y[train], alpha)
        pred = _ridge_predict(model, X[test])
        errors.append((pred - Y[test]).reshape(-1))
    if not errors:
        return float("inf")
    return float(np.mean(np.concatenate(errors) ** 2))


def _select_alpha(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
) -> tuple[float, pd.DataFrame]:
    rows = []
    for alpha in alphas:
        rows.append({"alpha": float(alpha), "group_cv_mse": _group_cv_mse(X, Y, groups, alpha)})
    frame = pd.DataFrame(rows).sort_values("group_cv_mse")
    return float(frame.iloc[0]["alpha"]), frame


def _nested_group_predictions(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
) -> tuple[np.ndarray, pd.DataFrame]:
    predictions = np.zeros_like(Y, dtype=float)
    rows = []
    for outer in np.unique(groups):
        train = groups != outer
        test = groups == outer
        if not np.any(train) or not np.any(test):
            continue
        inner_groups = groups[train]
        alpha, _ = _select_alpha(X[train], Y[train], inner_groups, alphas)
        model = _ridge_fit(X[train], Y[train], alpha)
        predictions[test] = _ridge_predict(model, X[test])
        rows.append(
            {
                "outer_group": str(outer),
                "inner_alpha": float(alpha),
                "outer_mse": float(np.mean((predictions[test] - Y[test]) ** 2)),
            }
        )
    return predictions, pd.DataFrame(rows)


def _pchip_residual(
    residual_at_horizons: np.ndarray,
    horizons: tuple[float, ...],
    query_times: np.ndarray,
    t0_s: float,
) -> np.ndarray:
    residual = np.asarray(residual_at_horizons, dtype=float)
    times = np.asarray(query_times, dtype=float) - float(t0_s)
    knots = np.concatenate([[0.0], np.asarray(horizons, dtype=float)])
    out = np.zeros((times.size, 2), dtype=float)
    for axis in range(2):
        values = np.concatenate([[0.0], residual[:, axis]])
        out[:, axis] = PchipInterpolator(knots, values, extrapolate=True)(times)
    return out


def _feature_frame(
    runner: Phase3A1Runner,
    specs: list[Any],
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    primary = runner.config.primary_track
    base = metrics[
        (metrics["track"] == primary)
        & (metrics["method"] == "A1_adaptive")
        & (metrics["budget"] == "nominal")
    ].set_index("run_id")
    scalar = metrics[
        (metrics["track"] == primary)
        & (metrics["method"] == "A1_scalar")
        & (metrics["budget"] == "nominal")
    ].set_index("run_id")
    combined = metrics[
        (metrics["track"] == primary)
        & (metrics["method"] == "A1_combined")
        & (metrics["budget"] == "nominal")
    ].set_index("run_id")
    horizon_predictions = predictions[
        (predictions["track"] == primary)
        & (predictions["method"] == "A1_adaptive")
        & (predictions["budget"] == "nominal")
    ]
    rows: list[dict[str, Any]] = []
    horizon_columns: list[str] = []
    for horizon in runner.config.horizons_s:
        horizon_columns.extend([f"res_{int(horizon)}_x", f"res_{int(horizon)}_y"])
    for spec in specs:
        row = base.loc[spec.run_id]
        srow = scalar.loc[spec.run_id]
        crow = combined.loc[spec.run_id]
        protocol = runner.protocols[spec.protocol_name]
        item: dict[str, Any] = {
            "group_id": spec.group_id,
            "run_id": spec.run_id,
            "kind": spec.kind,
            "strength_name": spec.strength_name,
            "member": spec.member,
            "protocol_name": spec.protocol_name,
            "label": label,
            "acceptance_reason": str(row["acceptance_reason"]),
            "a_hat_adaptive": float(row["a_hat"]),
            "a_hat_scalar": float(srow["a_hat"]),
            "fallback": float(bool(row["fallback"])),
            "conditional_se_a": float(row["conditional_se_a"]),
            "log_conditional_information_a": float(
                np.log1p(max(float(row["conditional_information_a"]), 0.0))
            ),
            "n_obs_per_axis": float(row["n_obs_per_axis"]),
            "n_independent_contrasts": float(row["n_independent_contrasts"]),
            "mode_rank": float(row["mode_rank"]),
            "c_frame_hat_K": float(crow["c_frame_hat_K"]),
            "c_scanner_hat_K": float(crow["c_scanner_hat_K"]),
            "target_temperature_C": float(protocol.target_temperature_C),
            "heating_duration_s": float(protocol.heating_duration_s),
            "holding_duration_s": float(protocol.holding_duration_s),
            "cooling_duration_s": float(protocol.cooling_duration_s),
            "recovery_duration_s": float(protocol.recovery_duration_s),
        }
        selected = horizon_predictions[horizon_predictions["run_id"] == spec.run_id]
        selected = selected.sort_values("horizon_s")
        for horizon in runner.config.horizons_s:
            hrow = selected[selected["horizon_s"] == float(horizon)]
            if len(hrow) != 1:
                raise RuntimeError(
                    f"Expected one horizon row for {spec.run_id} h={horizon}"
                )
            hr = hrow.iloc[0]
            item[f"res_{int(horizon)}_x"] = float(hr["true_x_nm"] - hr["pred_x_nm"])
            item[f"res_{int(horizon)}_y"] = float(hr["true_y_nm"] - hr["pred_y_nm"])
        rows.append(item)
    frame = pd.DataFrame(rows)
    frame.attrs["horizon_columns"] = horizon_columns
    return frame


def _shuffle_features_by_group(
    frame: pd.DataFrame,
    features: list[str],
    seed: int,
) -> np.ndarray:
    X = frame[features].to_numpy(dtype=float)
    groups = frame["group_id"].to_numpy()
    unique = np.asarray(sorted(pd.unique(groups)))
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(unique)
    mapping = {str(src): str(dst) for src, dst in zip(unique, permutation)}
    shuffled = X.copy()
    for target in unique:
        target_idx = np.flatnonzero(groups == target)
        source = mapping[str(target)]
        source_idx = np.flatnonzero(groups == source)
        # Groups are contiguous and have the same run ordering.
        if len(target_idx) != len(source_idx):
            raise RuntimeError("Group feature blocks have different sizes")
        shuffled[target_idx] = X[source_idx]
    return shuffled


def _evaluate_dataset(
    runner: Phase3A1Runner,
    specs: list[Any],
    metrics: pd.DataFrame,
    feature_frame: pd.DataFrame,
    model: dict[str, np.ndarray],
    *,
    label: str,
    include_image: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary = runner.config.primary_track
    baseline_rows = metrics[
        (metrics["track"] == primary)
        & (metrics["method"] == "A1_adaptive")
        & (metrics["budget"] == "nominal")
    ].set_index("run_id")
    horizon_rows = []
    run_rows = []
    interpolation_rows = []
    feature_indexed = feature_frame.set_index("run_id")
    for spec in specs:
        service = runner.service
        service.context_cache.clear()
        histories = make_a1_histories(spec, runner.config)
        ctx = service._t_context(
            spec.protocol_name,
            runner.decomposition.thermal_config,
            histories["temperature"],
        )
        theta_times = np.asarray(ctx["result"].time_s, dtype=float)
        theta = np.asarray(ctx["theta_t_grid"], dtype=float)
        pixel_times = service._pixel_times()
        horizon_times = service.horizon_times_s
        image_times = theta_times[
            (theta_times >= runner.config.t0_s - 1.0e-9)
            & (theta_times <= runner.config.t0_s + runner.config.frame_time_s + 1.0e-9)
        ]
        row = baseline_rows.loc[spec.run_id]
        features = feature_indexed.loc[spec.run_id]
        x_row = np.asarray([float(features[name]) for name in FEATURES], dtype=float)
        ridge_residual_horizons = _ridge_predict(model, x_row[None, :])[0].reshape(
            len(runner.config.horizons_s), 2
        )
        query_pixel = interpolate_theta(theta, theta_times, pixel_times)
        query_horizon = interpolate_theta(theta, theta_times, horizon_times)
        query_image = interpolate_theta(theta, theta_times, image_times)
        a_hat = float(row["a_hat"])
        baseline_pixel = extension_forecast_xy_decomposition(
            runner.decomposition,
            theta_query=query_pixel,
            theta_t0=np.asarray(ctx["theta_t0"], dtype=float),
            query_times_s=pixel_times,
            decision_time_s=runner.config.t0_s,
            a=a_hat,
            c=np.zeros(2),
            mode_window_s=runner.config.mode_window_s,
        ).astype(float)
        baseline_horizon = extension_forecast_xy_decomposition(
            runner.decomposition,
            theta_query=query_horizon,
            theta_t0=np.asarray(ctx["theta_t0"], dtype=float),
            query_times_s=horizon_times,
            decision_time_s=runner.config.t0_s,
            a=a_hat,
            c=np.zeros(2),
            mode_window_s=runner.config.mode_window_s,
        ).astype(float)
        baseline_image = extension_forecast_xy_decomposition(
            runner.decomposition,
            theta_query=query_image,
            theta_t0=np.asarray(ctx["theta_t0"], dtype=float),
            query_times_s=image_times,
            decision_time_s=runner.config.t0_s,
            a=a_hat,
            c=np.zeros(2),
            mode_window_s=runner.config.mode_window_s,
        ).astype(float)
        ridge_pixel_residual = _pchip_residual(
            ridge_residual_horizons,
            runner.config.horizons_s,
            pixel_times,
            runner.config.t0_s,
        )
        ridge_horizon_residual = ridge_residual_horizons
        ridge_image_residual = _pchip_residual(
            ridge_residual_horizons,
            runner.config.horizons_s,
            image_times,
            runner.config.t0_s,
        )
        ridge_pixel = baseline_pixel + ridge_pixel_residual
        ridge_horizon = baseline_horizon + ridge_horizon_residual
        ridge_image = baseline_image + ridge_image_residual
        scan = service._truth_scan(spec)
        true_pixel = scan.drift_nm.reshape(-1, 3)[:, :2]
        valid = scan.valid_mask.reshape(-1)
        true_horizon = service._truth_horizon_increment(spec)[:, :2]
        true_image = scan.image_xyz_nm[scan.valid_mask]
        baseline_image_error = None
        ridge_image_error = None
        if include_image:
            m3_image = physical_increment(
                service.models["M3"],
                np.asarray(ctx["theta_t0"], dtype=float),
                np.asarray(query_image, dtype=float),
            )[:, 2]
            baseline_image_error = runner._render_predicted_image(
                spec,
                pred_xy_1s=baseline_image,
                z_1s=m3_image,
                true_scan=scan,
                image_times=image_times,
            )
            ridge_image_error = runner._render_predicted_image(
                spec,
                pred_xy_1s=ridge_image,
                z_1s=m3_image,
                true_scan=scan,
                image_times=image_times,
            )
        for method, pixel, horizon, image_error in (
            ("baseline", baseline_pixel, baseline_horizon, baseline_image_error),
            ("ridge", ridge_pixel, ridge_horizon, ridge_image_error),
        ):
            err = pixel - true_pixel
            err_valid = err[valid]
            euclid = np.hypot(err_valid[:, 0], err_valid[:, 1])
            run_rows.append(
                {
                    "group_id": spec.group_id,
                    "run_id": spec.run_id,
                    "kind": spec.kind,
                    "strength_name": spec.strength_name,
                    "member": spec.member,
                    "protocol_name": spec.protocol_name,
                    "label": label,
                    "method": method,
                    "track": primary,
                    "budget": "nominal",
                    "pixel_rmse_xy_nm": float(
                        np.sqrt(np.mean(np.sum(err_valid**2, axis=1)))
                    ),
                    "pixel_rmse_x_nm": float(np.sqrt(np.mean(err_valid[:, 0] ** 2))),
                    "pixel_rmse_y_nm": float(np.sqrt(np.mean(err_valid[:, 1] ** 2))),
                    "pixel_p95_xy_nm": float(np.percentile(euclid, 95.0)),
                    "image_rmse_m3z_nm": float(image_error)
                    if image_error is not None
                    else float("nan"),
                    "acceptance_reason": str(row["acceptance_reason"]),
                    "a_hat": a_hat,
                }
            )
            for h, horizon_time in enumerate(runner.config.horizons_s):
                horizon_rows.append(
                    {
                        "group_id": spec.group_id,
                        "run_id": spec.run_id,
                        "kind": spec.kind,
                        "strength_name": spec.strength_name,
                        "member": spec.member,
                        "label": label,
                        "method": method,
                        "horizon_s": float(horizon_time),
                        "true_x_nm": float(true_horizon[h, 0]),
                        "true_y_nm": float(true_horizon[h, 1]),
                        "pred_x_nm": float(horizon[h, 0]),
                        "pred_y_nm": float(horizon[h, 1]),
                        "error_xy_nm": float(
                            np.hypot(
                                horizon[h, 0] - true_horizon[h, 0],
                                horizon[h, 1] - true_horizon[h, 1],
                            )
                        ),
                    }
                )
        # Oracle knot validation: how well do the five horizon knots represent
        # the full pixel-time residual trajectory?
        true_pixel_residual = true_pixel - baseline_pixel
        true_horizon_residual = true_horizon - baseline_horizon
        true_pixel_residual_from_knots = _pchip_residual(
            true_horizon_residual,
            runner.config.horizons_s,
            pixel_times,
            runner.config.t0_s,
        )
        interpolation_rows.append(
            {
                "group_id": spec.group_id,
                "run_id": spec.run_id,
                "label": label,
                "knot_interpolation_rmse_nm": float(
                    np.sqrt(
                        np.mean(
                            (true_pixel_residual[valid] - true_pixel_residual_from_knots[valid])
                            ** 2
                        )
                    )
                ),
            }
        )
    return pd.DataFrame(run_rows), pd.DataFrame(horizon_rows), pd.DataFrame(interpolation_rows)


class Phase3A1RidgeRunner:
    """Train on exploratory groups and replicate on the fresh pilot groups."""

    def __init__(self, project_root: str | Path = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = load_phase3a1_config(self.project_root / "configs" / "phase3a1.yaml")
        self.results_dir = self.project_root / "results" / "phase3" / "3a1" / "ridge"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
        self.seed = int(self.config.exploratory_seed)
        self.alpha = float("nan")
        self.model: dict[str, np.ndarray] | None = None
        self.shuffled_model: dict[str, np.ndarray] | None = None

    def _runner(self, mode: str) -> Phase3A1Runner:
        runner = Phase3A1Runner(self.project_root, mode=mode, stage="3a1")
        n_groups = runner.mode.n_groups
        runner.run_specs = build_a1_groups(
            self.project_root,
            runner.config,
            n_groups=n_groups,
            seed_namespace=runner.seed_namespace,
            protocols=runner.protocols,
            i0=runner.i0,
        )
        return runner

    def _load(self, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        metrics = pd.read_csv(
            self.project_root / "results" / "phase3" / "3a1" / mode / "run_metrics.csv"
        )
        predictions = pd.read_csv(
            self.project_root / "results" / "phase3" / "3a1" / mode / "run_predictions.csv"
        )
        return metrics, predictions

    def run(self) -> dict[str, Any]:
        started = time.perf_counter()
        exploratory = self._runner(EXPLORATORY_MODE)
        pilot = self._runner(PILOT_MODE)
        exploratory_metrics, exploratory_predictions = self._load(EXPLORATORY_MODE)
        pilot_metrics, pilot_predictions = self._load(PILOT_MODE)
        exploratory_frame = _feature_frame(
            exploratory,
            exploratory.run_specs,
            exploratory_metrics,
            exploratory_predictions,
            "exploratory",
        )
        pilot_frame = _feature_frame(
            pilot,
            pilot.run_specs,
            pilot_metrics,
            pilot_predictions,
            "pilot",
        )

        # Pre-screen: the best deployable classical estimator leaves meaningful
        # residuals and the causal features vary.
        baseline = exploratory_metrics[
            (exploratory_metrics["track"] == exploratory.config.primary_track)
            & (exploratory_metrics["method"] == "A1_adaptive")
            & (exploratory_metrics["budget"] == "nominal")
        ]
        fallback = exploratory_metrics[
            (exploratory_metrics["track"] == exploratory.config.primary_track)
            & (exploratory_metrics["method"] == "TCpl_nominal")
            & (exploratory_metrics["budget"] == "nominal")
        ]
        feature_std = exploratory_frame[FEATURES].std().to_dict()
        pre_screen = {
            "mean_classical_error_nm": float(baseline["pixel_rmse_xy_nm"].mean()),
            "mean_fallback_error_nm": float(fallback["pixel_rmse_xy_nm"].mean()),
            "residual_is_meaningful": bool(
                float(baseline["pixel_rmse_xy_nm"].mean()) > 0.1
            ),
            "feature_standard_deviations": {
                key: float(value) for key, value in feature_std.items()
            },
            "causal_features_vary": bool(
                any(float(value) > 1.0e-9 for value in feature_std.values())
            ),
            "note": (
                "The conditional screen is run because the deployable classical "
                "estimator leaves a meaningful residual and causal summary features vary."
            ),
        }
        (self.results_dir / "ridge_pre_screen.json").write_text(
            json.dumps(pre_screen, indent=2) + "\n", encoding="utf-8"
        )

        X = exploratory_frame[FEATURES].to_numpy(dtype=float)
        target_columns = [
            f"res_{int(horizon)}_{axis}"
            for horizon in exploratory.config.horizons_s
            for axis in ("x", "y")
        ]
        Y = exploratory_frame[target_columns].to_numpy(dtype=float)
        groups = exploratory_frame["group_id"].to_numpy()
        alpha, cv_frame = _select_alpha(X, Y, groups, self.alphas)
        cv_frame.to_csv(self.results_dir / "ridge_alpha_cv.csv", index=False)
        nested_predictions, nested_frame = _nested_group_predictions(
            X, Y, groups, self.alphas
        )
        nested_frame.to_csv(self.results_dir / "ridge_nested_group_cv.csv", index=False)
        self.alpha = float(alpha)
        self.model = _ridge_fit(X, Y, alpha)

        # Group-wise shuffled-history control.
        X_shuffled = _shuffle_features_by_group(exploratory_frame, FEATURES, self.seed)
        shuffled_alpha, shuffled_cv = _select_alpha(X_shuffled, Y, groups, self.alphas)
        shuffled_cv.to_csv(self.results_dir / "ridge_shuffled_alpha_cv.csv", index=False)
        self.shuffled_model = _ridge_fit(X_shuffled, Y, shuffled_alpha)

        freeze = {
            "phase": "3A.1-optional",
            "screen": "conditional_ridge_residual",
            "training_groups": sorted(exploratory_frame["group_id"].unique().tolist()),
            "replication_groups_not_used_for_selection": sorted(
                pilot_frame["group_id"].unique().tolist()
            ),
            "features": list(FEATURES),
            "target": (
                "true minus classical A1_adaptive future increment at the five "
                "horizon knots; origin residual constrained to zero"
            ),
            "feature_names": list(FEATURES),
            "alpha": float(alpha),
            "alpha_grid": self.alphas,
            "shuffled_alpha": float(shuffled_alpha),
            "target_columns": target_columns,
            "nested_group_cv_mse": float(np.mean((nested_predictions - Y) ** 2)),
            "intercept": "training-fold target mean; time-origin residual fixed at zero",
            "standardization": "training-fold feature mean and standard deviation",
            "zero_origin": True,
            "neural_network_trained": False,
            "sealed_protocols_accessed": False,
        }
        (self.results_dir / "ridge_model.json").write_text(
            json.dumps(freeze, indent=2) + "\n", encoding="utf-8"
        )

        pilot_baseline, pilot_horizon, pilot_interp = _evaluate_dataset(
            pilot,
            pilot.run_specs,
            pilot_metrics,
            pilot_frame,
            self.model,
            label="ridge",
        )
        shuffled_baseline, shuffled_horizon, shuffled_interp = _evaluate_dataset(
            pilot,
            pilot.run_specs,
            pilot_metrics,
            pilot_frame,
            self.shuffled_model,
            label="ridge_shuffled",
        )
        all_runs = pd.concat([pilot_baseline, shuffled_baseline], ignore_index=True)
        all_horizons = pd.concat([pilot_horizon, shuffled_horizon], ignore_index=True)
        all_runs.to_csv(self.results_dir / "ridge_run_metrics.csv", index=False)
        all_horizons.to_csv(self.results_dir / "ridge_horizon_predictions.csv", index=False)
        pd.concat([pilot_interp, shuffled_interp], ignore_index=True).to_csv(
            self.results_dir / "ridge_knot_interpolation.csv", index=False
        )

        # Group-level paired comparisons on the replication groups.
        comparisons = []
        individuals = []
        for label in ("ridge", "ridge_shuffled"):
            frame = all_runs[all_runs["label"] == label]
            # Reuse the A1 group-bootstrap implementation on the same groups.
            summary, individual = pilot._bootstrap_group_difference(
                frame,
                label=f"{label}_minus_classical",
                baseline_method="baseline",
                candidate_method="ridge",
                baseline_budget="nominal",
                candidate_budget="nominal",
                track=pilot.config.primary_track,
                kind=None,
                strength_name=None,
            )
            if summary is not None:
                summary["screen_label"] = label
                comparisons.append(summary)
            individuals.extend(individual)
        pd.DataFrame(comparisons).to_csv(
            self.results_dir / "ridge_group_comparisons.csv", index=False
        )
        pd.DataFrame(individuals).to_csv(
            self.results_dir / "ridge_group_comparison_individual.csv", index=False
        )

        # Matched nominal strength check.
        matched_rows = []
        for label in ("ridge", "ridge_shuffled"):
            frame = all_runs[
                (all_runs["label"] == label)
                & (all_runs["kind"] == "strength")
                & (all_runs["strength_name"] == "nominal")
            ]
            if frame.empty:
                continue
            base = frame[frame["method"] == "baseline"]
            candidate = frame[frame["method"] == "ridge"]
            matched_rows.append(
                {
                    "screen_label": label,
                    "n_runs": int(len(base)),
                    "mean_baseline_nm": float(base["pixel_rmse_xy_nm"].mean()),
                    "mean_candidate_nm": float(candidate["pixel_rmse_xy_nm"].mean()),
                    "mean_improvement_nm": float(
                        base["pixel_rmse_xy_nm"].mean()
                        - candidate["pixel_rmse_xy_nm"].mean()
                    ),
                }
            )
        pd.DataFrame(matched_rows).to_csv(
            self.results_dir / "ridge_matched_control.csv", index=False
        )

        # Save feature and per-run residual audit.
        exploratory_frame.to_csv(self.results_dir / "ridge_features_exploratory.csv", index=False)
        pilot_frame.to_csv(self.results_dir / "ridge_features_pilot.csv", index=False)

        # Simple replication figure.
        _ridge_figure(
            all_runs,
            self.results_dir / "figures",
            pilot.config,
        )

        baseline_rows = all_runs[
            (all_runs["label"] == "ridge")
            & (all_runs["method"] == "baseline")
        ]
        ridge_rows = all_runs[
            (all_runs["label"] == "ridge")
            & (all_runs["method"] == "ridge")
        ]
        summary_payload = {
            "phase": "3A.1",
            "screen": "conditional_ridge_residual",
            "training": "exploratory groups only",
            "replication": "fresh pilot groups, untouched by ridge selection",
            "alpha": float(alpha),
            "shuffled_alpha": float(shuffled_alpha),
            "nested_group_cv_mse": float(np.mean((nested_predictions - Y) ** 2)),
            "pilot_baseline_pixel_rmse_nm": float(baseline_rows["pixel_rmse_xy_nm"].mean()),
            "pilot_ridge_pixel_rmse_nm": float(ridge_rows["pixel_rmse_xy_nm"].mean()),
            "pilot_baseline_p95_nm": float(baseline_rows["pixel_p95_xy_nm"].mean()),
            "pilot_ridge_p95_nm": float(ridge_rows["pixel_p95_xy_nm"].mean()),
            "pilot_baseline_image_rmse_nm": float(
                baseline_rows["image_rmse_m3z_nm"].mean()
            ),
            "pilot_ridge_image_rmse_nm": float(
                ridge_rows["image_rmse_m3z_nm"].mean()
            ),
            "matched_control": matched_rows,
            "shuffled_control_group_comparisons": [
                row for row in comparisons if row.get("screen_label") == "ridge_shuffled"
            ],
            "ridge_group_comparisons": [
                row for row in comparisons if row.get("screen_label") == "ridge"
            ],
            "zero_origin_residual": True,
            "neural_network_trained": False,
            "sealed_protocols_accessed": False,
            "runtime_s": float(time.perf_counter() - started),
            "note": (
                "This is a conditional Ridge residual screen, not a Phase 3B neural "
                "network. The pilot groups were not used to select features or alpha."
            ),
        }
        (self.results_dir / "ridge_summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )
        manifest = {
            "phase": "3A.1-optional",
            "screen": "conditional_ridge_residual",
            "status": "executed",
            "training_groups": "exploratory (reused 3A seed namespace)",
            "replication_groups": "fresh pilot groups",
            "alpha": float(alpha),
            "shuffled_alpha": float(shuffled_alpha),
            "neural_network_trained": False,
            "phase3b_executed": False,
            "phase3c_executed": False,
            "sealed_protocols_accessed": False,
            "zero_origin_residual": True,
        }
        (self.results_dir / "ridge_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "results_dir": str(self.results_dir),
            "alpha": float(alpha),
            "pilot_baseline_pixel_rmse_nm": summary_payload["pilot_baseline_pixel_rmse_nm"],
            "pilot_ridge_pixel_rmse_nm": summary_payload["pilot_ridge_pixel_rmse_nm"],
        }


def _ridge_figure(frame: pd.DataFrame, figure_dir: Path, config: Any) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    selected = frame[frame["label"] == "ridge"]
    strengths = list(config.strength_labels)
    for method, color in (("baseline", "#7f7f7f"), ("ridge", "#1f77b4")):
        values = []
        for strength in strengths:
            rows = selected[
                (selected["kind"] == "strength")
                & (selected["strength_name"] == strength)
                & (selected["method"] == method)
            ]
            values.append(float(rows["pixel_rmse_xy_nm"].mean()))
        axes[0].plot(strengths, values, marker="o", label=method, color=color)
    axes[0].set_xlabel("Strength group")
    axes[0].set_ylabel("Mean pixel XY RMSE (nm)")
    axes[0].set_title("(a) Fresh pilot: strength-only runs")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    individual_path = figure_dir.parent / "ridge_group_comparison_individual.csv"
    if individual_path.exists():
        individual = pd.read_csv(individual_path)
        primary = individual[individual["comparison"] == "ridge_minus_classical"]
        if not primary.empty:
            axes[1].bar(
                primary["group_id"].str.split("|").str[-1],
                primary["improvement_baseline_minus_candidate_nm"],
                color="#2ca02c",
            )
            axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Independent pilot group")
    axes[1].set_ylabel("Improvement, classical minus Ridge (nm)")
    axes[1].set_title("(b) Group-level Ridge improvement")
    axes[1].tick_params(axis="x", rotation=45)
    fig.suptitle("Phase 3A.1 conditional Ridge residual screen (fresh pilot groups)", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(figure_dir / "figP3A1_05_ridge_screen.png", dpi=170, bbox_inches="tight")
    fig.savefig(figure_dir / "figP3A1_05_ridge_screen.svg", bbox_inches="tight")
    plt.close(fig)
