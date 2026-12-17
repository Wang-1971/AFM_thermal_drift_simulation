"""Phase 3A.2 statistics, risk-coverage, and operating-regime analysis."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .phase3_simulation import stable_seed
from .phase3a2_config import Phase3A2Config, load_phase3a2_config


def _comparison_frames(
    metrics: pd.DataFrame,
    comparison: Mapping[str, Any],
) -> tuple[pd.Series, pd.Series, pd.Series] | None:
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
    base_group = base.groupby("group_id")["pixel_rmse_xy_nm"].mean()
    candidate_group = candidate.groupby("group_id")["pixel_rmse_xy_nm"].mean()
    common = base_group.index.intersection(candidate_group.index)
    if len(common) == 0:
        return None
    instruments = base.drop_duplicates("group_id").set_index("group_id")["instrument_id"]
    return (
        base_group.loc[common],
        candidate_group.loc[common],
        instruments.loc[common],
    )


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    replicates: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(int(seed))
    draws = rng.choice(values, size=(int(replicates), values.size), replace=True)
    means = draws.mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _cluster_bootstrap_mean_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    replicates: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    clusters = np.asarray([str(v) for v in clusters])
    unique = np.asarray(sorted(pd.unique(clusters)))
    if unique.size == 0:
        return float("nan"), float("nan")
    if unique.size == 1:
        return float(values.mean()), float(values.mean())
    groups = {cluster: values[clusters == cluster] for cluster in unique}
    rng = np.random.default_rng(int(seed))
    draws = rng.choice(unique, size=(int(replicates), unique.size), replace=True)
    means = np.empty(int(replicates), dtype=float)
    for i, row in enumerate(draws):
        means[i] = float(np.mean(np.concatenate([groups[cluster] for cluster in row])))
    alpha = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def comparison_statistics(
    metrics: pd.DataFrame,
    comparisons: Iterable[Mapping[str, Any]],
    *,
    bootstrap: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    replicates = int(bootstrap.get("replicates", 2000))
    confidence = float(bootstrap.get("confidence", 0.95))
    seed = int(bootstrap.get("seed", 0))
    summary_rows: list[dict[str, Any]] = []
    individual_rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        frames = _comparison_frames(metrics, comparison)
        if frames is None:
            continue
        baseline, candidate, instruments = frames
        improvement = baseline - candidate
        group_ci = _bootstrap_mean_ci(
            improvement.to_numpy(dtype=float),
            replicates=replicates,
            seed=stable_seed(seed, str(comparison["name"])),
            confidence=confidence,
        )
        cluster_ci = _cluster_bootstrap_mean_ci(
            improvement.to_numpy(dtype=float),
            instruments.to_numpy(),
            replicates=replicates,
            seed=stable_seed(seed, "cluster", str(comparison["name"])),
            confidence=confidence,
        )
        summary_rows.append(
            {
                "comparison": str(comparison["name"]),
                "label": str(comparison.get("label", "")),
                "baseline_strategy": str(comparison["baseline"]),
                "candidate_strategy": str(comparison["candidate"]),
                "measurement_role": str(comparison["measurement"]),
                "category": str(comparison["category"]),
                "subcategory": comparison.get("subcategory"),
                "level_name": str(comparison["level"]),
                "instrument_filter": str(comparison.get("instrument_filter", "all")),
                "n_groups": int(len(improvement)),
                "n_instruments": int(len(pd.unique(instruments))),
                "mean_baseline_nm": float(baseline.mean()),
                "mean_candidate_nm": float(candidate.mean()),
                "mean_improvement_nm": float(improvement.mean()),
                "median_improvement_nm": float(improvement.median()),
                "win_fraction": float(np.mean(improvement > 0.0)),
                "win_count": int(np.sum(improvement > 0.0)),
                "worst_group_degradation_nm": float(improvement.min()),
                "best_group_improvement_nm": float(improvement.max()),
                "group_ci_low_nm": float(group_ci[0]),
                "group_ci_high_nm": float(group_ci[1]),
                "instrument_cluster_ci_low_nm": float(cluster_ci[0]),
                "instrument_cluster_ci_high_nm": float(cluster_ci[1]),
            }
        )
        for group_id, value in improvement.items():
            individual_rows.append(
                {
                    "comparison": str(comparison["name"]),
                    "label": str(comparison.get("label", "")),
                    "group_id": str(group_id),
                    "instrument_id": str(instruments.loc[group_id]),
                    "baseline_error_nm": float(baseline.loc[group_id]),
                    "candidate_error_nm": float(candidate.loc[group_id]),
                    "improvement_nm": float(value),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(individual_rows)


def threshold_sensitivity(
    group_improvements: pd.DataFrame,
    *,
    config: Phase3A2Config,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    thresholds = list(config.thresholds.get("sensitivity_nm", [0.05, 0.1, 0.2, 0.3, 0.5]))
    pixel_thresholds = list(
        config.thresholds.get("sensitivity_pixels", [0.02, 0.05, 0.1, 0.2, 0.5])
    )
    for comparison, group in group_improvements.groupby("comparison"):
        values = group["improvement_nm"].to_numpy(dtype=float)
        for threshold in thresholds:
            rows.append(
                {
                    "comparison": str(comparison),
                    "threshold_type": "nm",
                    "threshold_value": float(threshold),
                    "fov_nm": float("nan"),
                    "pixel_pitch_nm": float("nan"),
                    "n_groups": int(values.size),
                    "fraction_meeting": float(np.mean(values > float(threshold))),
                    "mean_improvement_nm": float(np.mean(values)),
                }
            )
        for fov in config.application.get("fovs_nm", [100.0, 250.0, 500.0, 1000.0]):
            pitch = float(fov) / float(config.application.get("image_scan_pixels", 192))
            for threshold_px in pixel_thresholds:
                threshold_nm = float(threshold_px) * pitch
                rows.append(
                    {
                        "comparison": str(comparison),
                        "threshold_type": "pixel_equivalent",
                        "threshold_value": float(threshold_px),
                        "fov_nm": float(fov),
                        "pixel_pitch_nm": float(pitch),
                        "n_groups": int(values.size),
                        "fraction_meeting": float(np.mean(values > threshold_nm)),
                        "mean_improvement_nm": float(np.mean(values)),
                    }
                )
    return pd.DataFrame(rows)


def risk_coverage_analysis(
    metrics: pd.DataFrame,
    *,
    config: Phase3A2Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == "primary")
    ].copy()
    base = primary[
        (primary["strategy"] == "F0_nominal") & (primary["category"] == "stable")
    ]
    candidate = primary[
        (primary["strategy"] == "F2_online_nominal") & (primary["category"] == "stable")
    ]
    merged = candidate.merge(
        base[
            [
                "group_id",
                "run_id",
                "category",
                "level_name",
                "measurement_name",
                "pixel_rmse_xy_nm",
                "instrument_id",
            ]
        ],
        on=["group_id", "run_id", "category", "level_name", "measurement_name", "instrument_id"],
        suffixes=("_f2", "_f0"),
    )
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()
    merged["f2_error_nm"] = merged["pixel_rmse_xy_nm_f2"]
    merged["f0_error_nm"] = merged["pixel_rmse_xy_nm_f0"]
    merged["harmful_update"] = merged["f2_error_nm"] > merged["f0_error_nm"]
    merged["harmful_magnitude_nm"] = np.maximum(
        merged["f2_error_nm"] - merged["f0_error_nm"], 0.0
    )
    merged["matched_i0_nominal"] = (
        (merged["instrument_id"] == "I0") & (merged["level_name"] == "nominal")
    )
    diagnostic_directions = {
        "conditional_se_a": "ascending",
        "n_independent_contrasts": "descending",
        "n_released_observations": "descending",
        "latest_release_age_s": "ascending",
        "normalized_residual_rms": "ascending",
        "condition_number": "ascending",
        "shared_reference_noise_std_nm": "ascending",
        "effective_history_duration_s": "descending",
        "conditional_information_a": "descending",
    }
    coverage_grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows: list[dict[str, Any]] = []
    for diagnostic, direction in diagnostic_directions.items():
        if diagnostic not in merged.columns:
            continue
        values = pd.to_numeric(merged[diagnostic], errors="coerce")
        valid = values.notna()
        if not valid.any():
            continue
        order = np.argsort(
            values[valid].to_numpy(dtype=float),
            kind="mergesort",
        )
        ordered_index = values[valid].index.to_numpy()[order]
        if direction == "descending":
            ordered_index = ordered_index[::-1]
        for coverage in coverage_grid:
            n_accept = max(1, int(round(float(coverage) * len(ordered_index))))
            accepted = set(ordered_index[:n_accept])
            mask = merged.index.isin(accepted)
            accepted_rows = merged[mask]
            fallback_rows = merged[~mask]
            rows.append(
                {
                    "diagnostic": diagnostic,
                    "direction": direction,
                    "coverage": float(coverage),
                    "n_accepted": int(mask.sum()),
                    "n_fallback": int((~mask).sum()),
                    "mean_error_accepted_nm": float(accepted_rows["f2_error_nm"].mean())
                    if len(accepted_rows)
                    else float("nan"),
                    "mean_error_fallback_nm": float(fallback_rows["f2_error_nm"].mean())
                    if len(fallback_rows)
                    else float("nan"),
                    "overall_mean_f2_error_nm": float(merged["f2_error_nm"].mean()),
                    "mean_improvement_accepted_nm": float(
                        (accepted_rows["f0_error_nm"] - accepted_rows["f2_error_nm"]).mean()
                    )
                    if len(accepted_rows)
                    else float("nan"),
                    "mean_improvement_fallback_nm": float(
                        (fallback_rows["f0_error_nm"] - fallback_rows["f2_error_nm"]).mean()
                    )
                    if len(fallback_rows)
                    else float("nan"),
                    "harmful_frequency": float(merged["harmful_update"].mean()),
                    "mean_harmful_magnitude_nm": float(
                        merged.loc[merged["harmful_update"], "harmful_magnitude_nm"].mean()
                    )
                    if merged["harmful_update"].any()
                    else 0.0,
                }
            )
    acceptance_rows: list[dict[str, Any]] = []
    for strategy, baseline in (
        ("F2_online_nominal", "F0_nominal"),
        ("F3_online_prior", "F1_prior"),
    ):
        selected = primary[
            (primary["strategy"] == strategy) & (primary["category"] == "stable")
        ]
        base = primary[
            (primary["strategy"] == baseline) & (primary["category"] == "stable")
        ]
        if selected.empty or base.empty:
            continue
        merged_rule = selected.merge(
            base[
                [
                    "group_id",
                    "run_id",
                    "category",
                    "level_name",
                    "measurement_name",
                    "instrument_id",
                    "pixel_rmse_xy_nm",
                ]
            ],
            on=[
                "group_id",
                "run_id",
                "category",
                "level_name",
                "measurement_name",
                "instrument_id",
            ],
            suffixes=("_candidate", "_baseline"),
        )
        candidate_error = merged_rule["pixel_rmse_xy_nm_candidate"]
        baseline_error = merged_rule["pixel_rmse_xy_nm_baseline"]
        harmful = candidate_error > baseline_error
        harmful_magnitude = np.maximum(candidate_error - baseline_error, 0.0)
        accepted_mask = ~merged_rule["fallback"].astype(bool)
        accepted = merged_rule[accepted_mask]
        fallback = merged_rule[~accepted_mask]
        matched = merged_rule[
            (merged_rule["instrument_id"] == "I0")
            & (merged_rule["level_name"] == "nominal")
        ]
        weak = merged_rule[
            (merged_rule["instrument_id"] == "I0")
            & (merged_rule["level_name"] == "weak")
        ]
        acceptance_rows.append(
            {
                "strategy": strategy,
                "baseline_strategy": baseline,
                "n_runs": int(len(merged_rule)),
                "acceptance_fraction": float(np.mean(accepted_mask)),
                "fallback_fraction": float(np.mean(~accepted_mask)),
                "mean_error_accepted_nm": float(
                    accepted["pixel_rmse_xy_nm_candidate"].mean()
                )
                if len(accepted)
                else float("nan"),
                "mean_error_fallback_nm": float(
                    fallback["pixel_rmse_xy_nm_candidate"].mean()
                )
                if len(fallback)
                else float("nan"),
                "overall_mean_error_nm": float(candidate_error.mean()),
                "mean_baseline_error_nm": float(baseline_error.mean()),
                "matched_i0_nominal_mean_error_nm": float(
                    matched["pixel_rmse_xy_nm_candidate"].mean()
                )
                if len(matched)
                else float("nan"),
                "matched_i0_nominal_degradation_nm": float(
                    (
                        matched["pixel_rmse_xy_nm_candidate"]
                        - matched["pixel_rmse_xy_nm_baseline"]
                    ).mean()
                )
                if len(matched)
                else float("nan"),
                "weak_i0_mean_degradation_nm": float(
                    (
                        weak["pixel_rmse_xy_nm_candidate"]
                        - weak["pixel_rmse_xy_nm_baseline"]
                    ).mean()
                )
                if len(weak)
                else float("nan"),
                "harmful_frequency": float(harmful.mean()),
                "mean_harmful_magnitude_nm": float(harmful_magnitude[harmful].mean())
                if harmful.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(acceptance_rows)


def operating_regimes(
    evaluation_metrics: pd.DataFrame,
    evaluation_predictions: pd.DataFrame,
    pilot_timing_metrics: pd.DataFrame | None,
    *,
    config: Phase3A2Config,
) -> pd.DataFrame:
    min_groups = int(config.operating_regime.get("min_groups_cell", 3))
    count_edges = [-0.1, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0]
    count_labels = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50", "51-100", "101+"]
    age_edges = [0.0, 10.0, 60.0, 120.0, 240.0, 480.0, 960.0, 100000.0]
    age_labels = ["0-10", "11-60", "61-120", "121-240", "241-480", "481-960", "961+"]
    cell_values: dict[tuple[str, str, str, str, str], dict[str, list[float]]] = {}

    def add_cell(
        *,
        map_name: str,
        x_axis: str,
        x_bin: str,
        level: str,
        source: str,
        group_improvements: pd.Series,
    ) -> None:
        key = (map_name, x_axis, str(x_bin), str(level), source)
        bucket = cell_values.setdefault(key, {})
        for group_id, value in group_improvements.dropna().items():
            bucket.setdefault(str(group_id), []).append(float(value))

    # Stability data: primary and auxiliary; stable category; F2 vs F0.
    stability = evaluation_metrics[
        (evaluation_metrics["experiment"] == "stability")
        & (evaluation_metrics["category"] == "stable")
    ].copy()
    for role in ("primary", "auxiliary"):
        selected = stability[stability["measurement_role"] == role]
        base = selected[selected["strategy"] == "F0_nominal"]
        candidate = selected[selected["strategy"] == "F2_online_nominal"]
        if base.empty or candidate.empty:
            continue
        base_group = base.groupby(["group_id", "level_name", "instrument_id", "measurement_name"])[
            "pixel_rmse_xy_nm"
        ].mean()
        cand_group = candidate.groupby(
            ["group_id", "level_name", "instrument_id", "measurement_name"]
        )["pixel_rmse_xy_nm"].mean()
        merged = pd.concat([base_group, cand_group], axis=1, keys=["base", "cand"]).dropna()
        merged["improvement"] = merged["base"] - merged["cand"]
        for level, level_rows in merged.reset_index().groupby("level_name"):
            # Count bins use the actual released count from the metric table.
            actual = candidate[
                (candidate["level_name"] == level)
                & (candidate["measurement_role"] == role)
            ]
            count_value = int(actual["n_released_observations"].iloc[0]) if not actual.empty else -1
            count_bin = str(
                pd.cut(
                    [count_value],
                    bins=count_edges,
                    labels=count_labels,
                    right=True,
                )[0]
            )
            add_cell(
                map_name="observation_count",
                x_axis="released_observations",
                x_bin=count_bin,
                level=str(level),
                source=f"independent_evaluation_{role}",
                group_improvements=level_rows.set_index("group_id")["improvement"],
            )
            age_value = float(actual["latest_release_age_s"].iloc[0]) if not actual.empty else float("nan")
            if np.isfinite(age_value):
                age_bin = str(
                    pd.cut(
                        [age_value],
                        bins=age_edges,
                        labels=age_labels,
                        right=True,
                        include_lowest=True,
                    )[0]
                )
                add_cell(
                    map_name="observation_age",
                    x_axis="latest_release_age_s",
                    x_bin=age_bin,
                    level=str(level),
                    source=f"independent_evaluation_{role}",
                    group_improvements=level_rows.set_index("group_id")["improvement"],
                )
            # Instrument variation.
            for instrument_group, inst_rows in level_rows.groupby("instrument_id"):
                instrument_label = "I0" if instrument_group == "I0" else "variant"
                add_cell(
                    map_name="instrument_variation",
                    x_axis="instrument",
                    x_bin=instrument_label,
                    level=str(level),
                    source=f"independent_evaluation_{role}",
                    group_improvements=inst_rows.set_index("group_id")["improvement"],
                )

    # Pilot timing sweep (development, not independent).
    if pilot_timing_metrics is not None and not pilot_timing_metrics.empty:
        timing = pilot_timing_metrics[pilot_timing_metrics["experiment"] == "timing"]
        timing = timing[timing["category"] == "stable"]
        base = timing[timing["strategy"] == "F0_nominal"]
        candidate = timing[timing["strategy"] == "F2_online_nominal"]
        if not base.empty and not candidate.empty:
            base_group = base.groupby(["group_id", "level_name", "measurement_name"])[
                "pixel_rmse_xy_nm"
            ].mean()
            cand_group = candidate.groupby(["group_id", "level_name", "measurement_name"])[
                "pixel_rmse_xy_nm"
            ].mean()
            merged = pd.concat([base_group, cand_group], axis=1, keys=["base", "cand"]).dropna()
            merged["improvement"] = merged["base"] - merged["cand"]
            for (level, measurement), rows_level in merged.reset_index().groupby(
                ["level_name", "measurement_name"]
            ):
                actual = candidate[
                    (candidate["level_name"] == level)
                    & (candidate["measurement_name"] == measurement)
                ]
                if actual.empty:
                    continue
                count_value = int(actual["n_released_observations"].iloc[0])
                count_bin = str(
                    pd.cut(
                        [count_value],
                        bins=count_edges,
                        labels=count_labels,
                        right=True,
                    )[0]
                )
                add_cell(
                    map_name="observation_count",
                    x_axis="released_observations",
                    x_bin=count_bin,
                    level=str(level),
                    source="development_timing_pilot",
                    group_improvements=rows_level.set_index("group_id")["improvement"],
                )
                age_value = float(actual["latest_release_age_s"].iloc[0])
                age_bin = str(
                    pd.cut(
                        [age_value],
                        bins=age_edges,
                        labels=age_labels,
                        right=True,
                        include_lowest=True,
                    )[0]
                )
                add_cell(
                    map_name="observation_age",
                    x_axis="latest_release_age_s",
                    x_bin=age_bin,
                    level=str(level),
                    source="development_timing_pilot",
                    group_improvements=rows_level.set_index("group_id")["improvement"],
                )

    # Forecast-horizon map on the independent evaluation.
    if not evaluation_predictions.empty:
        pred = evaluation_predictions[
            (evaluation_predictions["category"] == "stable")
            & (evaluation_predictions["measurement_role"].isin(["primary", "auxiliary"]))
        ]
        base = pred[pred["strategy"] == "F0_nominal"]
        candidate = pred[pred["strategy"] == "F2_online_nominal"]
        if not base.empty and not candidate.empty:
            base_group = base.groupby(["group_id", "level_name", "horizon_s", "measurement_role"])[
                "error_xy_nm"
            ].mean()
            cand_group = candidate.groupby(
                ["group_id", "level_name", "horizon_s", "measurement_role"]
            )["error_xy_nm"].mean()
            merged = pd.concat([base_group, cand_group], axis=1, keys=["base", "cand"]).dropna()
            merged["improvement"] = merged["base"] - merged["cand"]
            for (level, horizon, role), rows_level in merged.reset_index().groupby(
                ["level_name", "horizon_s", "measurement_role"]
            ):
                add_cell(
                    map_name="forecast_horizon",
                    x_axis="horizon_s",
                    x_bin=str(int(horizon)),
                    level=str(level),
                    source=f"independent_evaluation_{role}",
                    group_improvements=rows_level.set_index("group_id")["improvement"],
                )
    rows: list[dict[str, Any]] = []
    for (map_name, x_axis, x_bin, level, source), bucket in sorted(cell_values.items()):
        values = np.asarray([np.mean(v) for v in bucket.values()], dtype=float)
        n = int(values.size)
        n_group_config_observations = int(sum(len(v) for v in bucket.values()))
        if n == 0:
            continue
        mean = float(values.mean())
        if n < min_groups:
            classification = "insufficient"
            evidence = "insufficient"
            ci_low, ci_high = float("nan"), float("nan")
        else:
            ci_low, ci_high = _bootstrap_mean_ci(
                values,
                replicates=int(config.bootstrap.get("replicates", 2000)),
                seed=stable_seed(
                    int(config.bootstrap.get("seed", 0)),
                    "map",
                    map_name,
                    x_bin,
                    level,
                    source,
                ),
                confidence=float(config.bootstrap.get("confidence", 0.95)),
            )
            if mean <= -0.05:
                classification = "harmful"
                evidence = "provisional" if ci_high < 0.0 else "inconclusive"
            elif mean >= 0.1:
                classification = "beneficial"
                evidence = "statistically_supported" if ci_low > 0.0 else "provisional"
            else:
                classification = "inconclusive"
                evidence = "inconclusive"
        rows.append(
            {
                "map": map_name,
                "x_axis": x_axis,
                "x_bin": str(x_bin),
                "level_name": str(level),
                "source": source,
                "n_groups": n,
                "n_group_config_observations": n_group_config_observations,
                "mean_improvement_nm": mean,
                "ci_low_nm": ci_low,
                "ci_high_nm": ci_high,
                "classification": classification,
                "evidence": evidence,
                "min_groups": min_groups,
            }
        )
    return pd.DataFrame(rows)


def run_phase3a2_analysis(project_root: str | Path) -> dict[str, Any]:
    """Compute statistics, risk-coverage, threshold sensitivity, and regime maps."""

    root = Path(project_root).resolve()
    started = time.perf_counter()
    config = load_phase3a2_config(root / "configs" / "phase3a2.yaml")
    output_dir = root / "results" / "phase3a2" / "analysis"
    stats_dir = root / "results" / "phase3a2" / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_metrics = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "evaluation_metrics.csv"
    )
    evaluation_predictions = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "evaluation_predictions.csv"
    )
    pilot_timing_path = root / "results" / "phase3a2" / "pilot" / "pilot_timing_metrics.csv"
    pilot_timing = pd.read_csv(pilot_timing_path) if pilot_timing_path.exists() else None
    summary, individual = comparison_statistics(
        evaluation_metrics,
        config.comparisons,
        bootstrap=config.bootstrap,
    )
    summary.to_csv(stats_dir / "comparison_summary.csv", index=False)
    individual.to_csv(stats_dir / "group_improvements.csv", index=False)
    thresholds = threshold_sensitivity(individual, config=config)
    thresholds.to_csv(stats_dir / "threshold_sensitivity.csv", index=False)
    risk, acceptance = risk_coverage_analysis(evaluation_metrics, config=config)
    risk.to_csv(stats_dir / "risk_coverage.csv", index=False)
    acceptance.to_csv(stats_dir / "rule_acceptance_summary.csv", index=False)
    maps = operating_regimes(
        evaluation_metrics, evaluation_predictions, pilot_timing, config=config
    )
    maps.to_csv(stats_dir / "operating_regimes.csv", index=False)
    payload = {
        "phase": "3A.2",
        "status": "analysis_completed",
        "comparison_summary": summary.to_dict(orient="records"),
        "threshold_sensitivity_rows": int(len(thresholds)),
        "risk_coverage_rows": int(len(risk)),
        "operating_regime_rows": int(len(maps)),
        "prior_calibration": {
            "n_prior_runs": int(
                len(pd.read_csv(root / "results" / "phase3a2" / "evaluation" / "prior_calibration_runs.csv"))
            )
        },
        "sealed_protocols_accessed": False,
        "neural_network_trained": False,
        "runtime_s": float(time.perf_counter() - started),
    }
    (stats_dir / "statistics_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload
