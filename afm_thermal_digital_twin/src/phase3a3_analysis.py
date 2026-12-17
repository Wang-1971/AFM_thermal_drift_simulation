"""Statistical analysis for the Phase 3A.3 prior-aware gating study.

The analysis keeps the instrument-by-protocol group as the sampling unit.  It
uses the preserved pixel-time XY RMSE metric and the pre-registered equal-weight
strength-stratum aggregation.  No sealed protocol, neural network, or scan
correction is involved.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .phase3_simulation import stable_seed
from .phase3a2_analysis import _bootstrap_mean_ci, _cluster_bootstrap_mean_ci
from .phase3a3_config import Phase3A3Config, load_phase3a3_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dict_weights(levels: Iterable[str],weights: Iterable[float] | None) -> dict[str, float]:
    level_list = [str(v) for v in levels]
    if weights is None:
        return {level: 1.0 / len(level_list) for level in level_list}
    values = [float(v) for v in weights]
    if len(values) != len(level_list):
        raise ValueError("level weights must match levels")
    return {level: value for level, value in zip(level_list, values)}


def _dict_offset_weights(
    offsets: Iterable[float] | None,
    weights: Iterable[float] | None,
) -> dict[float, float] | None:
    if offsets is None or weights is None:
        return None
    offset_list = [float(v) for v in offsets]
    values = [float(v) for v in weights]
    if len(values) != len(offset_list):
        raise ValueError("offset weights must match offsets")
    return {round(offset, 12): value for offset, value in zip(offset_list, values)}


def _pair_rows(
    metrics: pd.DataFrame,
    *,
    baseline: str,
    candidate: str,
    measurement: str,
    category: str,
    levels: Iterable[str],
    subcategory: str | None = None,
    instrument_filter: str = "all",
) -> pd.DataFrame:
    selected = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == measurement)
        & (metrics["category"] == category)
        & (metrics["level_name"].astype(str).isin([str(v) for v in levels]))
    ]
    if subcategory is not None:
        selected = selected[selected["subcategory"].astype(str) == str(subcategory)]
    if instrument_filter != "all":
        selected = selected[selected["instrument_id"].astype(str) == str(instrument_filter)]
    keys = ["group_id", "run_id", "measurement_name"]
    base = selected[selected["strategy"] == baseline][
        keys
        + [
            "instrument_id",
            "protocol_name",
            "category",
            "subcategory",
            "level_name",
            "f_run_offset_1_per_K",
            "pixel_rmse_xy_nm",
        ]
    ].copy()
    cand = selected[selected["strategy"] == candidate][keys + ["pixel_rmse_xy_nm"]].copy()
    base = base.rename(columns={"pixel_rmse_xy_nm": "baseline_rmse_nm"})
    cand = cand.rename(columns={"pixel_rmse_xy_nm": "candidate_rmse_nm"})
    merged = base.merge(cand, on=keys, how="inner", validate="one_to_one")
    merged["improvement_nm"] = (
        merged["baseline_rmse_nm"] - merged["candidate_rmse_nm"]
    )
    return merged


def _group_primary(
    metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    baseline: str,
    candidate: str,
    measurement: str,
    category: str,
    levels: Iterable[str],
    level_weights: Iterable[float] | None = None,
    offsets: Iterable[float] | None = None,
    offset_weights: Iterable[float] | None = None,
    subcategory: str | None = None,
    instrument_filter: str = "all",
    tie_tolerance_nm: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    level_weights_map = _dict_weights(levels, level_weights)
    offset_weights_map = _dict_offset_weights(offsets, offset_weights)
    merged = _pair_rows(
        metrics,
        baseline=baseline,
        candidate=candidate,
        measurement=measurement,
        category=category,
        levels=levels,
        subcategory=subcategory,
        instrument_filter=instrument_filter,
    )
    merged["level_weight"] = merged["level_name"].map(level_weights_map).astype(float)
    if offset_weights_map is not None:
        merged["offset_weight"] = (
            merged["f_run_offset_1_per_K"].astype(float).round(12).map(offset_weights_map)
        ).astype(float)
    else:
        merged["offset_weight"] = 1.0
    merged["weight"] = merged["level_weight"] * merged["offset_weight"]
    rows: list[dict[str, Any]] = []
    for group_id, group in merged.groupby("group_id", sort=True):
        weight_sum = float(group["weight"].sum())
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            continue
        rows.append(
            {
                "group_id": str(group_id),
                "instrument_id": str(group["instrument_id"].iloc[0]),
                "protocol_name": str(group["protocol_name"].iloc[0]),
                "category": str(group["category"].iloc[0]),
                "subcategory": str(group["subcategory"].iloc[0]),
                "n_pairs": int(len(group)),
                "weight_sum": weight_sum,
                "baseline_rmse_nm": float(
                    np.average(group["baseline_rmse_nm"], weights=group["weight"])
                ),
                "candidate_rmse_nm": float(
                    np.average(group["candidate_rmse_nm"], weights=group["weight"])
                ),
                "improvement_nm": float(
                    np.average(group["improvement_nm"], weights=group["weight"])
                ),
            }
        )
    frame = pd.DataFrame(rows)
    missing = {
        "n_baseline_rows": int(len(metrics[metrics["strategy"] == baseline])),
        "n_candidate_rows": int(len(metrics[metrics["strategy"] == candidate])),
        "n_paired_rows": int(len(merged)),
        "n_groups_paired": int(frame["group_id"].nunique()) if not frame.empty else 0,
    }
    if tie_tolerance_nm is None:
        tie_tolerance_nm = float(config.thresholds.get("tie_tolerance_nm", 1.0e-9))
    if not frame.empty:
        delta = frame["improvement_nm"].to_numpy(dtype=float)
        frame["win"] = delta > float(tie_tolerance_nm)
        frame["tie"] = np.abs(delta) <= float(tie_tolerance_nm)
        frame["degraded"] = delta < -float(tie_tolerance_nm)
    return frame, merged, missing


def _leave_one_out(group_frame: pd.DataFrame) -> dict[str, Any]:
    if group_frame.empty:
        return {"instruments": {}, "protocols": {}, "min_instrument_mean_nm": float("nan"), "min_protocol_mean_nm": float("nan")}
    values = group_frame["improvement_nm"].to_numpy(dtype=float)
    instruments = sorted(group_frame["instrument_id"].astype(str).unique())
    protocols = sorted(group_frame["protocol_name"].astype(str).unique())
    inst_means = {}
    for instrument in instruments:
        keep = group_frame["instrument_id"].astype(str).to_numpy() != instrument
        inst_means[instrument] = float(np.mean(values[keep])) if keep.any() else float("nan")
    proto_means = {}
    for protocol in protocols:
        keep = group_frame["protocol_name"].astype(str).to_numpy() != protocol
        proto_means[protocol] = float(np.mean(values[keep])) if keep.any() else float("nan")
    return {
        "instruments": inst_means,
        "protocols": proto_means,
        "min_instrument_mean_nm": float(min(inst_means.values())) if inst_means else float("nan"),
        "min_protocol_mean_nm": float(min(proto_means.values())) if proto_means else float("nan"),
    }


def _two_way_cluster_bootstrap_ci(
    group_frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    instruments = sorted(group_frame["instrument_id"].astype(str).unique())
    protocols = sorted(group_frame["protocol_name"].astype(str).unique())
    if len(instruments) < 2 or len(protocols) < 2:
        return float("nan"), float("nan")
    matrix = group_frame.pivot_table(
        index="instrument_id",
        columns="protocol_name",
        values="improvement_nm",
        aggfunc="mean",
    ).reindex(index=instruments, columns=protocols)
    array = matrix.to_numpy(dtype=float)
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        row_idx = rng.integers(0, len(instruments), size=len(instruments))
        col_idx = rng.integers(0, len(protocols), size=len(protocols))
        sample = array[np.ix_(row_idx, col_idx)]
        means[index] = float(np.nanmean(sample))
    alpha = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def summarize_group_improvement(
    group_frame: pd.DataFrame,
    *,
    config: Phase3A3Config,
    seed_key: str,
    thresholds: bool = True,
) -> dict[str, Any]:
    if group_frame.empty:
        return {"n_groups": 0}
    values = group_frame["improvement_nm"].to_numpy(dtype=float)
    instruments = group_frame["instrument_id"].astype(str).to_numpy()
    protocols = group_frame["protocol_name"].astype(str).to_numpy()
    replicates = int(config.bootstrap.get("replicates", 5000))
    seed = int(stable_seed(int(config.bootstrap.get("seed", 0)), seed_key, "group"))
    confidence = float(config.bootstrap.get("confidence", 0.95))
    cluster_replicates = int(config.bootstrap.get("cluster_replicates", replicates))
    cluster_seed = int(stable_seed(int(config.bootstrap.get("seed", 0)), seed_key, "cluster"))
    ci_low, ci_high = _bootstrap_mean_ci(
        values, replicates=replicates, seed=seed, confidence=confidence
    )
    inst_low, inst_high = _cluster_bootstrap_mean_ci(
        values,
        instruments,
        replicates=cluster_replicates,
        seed=cluster_seed,
        confidence=confidence,
    )
    proto_low, proto_high = _cluster_bootstrap_mean_ci(
        values,
        protocols,
        replicates=cluster_replicates,
        seed=cluster_seed + 1,
        confidence=confidence,
    )
    two_low, two_high = _two_way_cluster_bootstrap_ci(
        group_frame,
        replicates=cluster_replicates,
        seed=cluster_seed + 2,
        confidence=confidence,
    )
    tie_tolerance = float(config.thresholds.get("tie_tolerance_nm", 1.0e-9))
    delta = group_frame["improvement_nm"].to_numpy(dtype=float)
    win_count = int(np.sum(delta > tie_tolerance))
    tie_count = int(np.sum(np.abs(delta) <= tie_tolerance))
    degraded_count = int(np.sum(delta < -tie_tolerance))
    degradation = -values
    degradation_low, degradation_high = -ci_high, -ci_low
    leave_one = _leave_one_out(group_frame)
    summary: dict[str, Any] = {
        "n_groups": int(len(values)),
        "n_instruments": int(len(np.unique(instruments))),
        "n_protocols": int(len(np.unique(protocols))),
        "mean_baseline_nm": float(group_frame["baseline_rmse_nm"].mean()),
        "mean_candidate_nm": float(group_frame["candidate_rmse_nm"].mean()),
        "mean_improvement_nm": float(np.mean(values)),
        "median_improvement_nm": float(np.median(values)),
        "mean_degradation_nm": float(np.mean(degradation)),
        "median_degradation_nm": float(np.median(degradation)),
        "group_ci_low_nm": float(ci_low),
        "group_ci_high_nm": float(ci_high),
        "degradation_ci_low_nm": float(degradation_low),
        "degradation_ci_high_nm": float(degradation_high),
        "instrument_cluster_ci_low_nm": float(inst_low),
        "instrument_cluster_ci_high_nm": float(inst_high),
        "protocol_cluster_ci_low_nm": float(proto_low),
        "protocol_cluster_ci_high_nm": float(proto_high),
        "two_way_cluster_ci_low_nm": float(two_low),
        "two_way_cluster_ci_high_nm": float(two_high),
        "win_count": win_count,
        "tie_count": tie_count,
        "degraded_count": degraded_count,
        "win_fraction": float(win_count / len(values)),
        "tie_fraction": float(tie_count / len(values)),
        "degradation_fraction": float(degraded_count / len(values)),
        "worst_group_degradation_nm": float(np.min(values)),
        "worst_group_improvement_nm": float(np.min(values)),
        "best_group_improvement_nm": float(np.max(values)),
        "p05_improvement_nm": float(np.percentile(values, 5.0)),
        "p95_improvement_nm": float(np.percentile(values, 95.0)),
        "fraction_degradation_gt_0p05": float(np.mean(degradation > 0.05)),
        "tie_tolerance_nm": tie_tolerance,
        "leave_one_out": leave_one,
        "leave_one_min_instrument_mean_nm": float(leave_one["min_instrument_mean_nm"]),
        "leave_one_min_protocol_mean_nm": float(leave_one["min_protocol_mean_nm"]),
    }
    if thresholds:
        rows = []
        fovs = list(config.thresholds.get("sensitivity_fovs_nm", [100.0, 250.0, 500.0, 1000.0]))
        pixels = int(config.thresholds.get("image_scan_pixels", 192))
        for threshold in config.thresholds.get("sensitivity_nm", [0.05, 0.1, 0.2, 0.3, 0.5]):
            rows.append(
                {
                    "threshold_type": "nm",
                    "threshold_value": float(threshold),
                    "fov_nm": float("nan"),
                    "pixel_pitch_nm": float("nan"),
                    "n_groups": int(len(values)),
                    "fraction_meeting": float(np.mean(values >= float(threshold))),
                    "mean_improvement_nm": float(np.mean(values)),
                }
            )
        for fov in fovs:
            pitch = float(fov) / float(pixels)
            for threshold in config.thresholds.get("sensitivity_pixels", [0.02, 0.05, 0.1, 0.2, 0.5]):
                rows.append(
                    {
                        "threshold_type": "pixel_equivalent",
                        "threshold_value": float(threshold),
                        "fov_nm": float(fov),
                        "pixel_pitch_nm": float(pitch),
                        "n_groups": int(len(values)),
                        "fraction_meeting": float(
                            np.mean(values / pitch >= float(threshold))
                        ),
                        "mean_improvement_nm": float(np.mean(values)),
                    }
                )
        summary["threshold_sensitivity"] = rows
    return summary


# ---------------------------------------------------------------------------
# Benefit, safety, acceptance, and risk summaries
# ---------------------------------------------------------------------------
def benefit_summary(
    metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    candidate: str,
    baseline: str = "F1_prior",
    measurement: str = "primary",
    category: str = "run_to_run",
    levels: Iterable[str] = ("matched", "weak", "nominal", "stronger"),
    level_weights: Iterable[float] | None = (0.25, 0.25, 0.25, 0.25),
    offsets: Iterable[float] | None = (-0.0025, 0.0, 0.0025),
    offset_weights: Iterable[float] | None = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    subcategory: str | None = None,
    instrument_filter: str = "all",
    seed_key: str = "benefit",
) -> dict[str, Any]:
    group_frame, paired, missing = _group_primary(
        metrics,
        config,
        baseline=baseline,
        candidate=candidate,
        measurement=measurement,
        category=category,
        levels=levels,
        level_weights=level_weights,
        offsets=offsets,
        offset_weights=offset_weights,
        subcategory=subcategory,
        instrument_filter=instrument_filter,
    )
    return {
        "group_frame": group_frame,
        "paired_rows": paired,
        "missing": missing,
        "summary": summarize_group_improvement(
            group_frame, config=config, seed_key=seed_key
        ),
    }


def safety_summary(
    metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    candidate: str,
    baseline: str = "F1_prior",
    reference_base: str = "M3_matched_base",
    category: str = "stable",
    level: str,
    measurement: str = "primary",
    seed_key: str = "safety",
) -> dict[str, Any]:
    frame = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == measurement)
        & (metrics["category"] == category)
        & (metrics["level_name"].astype(str) == str(level))
    ]
    group_frame, _, missing = _group_primary(
        metrics,
        config,
        baseline=baseline,
        candidate=candidate,
        measurement=measurement,
        category=category,
        levels=[level],
        level_weights=[1.0],
        offsets=[0.0],
        offset_weights=[1.0],
        subcategory=None,
    )
    baseline_summary = summarize_group_improvement(
        group_frame,
        config=config,
        seed_key=f"{seed_key}_candidate_vs_f1_{level}",
        thresholds=False,
    )
    candidate_summary = baseline_summary
    base_frame, _, _ = _group_primary(
        metrics,
        config,
        baseline=reference_base,
        candidate=candidate,
        measurement=measurement,
        category=category,
        levels=[level],
        level_weights=[1.0],
        offsets=[0.0],
        offset_weights=[1.0],
    )
    f1_base_frame, _, _ = _group_primary(
        metrics,
        config,
        baseline=reference_base,
        candidate=baseline,
        measurement=measurement,
        category=category,
        levels=[level],
        level_weights=[1.0],
        offsets=[0.0],
        offset_weights=[1.0],
    )
    def _base_gap(frame: pd.DataFrame, model: str) -> dict[str, Any]:
        if frame.empty:
            return {"mean_gap_nm": float("nan"), "n_groups": 0, "group_ci_low_nm": float("nan"), "group_ci_high_nm": float("nan")}
        values = frame["improvement_nm"].to_numpy(dtype=float)
        summary = summarize_group_improvement(
            frame,
            config=config,
            seed_key=f"{seed_key}_{model}_vs_base_{level}",
            thresholds=False,
        )
        return {
            "mean_gap_nm": float(-np.mean(values)),
            "median_gap_nm": float(-np.median(values)),
            "n_groups": int(len(values)),
            "group_ci_low_nm": float(-summary["group_ci_high_nm"]),
            "group_ci_high_nm": float(-summary["group_ci_low_nm"]),
            "note": "Reference upper-bound gap: true matched base uses the true nested a=0 strength, not deployable.",
        }

    i0 = group_frame[group_frame["instrument_id"].astype(str) == str(config.safety.get("i0_instrument", "I0"))]
    i0_summary = summarize_group_improvement(
        i0,
        config=config,
        seed_key=f"{seed_key}_i0_{level}",
        thresholds=False,
    )
    mean_degradation = float(-baseline_summary.get("mean_improvement_nm", float("nan")))
    upper = float(baseline_summary.get("degradation_ci_high_nm", float("nan")))
    max_deg = float(config.safety.get("max_mean_degradation_nm", 0.05))
    safety_pass = bool(np.isfinite(upper) and upper <= max_deg)
    return {
        "candidate": candidate,
        "baseline": baseline,
        "reference_base": reference_base,
        "category": category,
        "level": level,
        "measurement": measurement,
        "n_groups": int(len(group_frame)),
        "group_frame": group_frame,
        "missing": missing,
        "candidate_vs_f1": baseline_summary,
        "mean_degradation_nm": mean_degradation,
        "degradation_upper_95_nm": upper,
        "max_mean_degradation_nm": max_deg,
        "safety_pass": safety_pass,
        "i0": i0_summary,
        "candidate_vs_base": _base_gap(base_frame, candidate),
        "f1_vs_base": _base_gap(f1_base_frame, baseline),
    }


def _accepted_join(
    metrics: pd.DataFrame,
    *,
    candidate: str,
    baseline: str,
    f3: str,
    measurement: str,
    category: str,
    levels: Iterable[str],
) -> pd.DataFrame:
    selected = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == measurement)
        & (metrics["category"] == category)
        & (metrics["level_name"].astype(str).isin([str(v) for v in levels]))
    ]
    keys = ["group_id", "run_id", "measurement_name"]
    cand = selected[selected["strategy"] == candidate][
        keys + ["pixel_rmse_xy_nm", "fallback", "fallback_reason", "acceptance_reason"]
    ].copy()
    base = selected[selected["strategy"] == baseline][keys + ["pixel_rmse_xy_nm"]].rename(
        columns={"pixel_rmse_xy_nm": "f1_rmse_nm"}
    )
    f3_frame = selected[selected["strategy"] == f3][
        keys + ["pixel_rmse_xy_nm", "fallback"]
    ].rename(columns={"pixel_rmse_xy_nm": "f3_rmse_nm", "fallback": "f3_fallback"})
    merged = cand.merge(base, on=keys, how="inner", validate="one_to_one").merge(
        f3_frame, on=keys, how="inner", validate="one_to_one"
    )
    merged = merged.rename(columns={"pixel_rmse_xy_nm": "candidate_rmse_nm"})
    merged["candidate_improvement_vs_f1_nm"] = (
        merged["f1_rmse_nm"] - merged["candidate_rmse_nm"]
    )
    merged["f3_improvement_vs_f1_nm"] = merged["f1_rmse_nm"] - merged["f3_rmse_nm"]
    merged["accepted"] = ~merged["fallback"].astype(bool)
    merged["f3_accepted"] = ~merged["f3_fallback"].astype(bool)
    return merged


def accepted_window_summary(
    metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    candidate: str,
    baseline: str = "F1_prior",
    f3: str = "F3_online_prior",
    measurement: str = "primary",
    category: str = "run_to_run",
    levels: Iterable[str] = ("matched", "weak", "nominal", "stronger"),
    seed_key: str = "accepted",
) -> dict[str, Any]:
    frame = _accepted_join(
        metrics,
        candidate=candidate,
        baseline=baseline,
        f3=f3,
        measurement=measurement,
        category=category,
        levels=levels,
    )
    total = int(len(frame))
    accepted = frame[frame["accepted"]]
    rejected = frame[~frame["accepted"]]
    gate_rejected_f3 = frame[(~frame["accepted"]) & (frame["f3_accepted"])]
    f3_accepted = frame[frame["f3_accepted"]]

    def _conditional(subset: pd.DataFrame, window: pd.DataFrame) -> dict[str, Any]:
        if subset.empty:
            return {
                "n": 0,
                "estimable": False,
                "accepted_rate": 0.0 if len(window) == 0 else 0.0,
                "mean_candidate_rmse_nm": float("nan"),
                "mean_f1_rmse_nm": float("nan"),
                "mean_f3_rmse_nm": float("nan"),
                "mean_improvement_vs_f1_nm": float("nan"),
                "mean_improvement_vs_f3_nm": float("nan"),
                "harmful_frequency": float("nan"),
                "mean_harmful_magnitude_nm": float("nan"),
            }
        harmful = subset["candidate_rmse_nm"] > subset["f1_rmse_nm"]
        magnitude = (subset["candidate_rmse_nm"] - subset["f1_rmse_nm"]).clip(lower=0.0)
        return {
            "n": int(len(subset)),
            "estimable": True,
            "accepted_rate": float(len(subset) / len(window)) if len(window) else float("nan"),
            "mean_candidate_rmse_nm": float(subset["candidate_rmse_nm"].mean()),
            "mean_f1_rmse_nm": float(subset["f1_rmse_nm"].mean()),
            "mean_f3_rmse_nm": float(subset["f3_rmse_nm"].mean()),
            "mean_improvement_vs_f1_nm": float(subset["candidate_improvement_vs_f1_nm"].mean()),
            "mean_improvement_vs_f3_nm": float(
                (subset["f3_rmse_nm"] - subset["candidate_rmse_nm"]).mean()
            ),
            "harmful_frequency": float(harmful.mean()),
            "mean_harmful_magnitude_nm": float(magnitude[harmful].mean())
            if harmful.any()
            else 0.0,
        }

    return {
        "candidate": candidate,
        "baseline": baseline,
        "f3": f3,
        "measurement": measurement,
        "category": category,
        "n_total": total,
        "n_accepted": int(len(accepted)),
        "n_rejected": int(len(rejected)),
        "n_gate_rejected_f3_accepted": int(len(gate_rejected_f3)),
        "candidate_acceptance_rate": float(len(accepted) / total) if total else float("nan"),
        "f3_acceptance_rate": float(len(f3_accepted) / total) if total else float("nan"),
        "accepted": _conditional(accepted, frame),
        "rejected_fallback": _conditional(rejected, frame),
        "gate_rejected_f3_accepted": _conditional(gate_rejected_f3, frame),
        "f3_accepted_all": _conditional(f3_accepted, frame),
        "all_predictions": {
            "n": total,
            "mean_candidate_rmse_nm": float(frame["candidate_rmse_nm"].mean()) if total else float("nan"),
            "mean_f1_rmse_nm": float(frame["f1_rmse_nm"].mean()) if total else float("nan"),
            "mean_f3_rmse_nm": float(frame["f3_rmse_nm"].mean()) if total else float("nan"),
            "net_benefit_vs_f1_nm": float(frame["candidate_improvement_vs_f1_nm"].mean())
            if total
            else float("nan"),
            "net_benefit_f3_vs_f1_nm": float(frame["f3_improvement_vs_f1_nm"].mean())
            if total
            else float("nan"),
        },
        "denominator": "all primary-scenario run-measurement predictions (12 run-to-run frame runs per group)",
    }


def risk_coverage_development(
    pilot_metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    candidate: str,
    measurement: str = "primary",
    category: str = "run_to_run",
    levels: Iterable[str] = ("matched", "weak", "nominal", "stronger"),
) -> pd.DataFrame:
    selected = pilot_metrics[
        (pilot_metrics["experiment"] == "stability")
        & (pilot_metrics["measurement_role"] == measurement)
        & (pilot_metrics["category"] == category)
        & (pilot_metrics["level_name"].astype(str).isin([str(v) for v in levels]))
    ]
    cand = selected[selected["strategy"] == candidate].copy()
    base = selected[selected["strategy"] == "F1_prior"][
        ["group_id", "run_id", "measurement_name", "pixel_rmse_xy_nm"]
    ].rename(columns={"pixel_rmse_xy_nm": "f1_rmse_nm"})
    cand = cand.merge(
        base, on=["group_id", "run_id", "measurement_name"], how="inner"
    )
    cand["improvement_vs_f1_nm"] = cand["f1_rmse_nm"] - cand["pixel_rmse_xy_nm"]
    cand["f1_innovation_p_value"] = pd.to_numeric(
        cand.get("f1_innovation_p_value", np.nan), errors="coerce"
    )
    cand["prior_z"] = pd.to_numeric(cand.get("prior_z", np.nan), errors="coerce")
    cand["conditional_se_a"] = pd.to_numeric(
        cand.get("conditional_se_a", np.nan), errors="coerce"
    )
    cand["latest_release_age_s"] = pd.to_numeric(
        cand.get("latest_release_age_s", np.nan), errors="coerce"
    )
    cand["f3_accepted"] = ~cand["fallback"].astype(bool)
    rows: list[dict[str, Any]] = []
    grids = {
        "f1_innovation_p_value": [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0],
        "prior_z": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        "conditional_se_a": [0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
        "latest_release_age_s": [60.0, 120.0, 240.0, 480.0, 960.0],
    }
    for diagnostic, values in grids.items():
        for value in values:
            if diagnostic == "f1_innovation_p_value":
                accepted = cand["f3_accepted"] & (cand[diagnostic] <= float(value))
            elif diagnostic == "prior_z":
                accepted = cand["f3_accepted"] & (cand[diagnostic] >= float(value))
            else:
                accepted = cand["f3_accepted"] & (cand[diagnostic] <= float(value))
            subset = cand[accepted]
            rows.append(
                {
                    "diagnostic": diagnostic,
                    "threshold": float(value),
                    "coverage": float(len(subset) / len(cand)) if len(cand) else float("nan"),
                    "n_accepted": int(len(subset)),
                    "n_total": int(len(cand)),
                    "mean_error_nm": float(subset["pixel_rmse_xy_nm"].mean())
                    if len(subset)
                    else float("nan"),
                    "mean_improvement_vs_f1_nm": float(
                        subset["improvement_vs_f1_nm"].mean()
                    )
                    if len(subset)
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Development selection and precision planning
# ---------------------------------------------------------------------------
def _coverage(
    metrics: pd.DataFrame,
    *,
    candidate: str,
    measurement: str = "primary",
    category: str = "run_to_run",
    levels: Iterable[str] = ("matched", "weak", "nominal", "stronger"),
) -> float:
    selected = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == measurement)
        & (metrics["category"] == category)
        & (metrics["level_name"].astype(str).isin([str(v) for v in levels]))
        & (metrics["strategy"] == candidate)
    ]
    if selected.empty:
        return float("nan")
    return float(np.mean(~selected["fallback"].astype(bool)))


def select_gate(
    pilot_metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    gate_rule_names: Iterable[str],
    primary_measurement: str = "primary",
) -> tuple[str | None, pd.DataFrame]:
    primary = config.primary
    levels = list(primary["levels"])
    level_weights = list(primary["level_weights"])
    offsets = list(primary["offsets_1_per_K"])
    offset_weights = list(primary["offset_weights"])
    selection = config.selection
    coverage_min = float(selection.get("coverage_min", 0.05))
    max_deg = float(selection.get("max_mean_degradation_nm", 0.05))
    dev_max_fraction = float(
        selection.get(
            "development_max_fraction_degradation_gt_0p05",
            1.0 / 6.0,
        )
    )
    rows: list[dict[str, Any]] = []
    candidates = ["F3_online_prior"] + list(gate_rule_names)
    for candidate in candidates:
        benefit = benefit_summary(
            pilot_metrics,
            config,
            candidate=candidate,
            baseline="F1_prior",
            measurement=primary["measurement"],
            category=primary["category"],
            levels=levels,
            level_weights=level_weights,
            offsets=offsets,
            offset_weights=offset_weights,
            seed_key=f"selection_{candidate}",
        )
        summary = benefit["summary"]
        safety = [
            safety_summary(
                pilot_metrics,
                config,
                candidate=candidate,
                level=str(layer["level"]),
                category=str(layer["category"]),
                measurement=primary["measurement"],
                seed_key=f"selection_{candidate}_{layer['name']}",
            )
            for layer in config.safety.get("layers", [])
        ]
        safety_values = [item["mean_degradation_nm"] for item in safety]
        safety_pass = bool(all(np.isfinite(v) and v <= max_deg for v in safety_values))
        tail_pass = bool(
            np.isfinite(summary.get("worst_group_improvement_nm", np.nan))
            and float(summary["worst_group_improvement_nm"]) >= float(config.tail["worst_group_min_nm"])
            and float(summary["fraction_degradation_gt_0p05"]) <= dev_max_fraction
        )
        coverage = _coverage(
            pilot_metrics,
            candidate=candidate,
            measurement=primary["measurement"],
            category=primary["category"],
            levels=levels,
        )
        leave_min = float(
            min(
                summary.get("leave_one_min_instrument_mean_nm", float("nan")),
                summary.get("leave_one_min_protocol_mean_nm", float("nan")),
            )
        )
        eligible = bool(
            np.isfinite(summary.get("mean_improvement_nm", np.nan))
            and float(summary["mean_improvement_nm"]) > 0.0
            and np.isfinite(coverage)
            and coverage >= coverage_min
            and safety_pass
            and tail_pass
            and np.isfinite(leave_min)
            and leave_min > 0.0
            and candidate != "F3_online_prior"
        )
        rows.append(
            {
                "rule_name": candidate,
                "baseline": "F1_prior",
                "category": primary["category"],
                "measurement": primary["measurement"],
                "n_groups": int(summary.get("n_groups", 0)),
                "primary_mean_improvement_nm": float(summary.get("mean_improvement_nm", np.nan)),
                "primary_median_improvement_nm": float(summary.get("median_improvement_nm", np.nan)),
                "primary_ci_low_nm": float(summary.get("group_ci_low_nm", np.nan)),
                "primary_ci_high_nm": float(summary.get("group_ci_high_nm", np.nan)),
                "primary_worst_group_nm": float(summary.get("worst_group_improvement_nm", np.nan)),
                "primary_fraction_degradation_gt_0p05": float(
                    summary.get("fraction_degradation_gt_0p05", np.nan)
                ),
                "primary_coverage": float(coverage),
                "primary_win_fraction": float(summary.get("win_fraction", np.nan)),
                "safety_mean_degradation_nm": json.dumps(
                    [float(v) for v in safety_values]
                ),
                "max_safety_degradation_nm": float(max(safety_values))
                if safety_values
                else float("nan"),
                "safety_pass": safety_pass,
                "tail_pass": tail_pass,
                "leave_one_min_mean_nm": leave_min,
                "leave_one_pass": bool(np.isfinite(leave_min) and leave_min > 0.0),
                "coverage_pass": bool(np.isfinite(coverage) and coverage >= coverage_min),
                "eligible": eligible,
                "is_gate_candidate": bool(candidate != "F3_online_prior"),
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["eligible"]].copy()
    if eligible.empty:
        table["selected"] = False
        return None, table
    eligible = eligible.sort_values(
        ["primary_mean_improvement_nm", "primary_coverage"],
        ascending=[False, False],
    )
    selected = str(eligible.iloc[0]["rule_name"])
    table["selected"] = table["rule_name"].astype(str) == selected
    return selected, table


def precision_plan(
    selected_rule: str | None,
    pilot_metrics: pd.DataFrame,
    config: Phase3A3Config,
    *,
    fallback_rule: str = "F3_online_prior",
) -> dict[str, Any]:
    candidate = selected_rule if selected_rule is not None else fallback_rule
    primary = config.primary
    benefit = benefit_summary(
        pilot_metrics,
        config,
        candidate=candidate,
        baseline="F1_prior",
        measurement=primary["measurement"],
        category=primary["category"],
        levels=list(primary["levels"]),
        level_weights=list(primary["level_weights"]),
        offsets=list(primary["offsets_1_per_K"]),
        offset_weights=list(primary["offset_weights"]),
        seed_key="precision",
    )
    frame = benefit["group_frame"]
    s_dev = float(frame["improvement_nm"].std(ddof=1)) if len(frame) > 1 else float("nan")
    target = float(config.precision.get("target_ci_halfwidth_nm", 0.10))
    inflation = float(config.precision.get("pilot_sd_inflation", 1.25))
    planning_sd = float(s_dev * inflation) if np.isfinite(s_dev) else float("nan")
    n_required = (
        int(np.ceil((1.96 * planning_sd / target) ** 2))
        if np.isfinite(planning_sd) and target > 0
        else 0
    )
    n_required = max(n_required, int(config.precision.get("min_groups", 24)))
    base_n = int(config.precision.get("n_groups_base", 30))
    aug_n = int(config.precision.get("n_groups_augmented", 42))
    if n_required <= base_n:
        augmented = False
        n_groups = base_n
        n_instruments = int(config.precision.get("instruments_base", 6))
        protocols = list(config.protocols["evaluation"])
    elif n_required <= aug_n:
        augmented = True
        n_groups = aug_n
        n_instruments = int(config.precision.get("instruments_augmented", 7))
        protocols = list(config.protocols["evaluation_augmented"])
    else:
        augmented = True
        n_groups = aug_n
        n_instruments = int(config.precision.get("instruments_augmented", 7))
        protocols = list(config.protocols["evaluation_augmented"])
    return {
        "selected_rule_used_for_planning": candidate,
        "selected_gate": selected_rule,
        "pilot_group_mean_improvement_nm": float(frame["improvement_nm"].mean())
        if len(frame)
        else float("nan"),
        "pilot_group_sd_nm": s_dev,
        "pilot_n_groups": int(len(frame)),
        "planning_sd_nm": planning_sd,
        "inflation_factor": inflation,
        "target_ci_halfwidth_nm": target,
        "n_required": int(n_required),
        "evaluation_n_groups": int(n_groups),
        "evaluation_n_instruments": int(n_instruments),
        "evaluation_protocols": protocols,
        "augmented": bool(augmented),
        "precision_target_met_at_plan": bool(n_required <= aug_n),
        "minimum_groups": int(config.precision.get("min_groups", 24)),
        "minimum_instruments": int(config.precision.get("min_instruments", 5)),
    }


# ---------------------------------------------------------------------------
# Decision rule and end-to-end analysis
# ---------------------------------------------------------------------------
def decision_from_results(
    *,
    candidate_selected: str | None,
    primary_summary: Mapping[str, Any],
    safety: Sequence[Mapping[str, Any]],
    primary_group_frame: pd.DataFrame,
    config: Phase3A3Config,
    evaluation_design: Mapping[str, Any],
) -> dict[str, Any]:
    mean = float(primary_summary.get("mean_improvement_nm", float("nan")))
    low = float(primary_summary.get("group_ci_low_nm", float("nan")))
    high = float(primary_summary.get("group_ci_high_nm", float("nan")))
    target = float(config.thresholds.get("provisional_primary_improvement_nm", 0.10))
    safety_pass = bool(safety and all(bool(item.get("safety_pass")) for item in safety))
    worst = float(primary_summary.get("worst_group_improvement_nm", float("nan")))
    fraction = float(primary_summary.get("fraction_degradation_gt_0p05", float("nan")))
    tail_pass = bool(
        np.isfinite(worst)
        and worst >= float(config.tail.get("worst_group_min_nm", -0.20))
        and np.isfinite(fraction)
        and fraction <= float(config.tail.get("max_fraction_degradation_gt_0p05", 0.10))
    )
    loo_inst = float(primary_summary.get("leave_one_min_instrument_mean_nm", float("nan")))
    loo_proto = float(primary_summary.get("leave_one_min_protocol_mean_nm", float("nan")))
    influence_pass = bool(
        np.isfinite(loo_inst)
        and np.isfinite(loo_proto)
        and loo_inst >= float(config.selection.get("leave_one_out_min_primary_nm", 0.0))
        and loo_proto >= float(config.selection.get("leave_one_out_min_primary_nm", 0.0))
    )
    n_min = int(config.precision.get("min_groups", 24))
    n_instruments_min = int(config.precision.get("min_instruments", 5))
    sample_pass = bool(
        int(evaluation_design.get("n_groups", 0)) >= n_min
        and int(evaluation_design.get("n_instruments", 0)) >= n_instruments_min
    )
    statistical_support = bool(
        np.isfinite(mean) and mean >= target and np.isfinite(low) and low > 0.0
    )
    at_least_target = bool(np.isfinite(low) and low >= target)
    gate_present = candidate_selected is not None
    candidate_pass = bool(
        gate_present
        and sample_pass
        and statistical_support
        and safety_pass
        and tail_pass
        and influence_pass
    )
    f1_default_supported = bool(
        len(safety) > 0
        and all(
            np.isfinite(float(item.get("f1_vs_base", {}).get("mean_gap_nm", float("nan"))))
            for item in safety
        )
    )
    if candidate_pass:
        q2 = "SUPPORTED"
        q3 = "SUPPORTED"
        q7 = "CONDITIONAL"
    elif gate_present:
        q2 = "NOT SUPPORTED"
        q3 = "SUPPORTED" if safety_pass else "NOT SUPPORTED"
        q7 = "NOT SUPPORTED"
    else:
        q2 = "NOT SUPPORTED"
        q3 = "SUPPORTED" if safety_pass else "INSUFFICIENT EVIDENCE"
        q7 = "NOT SUPPORTED"
    return {
        "candidate_selected": candidate_selected,
        "candidate_is_f1": bool(not gate_present),
        "primary_mean_improvement_nm": mean,
        "primary_ci_low_nm": low,
        "primary_ci_high_nm": high,
        "target_mean_nm": target,
        "statistical_support_and_target": statistical_support,
        "claim_at_least_0p10_nm": at_least_target,
        "safety_pass": safety_pass,
        "tail_pass": tail_pass,
        "influence_pass": influence_pass,
        "sample_pass": sample_pass,
        "candidate_pass": candidate_pass,
        "f1_default_supported": f1_default_supported,
        "minimum_groups": n_min,
        "minimum_instruments": n_instruments_min,
        "leave_one_min_instrument_nm": loo_inst,
        "leave_one_min_protocol_nm": loo_proto,
        "primary_n_groups": int(primary_summary.get("n_groups", 0)),
        "decision_categories": {
            "q1_f1_suitable_default": "SUPPORTED" if f1_default_supported else "CONDITIONAL",
            "q2_when_update_worthwhile": q2,
            "q3_matched_weak_protected": q3,
            "q4_measurement_information_sufficient": "CONDITIONAL",
            "q5_generalize_instruments_programs": "CONDITIONAL",
            "q6_further_machine_learning": "NOT SUPPORTED",
            "q7_ready_for_independent_validation": q7,
        },
        "note": (
            "The primary frame has 1 independent contrast per axis and 2 axes; "
            "the F1 innovation dof is 2 and the noise/residual variance is not "
            "independently estimated. The gate is a causal decision, not an "
            "independent validation. The true matched base uses the true a=0 "
            "strength and is a reference upper bound."
        ),
    }


def _candidate_label(selected_gate: str | None) -> str:
    return "F3_prior_gate" if selected_gate is not None else "F1_prior"


def run_phase3a3_analysis(project_root: str | Path) -> dict[str, Any]:
    """Compute the pre-specified Phase 3A.3 evaluation statistics."""

    started = time.perf_counter()
    root = Path(project_root).resolve()
    config = load_phase3a3_config(root)
    design = json.loads(
        (root / "results" / "phase3a3" / "design_frozen.json").read_text(encoding="utf-8")
    )
    selected_gate = design.get("selected_gate_rule")
    candidate = _candidate_label(selected_gate)
    stats_dir = root / "results" / "phase3a3" / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    evaluation = pd.read_csv(
        root / "results" / "phase3a3" / "evaluation" / "evaluation_metrics.csv"
    )
    pilot = pd.read_csv(
        root / "results" / "phase3a3" / "pilot" / "pilot_stability_metrics.csv"
    )
    primary = dict(config.primary)
    levels = list(primary["levels"])
    level_weights = list(primary["level_weights"])
    offsets = list(primary["offsets_1_per_K"])
    offset_weights = list(primary["offset_weights"])

    primary_benefit = benefit_summary(
        evaluation,
        config,
        candidate=candidate,
        baseline="F1_prior",
        measurement=primary["measurement"],
        category=primary["category"],
        levels=levels,
        level_weights=level_weights,
        offsets=offsets,
        offset_weights=offset_weights,
        seed_key="evaluation_primary",
    )
    primary_frame = primary_benefit["group_frame"]
    primary_frame.to_csv(stats_dir / "primary_group_improvements.csv", index=False)
    primary_summary = primary_benefit["summary"]
    reference_f3 = benefit_summary(
        evaluation,
        config,
        candidate="F3_online_prior",
        baseline="F1_prior",
        measurement=primary["measurement"],
        category=primary["category"],
        levels=levels,
        level_weights=level_weights,
        offsets=offsets,
        offset_weights=offset_weights,
        seed_key="evaluation_f3_primary",
    )
    reference_f3["group_frame"].to_csv(
        stats_dir / "primary_f3_group_improvements.csv", index=False
    )
    anchor = benefit_summary(
        evaluation,
        config,
        candidate=candidate,
        baseline="F1_prior",
        measurement=primary["measurement"],
        category=primary["category"],
        levels=[str(v) for v in config.primary_anchor["levels"]],
        level_weights=list(config.primary_anchor["level_weights"]),
        offsets=list(config.primary_anchor["offsets_1_per_K"]),
        offset_weights=list(config.primary_anchor["offset_weights"]),
        seed_key="evaluation_primary_anchor",
    )
    secondary_rows: list[dict[str, Any]] = []
    secondary_details: dict[str, Any] = {}
    for item in config.secondary:
        measurement = str(item["measurement"])
        category = str(item["category"])
        item_levels = [str(v) for v in item["levels"]]
        subcategory = item.get("subcategory")
        benefit = benefit_summary(
            evaluation,
            config,
            candidate=candidate,
            baseline="F1_prior",
            measurement=measurement,
            category=category,
            levels=item_levels,
            level_weights=list(item["level_weights"]),
            offsets=offsets if category == "run_to_run" else [0.0],
            offset_weights=(
                offset_weights if category == "run_to_run" else [1.0]
            ),
            subcategory=None if subcategory is None else str(subcategory),
            seed_key=f"evaluation_secondary_{item['name']}",
        )
        secondary_details[str(item["name"])] = benefit
        row = {
            "secondary_name": str(item["name"]),
            "candidate": candidate,
            "measurement": measurement,
            "category": category,
            "subcategory": "" if subcategory is None else str(subcategory),
            **benefit["summary"],
        }
        secondary_rows.append(row)
    secondary_frame = pd.DataFrame(secondary_rows)
    secondary_frame.drop(columns=["leave_one_out"], errors="ignore").to_csv(
        stats_dir / "secondary_comparisons.csv", index=False
    )

    safety = [
        safety_summary(
            evaluation,
            config,
            candidate=candidate,
            level=str(layer["level"]),
            category=str(layer["category"]),
            measurement=str(primary["measurement"]),
            seed_key=f"evaluation_safety_{layer['name']}",
        )
        for layer in config.safety.get("layers", [])
    ]
    safety_table_rows: list[dict[str, Any]] = []
    safety_group_frames: list[pd.DataFrame] = []
    for layer, item in zip(config.safety.get("layers", []), safety):
        frame = item["group_frame"].copy()
        frame["safety_layer"] = str(layer["name"])
        safety_group_frames.append(frame)
        safety_table_rows.append(
            {
                "safety_layer": str(layer["name"]),
                "category": str(layer["category"]),
                "level": str(layer["level"]),
                "candidate": candidate,
                "baseline": "F1_prior",
                "n_groups": item["n_groups"],
                "mean_degradation_nm": item["mean_degradation_nm"],
                "degradation_upper_95_nm": item["degradation_upper_95_nm"],
                "max_allowed_degradation_nm": item["max_mean_degradation_nm"],
                "safety_pass": item["safety_pass"],
                "i0_mean_improvement_nm": float(
                    item["i0"].get("mean_improvement_nm", float("nan"))
                ),
                "f1_vs_base_gap_nm": item["f1_vs_base"].get("mean_gap_nm"),
                "candidate_vs_base_gap_nm": item["candidate_vs_base"].get("mean_gap_nm"),
            }
        )
    pd.DataFrame(safety_table_rows).to_csv(
        stats_dir / "safety_summary.csv", index=False
    )
    if safety_group_frames:
        pd.concat(safety_group_frames, ignore_index=True).to_csv(
            stats_dir / "safety_group_improvements.csv", index=False
        )
    (stats_dir / "safety_detailed.json").write_text(
        json.dumps(
            {
                name: {
                    key: value
                    for key, value in item.items()
                    if key not in {"group_frame"}
                }
                for name, item in zip(
                    [str(layer["name"]) for layer in config.safety.get("layers", [])],
                    safety,
                )
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    accepted = (
        accepted_window_summary(
            evaluation,
            config,
            candidate=candidate,
            measurement=primary["measurement"],
            category=primary["category"],
            levels=levels,
            seed_key="evaluation_accepted",
        )
        if selected_gate is not None
        else {
            "candidate": "F1_prior",
            "estimable": False,
            "note": "F1 was frozen; there is no candidate update window.",
        }
    )
    (stats_dir / "accepted_window.json").write_text(
        json.dumps(accepted, indent=2, default=str) + "\n", encoding="utf-8"
    )

    f3_stable_acceptance = {}
    for level in ["matched", "weak", "nominal", "stronger"]:
        selected = evaluation[
            (evaluation["experiment"] == "stability")
            & (evaluation["measurement_role"] == "primary")
            & (evaluation["category"] == "stable")
            & (evaluation["level_name"].astype(str) == level)
            & (evaluation["strategy"] == "F3_online_prior")
        ]
        if selected.empty:
            continue
        f3_stable_acceptance[level] = {
            "n": int(len(selected)),
            "acceptance_rate": float(np.mean(~selected["fallback"].astype(bool))),
            "mean_error_accepted_nm": float(
                selected.loc[~selected["fallback"].astype(bool), "pixel_rmse_xy_nm"].mean()
            )
            if (~selected["fallback"].astype(bool)).any()
            else float("nan"),
            "mean_error_fallback_nm": float(
                selected.loc[selected["fallback"].astype(bool), "pixel_rmse_xy_nm"].mean()
            )
            if selected["fallback"].astype(bool).any()
            else float("nan"),
        }
    (stats_dir / "f3_stable_acceptance.json").write_text(
        json.dumps(f3_stable_acceptance, indent=2) + "\n", encoding="utf-8"
    )

    # F1 default-supporting descriptive relative to F0 and the true matched base.
    f1_vs_f0 = {}
    for level in ["matched", "weak", "nominal", "stronger"]:
        benefit = benefit_summary(
            evaluation,
            config,
            candidate="F1_prior",
            baseline="F0_nominal",
            measurement="primary",
            category="stable",
            levels=[level],
            level_weights=[1.0],
            offsets=[0.0],
            offset_weights=[1.0],
            seed_key=f"evaluation_f1_vs_f0_{level}",
        )
        f1_vs_f0[level] = benefit["summary"]
    f1_base = {}
    for layer in safety:
        f1_base[str(layer["level"])] = layer["f1_vs_base"]
    f1_default_evidence = {
        "f1_vs_f0_stable_levels": f1_vs_f0,
        "f1_vs_true_matched_base": f1_base,
    }
    (stats_dir / "f1_default_evidence.json").write_text(
        json.dumps(f1_default_evidence, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    risk = risk_coverage_development(
        pilot,
        config,
        candidate="F3_online_prior",
        measurement="primary",
        category=primary["category"],
        levels=levels,
    )
    risk.to_csv(stats_dir / "development_risk_coverage.csv", index=False)
    frozen_point = {
        "candidate": candidate,
        "coverage": float(accepted.get("candidate_acceptance_rate", float("nan")))
        if selected_gate is not None
        else float("nan"),
        "n_accepted": int(accepted.get("n_accepted", 0)) if selected_gate is not None else 0,
        "n_total": int(accepted.get("n_total", 0)) if selected_gate is not None else 0,
        "accepted_error_nm": float(
            accepted.get("accepted", {}).get("mean_candidate_rmse_nm", float("nan"))
        )
        if selected_gate is not None
        else float("nan"),
        "accepted_improvement_vs_f1_nm": float(
            accepted.get("accepted", {}).get("mean_improvement_vs_f1_nm", float("nan"))
        )
        if selected_gate is not None
        else float("nan"),
        "note": "Evaluation is shown only as the frozen operating point; no evaluation risk curve is used for selection.",
    }
    (stats_dir / "evaluation_frozen_point.json").write_text(
        json.dumps(frozen_point, indent=2) + "\n", encoding="utf-8"
    )

    sensitivity = {
        "primary_group_frame": primary_summary,
        "leave_one_out": primary_summary.get("leave_one_out", {}),
        "instrument_cluster": {
            "ci_low_nm": primary_summary.get("instrument_cluster_ci_low_nm"),
            "ci_high_nm": primary_summary.get("instrument_cluster_ci_high_nm"),
        },
        "protocol_cluster": {
            "ci_low_nm": primary_summary.get("protocol_cluster_ci_low_nm"),
            "ci_high_nm": primary_summary.get("protocol_cluster_ci_high_nm"),
        },
        "two_way_cluster": {
            "ci_low_nm": primary_summary.get("two_way_cluster_ci_low_nm"),
            "ci_high_nm": primary_summary.get("two_way_cluster_ci_high_nm"),
        },
        "note": (
            "Instruments are random synthetic realizations; the E1-E5/E6 programs "
            "are fixed new implementations. Conclusions are limited to these "
            "programs; the two-way cluster interval is a sensitivity analysis."
        ),
    }
    (stats_dir / "instrument_protocol_sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2, default=str) + "\n", encoding="utf-8"
    )

    decision = decision_from_results(
        candidate_selected=selected_gate,
        primary_summary=primary_summary,
        safety=safety,
        primary_group_frame=primary_frame,
        config=config,
        evaluation_design=design.get("evaluation_design", {}),
    )
    (stats_dir / "decision.json").write_text(
        json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8"
    )

    summary = {
        "phase": "3A.3",
        "status": "analysis_completed",
        "selected_gate_rule": selected_gate,
        "selected_candidate": candidate,
        "primary": {
            "comparison": "F3_prior_gate_vs_F1" if selected_gate else "F1_vs_F1",
            "summary": primary_summary,
            "f3_reference": reference_f3["summary"],
            "anchor_nominal": anchor["summary"],
            "missing": primary_benefit["missing"],
            "definition": primary,
            "threshold_sensitivity": primary_summary.get("threshold_sensitivity", []),
        },
        "secondary": secondary_rows,
        "safety": safety_table_rows,
        "accepted": accepted,
        "f3_stable_acceptance": f3_stable_acceptance,
        "f1_default_evidence": f1_default_evidence,
        "decision": decision,
        "evaluation_design": design.get("evaluation_design", {}),
        "sealed_protocols_accessed": False,
        "neural_network_trained": False,
        "scan_correction": False,
        "phase3b_executed": False,
        "phase3c_executed": False,
        "runtime_s": float(time.perf_counter() - started),
    }
    (stats_dir / "statistics_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary
