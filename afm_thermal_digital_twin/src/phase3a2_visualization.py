"""Publication-quality Phase 3A.2 figures (300 dpi PNG + optional SVG)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .phase3_simulation import simulate_nominal_truth
from .phase3a2_config import load_phase3a2_config
from .phase3a2_measurement import make_measurement_history
from .phase3a2_pipeline import Phase3A2Runner
from .phase3a2_simulation import f_profile


def _save(fig: plt.Figure, figure_dir: Path, name: str) -> dict[str, str]:
    png = figure_dir / f"{name}.png"
    svg = figure_dir / f"{name}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return {"file": png.name, "svg": svg.name}


def _measurement_map(config: Any) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for entries in config.measurement_sweeps.values():
        for item in entries:
            mapping[item.name] = item
    return mapping


def _timeline(project_root: Path, config: Any, figure_dir: Path) -> dict[str, str]:
    runner = Phase3A2Runner(project_root, mode="analysis", stage="3a2")
    truth = simulate_nominal_truth(
        runner.protocols["P1"],
        runner.service.i0.thermal,
        runner.service.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    frame_history = make_measurement_history(
        truth,
        config.measurement_primary,
        t0_s=config.t0_s,
        sample_seed=1,
        reference_seed=2,
    )
    point_history = make_measurement_history(
        truth,
        config.measurement_auxiliary,
        t0_s=config.t0_s,
        sample_seed=3,
        reference_seed=4,
    )
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=False)
    # Frame panel.
    frame = frame_history.records.copy()
    frame = frame[frame["acquisition_start_s"] >= 0.0].sort_values("effective_time_s")
    frame = frame[frame["acquisition_start_s"] <= config.t0_s + 1.0e-9]
    for i, row in enumerate(frame.itertuples(index=False)):
        color = "#7f7f7f" if row.is_reference else ("#2ca02c" if row.used else "#d62728")
        axes[0].barh(
            i,
            width=float(row.acquisition_end_s - row.acquisition_start_s),
            left=float(row.acquisition_start_s),
            height=0.55,
            color=color,
            alpha=0.35,
        )
        axes[0].plot(float(row.effective_time_s), i, "o", color=color, ms=4)
        axes[0].plot(float(row.release_time_s), i, "|", color=color, ms=10, mew=2)
    # In-progress next frame, illustrative and not released by origin.
    n = len(frame)
    axes[0].barh(
        n,
        width=config.frame_time_s,
        left=720.0,
        height=0.55,
        color="#d62728",
        alpha=0.20,
        hatch="//",
    )
    axes[0].plot(
        960.0 + float(config.measurement_primary.latency_s),
        n,
        "|",
        color="#d62728",
        ms=10,
        mew=2,
    )
    labels = ["reference"] + [f"frame {i}" for i in range(1, n)] + ["next frame"]
    axes[0].set_yticks(range(n + 1))
    axes[0].set_yticklabels(labels[: n + 1], fontsize=7)
    axes[0].set_xlim(-20.0, 1000.0)
    axes[0].set_xticks([0.0, 240.0, 480.0, 720.0, 960.0])
    axes[0].set_ylabel("Completed frames")
    axes[0].set_title("(a) Completed-frame availability (240 s frames, 5 s latency)")
    axes[0].axvline(config.t0_s, color="black", ls="--", lw=1.2)
    axes[0].text(config.t0_s + 5.0, n + 0.1, "forecast origin", fontsize=7)
    axes[0].grid(alpha=0.25)
    # Point panel: show the last few released points and the next point.
    axes[1].set_title("(b) Instantaneous synthetic drift observations (10 s, 5 s latency)")
    point = point_history.records.copy()
    point = point[~point["is_reference"]].sort_values("effective_time_s")
    point = point[point["effective_time_s"] >= 900.0]
    for i, row in enumerate(point.itertuples(index=False)):
        color = "#2ca02c" if row.used else "#d62728"
        axes[1].plot(float(row.effective_time_s), i, "o", color=color, ms=4)
        axes[1].plot(float(row.release_time_s), i, "|", color=color, ms=10, mew=2)
        axes[1].hlines(i, float(row.effective_time_s), float(row.release_time_s), color=color, alpha=0.4)
    axes[1].plot(config.t0_s, len(point), "o", color="#d62728", ms=4)
    axes[1].plot(
        config.t0_s + float(config.measurement_auxiliary.latency_s),
        len(point),
        "|",
        color="#d62728",
        ms=10,
        mew=2,
    )
    axes[1].hlines(
        len(point),
        config.t0_s,
        config.t0_s + float(config.measurement_auxiliary.latency_s),
        color="#d62728",
        alpha=0.4,
    )
    axes[1].axvline(config.t0_s, color="black", ls="--", lw=1.2)
    axes[1].set_yticks(range(len(point) + 1))
    axes[1].set_yticklabels([""] * (len(point) + 1))
    axes[1].set_ylabel("Latest points")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(alpha=0.25)
    axes[1].set_xlim(700.0, 1000.0)
    fig.suptitle("Phase 3A.2 acquisition, effective timestamp, registration/release, and forecast origin", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save(fig, figure_dir, "figP3A2_01_measurement_timeline")


def _sweep_figure(
    timing: pd.DataFrame,
    *,
    sweep: str,
    x_series: str,
    xlabel: str,
    title: str,
    name: str,
    measurement_map: dict[str, Any],
    figure_dir: Path,
    logx: bool = False,
) -> dict[str, str]:
    selected = timing[
        (timing["measurement_sweep"] == sweep)
        & (timing["category"] == "stable")
        & (timing["level_name"] == "stronger")
    ].copy()
    selected["x_value"] = selected["measurement_name"].map(
        lambda key: getattr(measurement_map[key], x_series)
        if key in measurement_map
        else float("nan")
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for strategy, color in (
        ("F0_nominal", "#7f7f7f"),
        ("F1_prior", "#9467bd"),
        ("F2_online_nominal", "#1f77b4"),
        ("F3_online_prior", "#ff7f0e"),
    ):
        rows = selected[selected["strategy"] == strategy]
        if rows.empty:
            continue
        means = rows.groupby("x_value")["pixel_rmse_xy_nm"].mean().sort_index()
        axes[0].plot(means.index, means.values, marker="o", label=strategy, color=color)
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Mean pixel-time XY RMSE (nm)")
    axes[0].set_title("(a) Forecast error")
    if logx:
        axes[0].set_xscale("log")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    counts = selected[selected["strategy"] == "F2_online_nominal"].groupby("x_value")[
        "n_released_observations"
    ].mean()
    axes[1].plot(counts.index, counts.values, marker="s", color="#2ca02c")
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("Mean released observations")
    axes[1].set_title("(b) Released observation count")
    if logx:
        axes[1].set_xscale("log")
    axes[1].grid(alpha=0.25)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save(fig, figure_dir, name)


def make_phase3a2_figures(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config = load_phase3a2_config(root / "configs" / "phase3a2.yaml")
    figure_dir = root / "results" / "phase3a2" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, str]] = []
    timing = pd.read_csv(root / "results" / "phase3a2" / "pilot" / "pilot_timing_metrics.csv")
    evaluation = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "evaluation_metrics.csv"
    )
    comparisons = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "comparison_summary.csv"
    )
    group_improvements = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "group_improvements.csv"
    )
    risk = pd.read_csv(root / "results" / "phase3a2" / "statistics" / "risk_coverage.csv")
    acceptance = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "rule_acceptance_summary.csv"
    )
    regimes = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "operating_regimes.csv"
    )
    measurement_map = _measurement_map(config)

    outputs.append(_timeline(root, config, figure_dir))
    outputs.append(
        _sweep_figure(
            timing,
            sweep="point_interval",
            x_series="interval_s",
            xlabel="Observation interval (s)",
            title="Phase 3A.2 error versus instantaneous observation interval",
            name="figP3A2_02_error_vs_interval",
            measurement_map=measurement_map,
            figure_dir=figure_dir,
            logx=True,
        )
    )
    outputs.append(
        _sweep_figure(
            timing,
            sweep="point_latency",
            x_series="latency_s",
            xlabel="Processing latency (s)",
            title="Phase 3A.2 error versus observation latency",
            name="figP3A2_03_error_vs_latency",
            measurement_map=measurement_map,
            figure_dir=figure_dir,
        )
    )
    # History window and released count.
    selected = timing[
        (timing["measurement_sweep"] == "point_window")
        & (timing["category"] == "stable")
        & (timing["level_name"] == "stronger")
    ].copy()
    selected["window_s"] = selected["measurement_name"].map(
        lambda key: measurement_map[key].window_s if key in measurement_map else float("nan")
    )
    fig, axes = plt.subplots(figsize=(7.2, 4.4))
    ax = axes.twinx()
    for strategy, color in (("F0_nominal", "#7f7f7f"), ("F2_online_nominal", "#1f77b4"), ("F3_online_prior", "#ff7f0e")):
        rows = selected[selected["strategy"] == strategy]
        if rows.empty:
            continue
        means = rows.groupby("window_s")["pixel_rmse_xy_nm"].mean().sort_index()
        axes.plot(means.index, means.values, marker="o", label=strategy, color=color)
    counts = selected[selected["strategy"] == "F2_online_nominal"].groupby("window_s")[
        "n_released_observations"
    ].mean()
    ax.bar(counts.index, counts.values, width=35.0, color="#2ca02c", alpha=0.18)
    axes.set_xlabel("Requested history window (s)")
    axes.set_ylabel("Mean pixel-time XY RMSE (nm)")
    ax.set_ylabel("Released observations")
    axes.set_title("Phase 3A.2 history duration and released observation count")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A2_04_history_duration_count"))

    # Offline versus online.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    categories = [
        ("stable", "", "stable"),
        ("run_to_run", "", "run-to-run"),
        ("slow", "", "slow"),
        ("abrupt", "pre", "abrupt pre"),
        ("abrupt", "post", "abrupt post"),
    ]
    for label, color in (("F1_prior", "#7f7f7f"), ("F3_online_prior", "#ff7f0e")):
        values = []
        for category, sub, _ in categories:
            rows = evaluation[
                (evaluation["measurement_role"] == "primary")
                & (evaluation["category"] == category)
                & (evaluation["level_name"] == "nominal")
                & (evaluation["strategy"] == label)
            ]
            if sub:
                rows = rows[rows["subcategory"] == sub]
            values.append(float(rows["pixel_rmse_xy_nm"].mean()))
        axes[0].plot(
            [item[2] for item in categories],
            values,
            marker="o",
            label=label,
            color=color,
        )
    axes[0].set_ylabel("Mean pixel-time XY RMSE (nm)")
    axes[0].set_title("(a) Prior-calibrated: F1 vs F3")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    for role, offset in (("primary", -0.12), ("auxiliary", 0.12)):
        row = evaluation[
            (evaluation["measurement_role"] == role)
            & (evaluation["category"] == "stable")
            & (evaluation["level_name"] == "stronger")
        ]
        values = [
            float(row[row["strategy"] == strategy]["pixel_rmse_xy_nm"].mean())
            for strategy in ("F0_nominal", "F2_online_nominal")
        ]
        axes[1].bar(
            [0 + offset, 1 + offset],
            values,
            width=0.22,
            label=role,
        )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["F0", "F2"])
    axes[1].set_ylabel("Mean pixel-time XY RMSE (nm)")
    axes[1].set_title("(b) No prior: F0 vs F2, stable stronger")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.2 offline calibration versus online adaptation", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_05_offline_vs_online"))

    # Instrument stability and parameter-change profiles.
    times = np.arange(0.0, config.t0_s + config.frame_time_s + 1.0, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    profiles = [
        ("stable", "", 0.0, "stable"),
        ("run_to_run", "", -0.0025, "run-to-run -"),
        ("run_to_run", "", 0.0025, "run-to-run +"),
        ("slow", "", 0.0, "slow"),
        ("abrupt", "pre", 0.0, "abrupt pre"),
        ("abrupt", "post", 0.0, "abrupt post"),
    ]
    for category, sub, offset, label in profiles:
        values = f_profile(
            config,
            category=category,
            level_name="nominal",
            times_s=times,
            subcategory=sub,
            offset_1_per_K=offset,
        )
        axes[0].plot(times - config.t0_s, values, label=label)
    axes[0].axvline(0.0, color="black", ls="--", lw=1.0)
    axes[0].set_xlabel("Time relative to forecast origin (s)")
    axes[0].set_ylabel("Interaction strength f (1/K)")
    axes[0].set_title("(a) Declared strength scenarios")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)
    labels = ["stable", "run-\nto-run", "slow", "abrupt\npre", "abrupt\npost"]
    for strategy, color in (("F1_prior", "#7f7f7f"), ("F3_online_prior", "#ff7f0e")):
        values = []
        for category, sub in (
            ("stable", ""),
            ("run_to_run", ""),
            ("slow", ""),
            ("abrupt", "pre"),
            ("abrupt", "post"),
        ):
            rows = evaluation[
                (evaluation["measurement_role"] == "primary")
                & (evaluation["category"] == category)
                & (evaluation["level_name"] == "nominal")
                & (evaluation["strategy"] == strategy)
            ]
            if sub:
                rows = rows[rows["subcategory"] == sub]
            values.append(float(rows["pixel_rmse_xy_nm"].mean()))
        axes[1].plot(labels, values, marker="o", label=strategy, color=color)
    axes[1].set_ylabel("Mean pixel-time XY RMSE (nm)")
    axes[1].set_title("(b) Prior-calibrated error by scenario")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Phase 3A.2 instrument stability and parameter-change scenarios", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_06_instrument_stability"))

    # Operating-regime maps from the independent evaluation.
    independent = regimes[regimes["source"].str.startswith("independent_evaluation")]
    counts = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50", "51-100", "101+"]
    ages = ["0-10", "11-60", "61-120", "121-240", "241-480", "481-960", "961+"]
    levels = ["matched", "weak", "nominal", "stronger"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    panels = [
        (axes[0, 0], "observation_count", counts, "Released observations", "Observation count"),
        (axes[0, 1], "observation_age", ages, "Latest release age (s)", "Observation age"),
        (axes[1, 0], "instrument_variation", ["I0", "variant"], "Instrument", "Instrument variation"),
        (axes[1, 1], "forecast_horizon", ["10", "30", "60", "120", "240"], "Forecast horizon (s)", "Forecast horizon"),
    ]
    for ax, map_name, xlabels, xlabel, title in panels:
        selected = independent[independent["map"] == map_name]
        pivot = selected.pivot_table(
            index="level_name",
            columns="x_bin",
            values="mean_improvement_nm",
            aggfunc="mean",
        ).reindex(index=levels, columns=xlabels)
        matrix = pivot.to_numpy(dtype=float)
        image = ax.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-0.4,
            vmax=1.2,
        )
        for i in range(len(levels)):
            for j in range(len(xlabels)):
                value = matrix[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6)
                else:
                    ax.text(j, i, "gap", ha="center", va="center", fontsize=6, color="0.4")
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(len(levels)))
        ax.set_yticklabels(levels, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Mean improvement (nm)")
    fig.suptitle("Phase 3A.2 independent operating-regime maps (unsampled cells marked gap)", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_07_operating_regimes"))

    # Acceptance and risk-coverage.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels = ["F2 online", "F3 online"]
    width = 0.18
    for j, (column, label) in enumerate(
        (
            ("acceptance_fraction", "acceptance"),
            ("mean_error_accepted_nm", "accepted error"),
            ("mean_error_fallback_nm", "fallback error"),
            ("overall_mean_error_nm", "overall error"),
        )
    ):
        values = acceptance[column].to_numpy(dtype=float)
        axes[0].bar(
            np.arange(len(labels)) + (j - 1.5) * width,
            values,
            width=width,
            label=label,
        )
    axes[0].set_xticks(np.arange(len(labels)))
    axes[0].set_xticklabels(labels)
    axes[0].set_title("(a) A1 frozen rule acceptance and error")
    axes[0].set_ylabel("Fraction or RMSE (nm)")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)
    diagnostic_colors = {
        "conditional_se_a": "#1f77b4",
        "normalized_residual_rms": "#ff7f0e",
        "condition_number": "#2ca02c",
        "n_independent_contrasts": "#9467bd",
    }
    for diagnostic, color in diagnostic_colors.items():
        rows = risk[risk["diagnostic"] == diagnostic].sort_values("coverage")
        if rows.empty:
            continue
        axes[1].plot(
            rows["coverage"],
            rows["mean_improvement_accepted_nm"],
            marker="o",
            ms=3,
            label=diagnostic,
            color=color,
        )
    axes[1].axvline(0.3667, color="black", ls="--", lw=1.0)
    axes[1].text(0.37, 0.02, "A1 coverage", fontsize=7, rotation=90)
    axes[1].set_xlabel("Coverage (fraction accepted)")
    axes[1].set_ylabel("Mean accepted improvement (nm)")
    axes[1].set_title("(b) Risk-coverage by diagnostic")
    axes[1].legend(fontsize=6)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Phase 3A.2 adaptation acceptance and risk-coverage", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_08_acceptance_risk_coverage"))

    # Independent group-level paired improvements.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    primary = group_improvements[
        group_improvements["comparison"] == "primary_F2_vs_F0_stable_stronger_frame"
    ].sort_values("improvement_nm")
    axes[0].bar(
        np.arange(len(primary)),
        primary["improvement_nm"],
        color="#1f77b4",
    )
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Independent evaluation groups (sorted)")
    axes[0].set_ylabel("Improvement, F0 minus F2 (nm)")
    axes[0].set_title("(a) Primary F2 vs F0, stable stronger")
    axes[0].grid(axis="y", alpha=0.25)
    selected = group_improvements[
        group_improvements["comparison"].isin(
            [
                "secondary_F3_vs_F1_run_to_run_nominal_frame",
                "secondary_F3_vs_F1_slow_nominal_frame",
                "secondary_F3_vs_F1_abrupt_pre_nominal_frame",
            ]
        )
    ]
    names = [
        "secondary_F3_vs_F1_run_to_run_nominal_frame",
        "secondary_F3_vs_F1_slow_nominal_frame",
        "secondary_F3_vs_F1_abrupt_pre_nominal_frame",
    ]
    data = [
        selected[selected["comparison"] == name]["improvement_nm"].to_numpy(dtype=float)
        for name in names
    ]
    axes[1].boxplot(data, tick_labels=["run-to-run", "slow", "abrupt pre"])
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("Improvement, F1 minus F3 (nm)")
    axes[1].set_title("(b) Primary-prior online under observed change")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.2 independent group-level paired improvements", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_09_group_stability"))

    # Pixel-equivalent error and image-level prediction.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for comparison, label, color in (
        ("primary_F2_vs_F0_stable_stronger_frame", "frame 240", "#1f77b4"),
        ("primary_F2_vs_F0_stable_stronger_aux", "point 10", "#ff7f0e"),
    ):
        rows = group_improvements[group_improvements["comparison"] == comparison]
        means = []
        fovs = list(config.application.get("fovs_nm", [100.0, 250.0, 500.0, 1000.0]))
        for fov in fovs:
            pitch = float(fov) / float(config.application.get("image_scan_pixels", 192))
            means.append(float(rows["improvement_nm"].mean() / pitch))
        axes[0].plot(fovs, means, marker="o", label=label, color=color)
    axes[0].set_xlabel("Field of view (nm)")
    axes[0].set_ylabel("Mean improvement in pixel-equivalent units (px)")
    axes[0].set_title("(a) Pixel-equivalent lateral improvement")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    example_path = root / "results" / "phase3a2" / "application" / "image_example.npz"
    if example_path.exists():
        example = np.load(example_path, allow_pickle=True)
        true_image = example["true_image"]
        predicted = example["predicted_image"]
        image = axes[1].imshow(predicted - true_image, cmap="RdBu_r")
        axes[1].set_title("(b) Predicted minus true image (Z)")
        axes[1].set_xlabel("Pixel")
        axes[1].set_ylabel("Pixel")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04, label="nm")
    else:
        axes[1].text(0.5, 0.5, "image example unavailable", ha="center", va="center")
    fig.suptitle("Phase 3A.2 pixel-equivalent error and image-level prediction", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A2_10_pixel_equivalent_image"))

    # Matched and weak-mismatch safety controls.
    safety_names = [
        "safety_F2_vs_F0_nominal_frame_I0",
        "safety_F2_vs_F0_weak_frame_I0",
        "safety_F2_vs_M3_matched_frame",
        "safety_F2_vs_M3_weak_frame",
        "safety_F3_vs_F1_nominal_frame_all",
        "safety_F3_vs_F1_weak_frame_all",
        "safety_F3_vs_F1_matched_base_all",
        "safety_F1_vs_F0_matched_frame",
        "safety_F1_vs_F0_nominal_frame",
    ]
    labels = [
        "F2-F0 nominal I0",
        "F2-F0 weak I0",
        "F2-base matched",
        "F2-base weak",
        "F3-F1 nominal all",
        "F3-F1 weak all",
        "F3-base matched",
        "F1-F0 matched",
        "F1-F0 nominal",
    ]
    rows = comparisons[comparisons["comparison"].isin(safety_names)].set_index("comparison")
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    values = [float(rows.loc[name, "mean_improvement_nm"]) for name in safety_names]
    low = [float(rows.loc[name, "group_ci_low_nm"]) for name in safety_names]
    high = [float(rows.loc[name, "group_ci_high_nm"]) for name in safety_names]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=["#1f77b4" if value >= 0 else "#d62728" for value in values])
    ax.errorbar(
        values,
        y_pos,
        xerr=[np.asarray(values) - np.asarray(low), np.asarray(high) - np.asarray(values)],
        fmt="none",
        ecolor="black",
        capsize=2,
    )
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Mean paired improvement (nm)")
    ax.set_title("Phase 3A.2 matched and weak-mismatch safety controls")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A2_11_safety_controls"))

    # Final evidence-based method selection.
    questions = [
        "Offline calibration sufficient\nfor stable instruments",
        "Online adaptation under\nparameter change",
        "Measurement availability\nrequired",
        "Protection under matched/\nweak mismatch",
        "Meaningful at AFM\nimaging scales",
        "Further machine learning\njustified",
        "Proceed to separately authorized\nvalidation / scan correction",
    ]
    decisions = [
        "SUPPORTED",
        "CONDITIONAL",
        "CONDITIONAL",
        "CONDITIONAL",
        "INSUFFICIENT EVIDENCE",
        "NOT SUPPORTED",
        "CONDITIONAL",
    ]
    colors = {
        "SUPPORTED": "#2ca02c",
        "CONDITIONAL": "#ff7f0e",
        "NOT SUPPORTED": "#d62728",
        "INSUFFICIENT EVIDENCE": "#7f7f7f",
    }
    fig, ax = plt.subplots(figsize=(12.0, 4.2))
    ax.axis("off")
    table = ax.table(
        cellText=[[question, decision] for question, decision in zip(questions, decisions)],
        colLabels=["Decision question", "Evidence category"],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.6)
    for i, decision in enumerate(decisions, start=1):
        table[(i, 1)].set_facecolor(colors[decision])
        table[(i, 1)].set_text_props(color="white" if decision in {"SUPPORTED", "NOT SUPPORTED"} else "black")
    ax.set_title("Phase 3A.2 final evidence-based method selection", fontsize=11)
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A2_12_method_selection"))

    manifest = {
        "phase": "3A.2",
        "synthetic_only": True,
        "figures": outputs,
        "note": "All figures are development/replication evidence; the sealed protocols were not accessed.",
    }
    (figure_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
