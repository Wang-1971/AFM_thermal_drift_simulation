"""Publication-quality Phase 2 figures from persisted artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#555555",
    "black": "#000000",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, figure_dir: Path, stem: str, *, save_svg: bool = False) -> str:
    figure_dir.mkdir(parents=True, exist_ok=True)
    png = figure_dir / f"{stem}.png"
    fig.savefig(png, dpi=300)
    if save_svg:
        fig.savefig(figure_dir / f"{stem}.svg")
    plt.close(fig)
    return str(png)


def _fig1_architecture(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    fig, ax = plt.subplots(figsize=(12.0, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, color="#F4F4F4", edge="#444444", fontsize=8.4):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.1, edgecolor=edge, facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)

    def arrow(x0, y0, x1, y1, color="#444444"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=13,
                                     linewidth=1.2, color=color))

    # Top forward chain.
    box(0.02, 0.76, 0.20, 0.13, "Temperature program\n$u(t)=T_{stage}(t)-T_{amb}$")
    box(0.25, 0.76, 0.25, 0.13, "Six-state thermal model\n$\\dot{x}=A(p)x+G(p)u$\n4 holders + frame + scanner")
    box(0.53, 0.76, 0.20, 0.13, "Thermal features\n$\\theta=Mx$", "#E8F3E8")
    box(0.76, 0.76, 0.22, 0.13, "Thermo-mechanical drift\n$d=B\\theta$ or\n$\\delta d=B[\\theta-\\theta_{ref}]$", "#E8F0FA")

    # Observation layer.
    box(0.20, 0.55, 0.25, 0.13, "Temperature observation\n$y_T=T_{amb}+C_Tx+b_T+\\varepsilon_T$", "#FCE9E0", fontsize=7.9)
    box(0.52, 0.55, 0.25, 0.13, "Drift observation\n$y_d=S_dB\\theta+b_d+\\varepsilon_d$", "#FCE9E0", fontsize=7.9)
    box(0.79, 0.53, 0.18, 0.14, "Raster sampling\nand AFM height map", "#FFF2CC")

    # Bottom reasoning layer.
    box(0.02, 0.24, 0.25, 0.16, "Unknown physical parameters\nthermal $p$ (time constants, gains)\n$B$, sensor biases", "#F4EAF7", fontsize=7.8)
    box(0.40, 0.24, 0.29, 0.16, "Calibration and identifiability\nweighted least squares, regularization\nFisher information, profile likelihood", "#E2F0D9", fontsize=7.8)
    box(0.74, 0.24, 0.23, 0.16, "Independent validation\nheld-out protocols\npredicted AFM images", "#E2EFF5", fontsize=7.8)
    box(0.40, 0.04, 0.29, 0.13, "Uncertainty propagation\nMonte Carlo, block bootstrap,\ninitial state, model form", "#FDE9D9", fontsize=7.8)

    # Forward arrows.
    for x0, x1 in ((0.22, 0.25), (0.50, 0.53), (0.73, 0.76)):
        arrow(x0, 0.825, x1, 0.825)
    # Model/observation arrows.
    arrow(0.34, 0.76, 0.32, 0.68)
    arrow(0.87, 0.76, 0.65, 0.68)
    arrow(0.92, 0.76, 0.90, 0.67)
    # Observation-to-calibration and parameter-to-calibration arrows.
    arrow(0.32, 0.55, 0.45, 0.40)
    arrow(0.64, 0.55, 0.58, 0.40)
    arrow(0.27, 0.32, 0.40, 0.32)
    # Calibration to validation and uncertainty.
    arrow(0.69, 0.32, 0.74, 0.32)
    arrow(0.55, 0.24, 0.55, 0.17)
    ax.text(0.02, 0.975, "Phase 2 inverse-modeling architecture", fontsize=13, weight="bold")
    ax.text(
        0.02,
        0.94,
        "Identifiable parameters, observations, validation and uncertainty are separate; hidden ground truth is used for evaluation only.",
        fontsize=8.2,
        color="#444444",
    )
    ax.text(
        0.02, 0.91,
        "Known input: stage temperature. Unknown parameters: thermal time constants/taus, thermo-mechanical coupling B, sensor biases.",
        fontsize=7.4, color="#555555",
    )
    return _save(fig, figure_dir, "figP2_01_inverse_modeling_architecture", save_svg=save_svg)


def _fig2_protocols(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    protocol_dir = results_dir / "synthetic_benchmark" / "protocols"
    splits = _read_json(results_dir / "synthetic_benchmark" / "splits.json")
    assignment = {}
    for split_key, label in (
        ("calibration_protocols", "calibration"),
        ("validation_protocols", "validation"),
        ("test_protocols", "test"),
    ):
        for name in splits.get(split_key, []):
            assignment[name] = label
    names = [f"P{i}" for i in range(1, 7)]
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 7.2), sharex=False)
    colors = {"calibration": COLORS["blue"], "validation": COLORS["green"], "test": COLORS["orange"]}
    for ax, name in zip(axes.ravel(), names):
        frame = pd.read_csv(protocol_dir / f"{name}_temperature_program.csv")
        split = assignment.get(name, "unassigned")
        ax.plot(frame["time_s"], frame["stage_temperature_C"], color=colors.get(split, COLORS["grey"]), lw=1.6)
        ax.axhline(25.0, color="#999999", lw=0.7, ls=":")
        ax.set_title(f"{name} — {split} (peak {frame['stage_temperature_C'].max():.1f}°C)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Stage temperature (°C)")
        ax.set_ylim(23, 53)
    fig.suptitle("Phase 2 synthetic calibration protocols and run-level data splits", fontsize=12, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, figure_dir, "figP2_02_synthetic_calibration_protocols", save_svg=save_svg)


def _fig3_thermal_parameters(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    truth = _read_json(results_dir / "synthetic_benchmark" / "ground_truth_instruments.json")["I0"]["thermal"]
    estimated = _read_json(results_dir / "calibration" / "joint_varpro.json")
    import yaml

    nominal = yaml.safe_load((results_dir / "config_snapshots" / "instrument.yaml").read_text(encoding="utf-8"))["thermal"]
    labels = ["holder 1", "holder 2", "holder 3", "holder 4", "frame", "scanner"]
    gt = list(truth["tau_holder_s"]) + [truth["tau_frame_s"], truth["tau_scanner_s"]]
    init = list(nominal["tau_holder_s"]) + [nominal["tau_frame_s"], nominal["tau_scanner_s"]]
    est = list(estimated["tau_hat_s"]) + [estimated["tau_frame_hat_s"], estimated["tau_scanner_hat_s"]]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(y + 0.22, gt, height=0.2, color=COLORS["blue"], label="ground truth")
    ax.barh(y, init, height=0.2, color=COLORS["grey"], alpha=0.55, label="initial nominal")
    ax.barh(y - 0.22, est, height=0.2, color=COLORS["orange"], label="M3 estimate")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Effective thermal time constant (s, log scale)")
    ax.set_title("Thermal time-constant recovery for synthetic instrument I0")
    ax.axhline(3.5, color="#888888", lw=0.8, ls="--")
    ax.text(0.01, 0.96, "hidden states (M3: estimated from drift + temperature)", transform=ax.transAxes, va="top", fontsize=8)
    ax.text(0.01, 0.18, "holder states", transform=ax.transAxes, va="bottom", fontsize=8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, figure_dir, "figP2_03_thermal_parameter_recovery", save_svg=save_svg)


def _fig4_temperature_fit(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    data = np.load(results_dir / "calibration" / "m3_temperature_fit_P1.npz")
    t = data["time_s"]
    obs = data["observed_C"]
    pred = data["predicted_C"]
    sensors = data["sensor_indices"]
    idx = 0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(t, obs[:, idx], color=COLORS["grey"], lw=0.8, alpha=0.65, label="noisy measurement")
    ax1.plot(t, pred[:, idx], color=COLORS["orange"], lw=1.5, label="M3 calibrated prediction")
    ax1.set_ylabel(f"Sensor {int(sensors[idx]) + 1} temperature (°C)")
    ax1.set_title("Temperature fit on calibration protocol P1")
    ax1.legend()
    ax2.axhline(0.0, color="#777777", lw=0.7)
    ax2.plot(t, obs[:, idx] - pred[:, idx], color=COLORS["blue"], lw=0.7)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Residual (°C)")
    ax2.set_title("Measurement minus prediction")
    fig.tight_layout()
    return _save(fig, figure_dir, "figP2_04_temperature_fitting", save_svg=save_svg)


def _fig5_coupling(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    data = np.load(results_dir / "calibration" / "coupling_estimate.npz")
    truth = data["coupling_ground_truth"]
    estimate = data["coupling_nm_per_K"]
    xy = _read_json(results_dir / "calibration" / "coupling_xy_only.json")["estimate"]["coupling_nm_per_K"]
    xy = np.asarray(xy, dtype=float)
    features = ["holder mean", "EW diff", "NS diff", "frame", "scanner"]
    axes = ["X", "Y", "Z"]
    vmax = float(np.nanmax(np.abs(np.concatenate([truth.ravel(), estimate.ravel(), xy.ravel()]))))
    vmax = vmax if vmax > 0 else 1.0
    fig, panels = plt.subplots(1, 3, figsize=(14.0, 4.3), constrained_layout=True)
    images = []
    for ax, matrix, title in zip(
        panels,
        [truth, estimate, xy],
        ["Ground truth", "WLS estimate (all axes)", "XY-only estimate"],
    ):
        masked = np.ma.masked_invalid(matrix)
        image = ax.imshow(masked, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        images.append(image)
        ax.set_xticks(range(5))
        ax.set_xticklabels(features, rotation=35, ha="right")
        ax.set_yticks(range(3))
        ax.set_yticklabels(axes)
        ax.set_title(title)
        for row in range(3):
            for column in range(5):
                if np.isfinite(matrix[row, column]):
                    ax.text(column, row, f"{matrix[row, column]:.1f}", ha="center", va="center", fontsize=7.5)
                else:
                    ax.text(column, row, "n/a", ha="center", va="center", fontsize=8, color="#222222")
    fig.colorbar(images[1], ax=list(panels), label="Effective coupling (nm/K)", shrink=0.9)
    fig.suptitle("Thermo-mechanical coupling recovery (anisotropic axes and unobserved Z marked explicitly)", fontsize=11.5, weight="bold")
    return _save(fig, figure_dir, "figP2_05_thermomechanical_coupling_recovery", save_svg=save_svg)


def _fig6_drift_fit(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    pred = np.load(results_dir / "validation" / "model_predictions.npz")
    obs = np.load(results_dir / "validation" / "observed_P5.npz")
    t_obs = obs["drift_time_s"]
    observed = obs["drift_observed_nm"]
    time = pred["P5_M3_joint_identifiable_time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 8.0), sharex=True)
    for i, (ax, axis) in enumerate(zip(axes, ["X", "Y", "Z"])):
        ax.plot(t_obs, observed[:, i], ".", color="#8A8A8A", ms=2.2, alpha=0.45, label="noisy observation")
        ax.plot(time, pred["P5_M0_uncalibrated_drift_nm"][:, i], color=COLORS["blue"], lw=1.0, label="M0 uncalibrated")
        ax.plot(time, pred["P5_M3_joint_identifiable_drift_nm"][:, i], color=COLORS["orange"], lw=1.2, label="M3 calibrated")
        ax.set_ylabel(f"{axis} drift (nm)")
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(loc="upper right", ncol=3)
    axes[0].set_title("Held-out protocol P5: observed XYZ drift and predictions")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return _save(fig, figure_dir, "figP2_06_xyz_drift_fitting", save_svg=save_svg)


def _fig7_identifiability(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    practical = _read_json(results_dir / "identifiability" / "practical_identifiability.json")
    structural = _read_json(results_dir / "identifiability" / "structural_report.json")["joint"]
    grouped = pd.read_csv(results_dir / "identifiability" / "grouped_sensitivity_matrix.csv")
    parameter_names = list(practical["parameter_names"])
    group_order = list(dict.fromkeys(grouped["output_group"]))
    parameter_order = list(dict.fromkeys(grouped["parameter"]))
    matrix = np.full((len(group_order), len(parameter_names)), np.nan)
    for _, row in grouped.iterrows():
        if row["parameter"] in parameter_names:
            matrix[group_order.index(row["output_group"]), parameter_names.index(row["parameter"])] = row["rms_normalized_sensitivity"]
    fig = plt.figure(figsize=(14.0, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.38, wspace=0.32)
    ax0 = fig.add_subplot(gs[0, 0])
    positive = matrix[np.isfinite(matrix) & (matrix > 0)
    ]
    image = ax0.imshow(
        np.ma.masked_where(~(matrix > 0), matrix),
        aspect="auto",
        cmap="viridis",
        norm=LogNorm(
            vmin=max(float(positive.min()) if positive.size else 1.0e-3, 1.0e-3),
            vmax=float(positive.max()) if positive.size else 1.0,
        ),
    )
    ax0.set_xticks(range(len(parameter_names)))
    ax0.set_xticklabels(parameter_names, rotation=70, ha="right", fontsize=6.2)
    ax0.set_yticks(range(len(group_order)))
    ax0.set_yticklabels(group_order)
    ax0.set_title("Grouped RMS normalized sensitivity (log colour scale)")
    fig.colorbar(image, ax=ax0, fraction=0.046, pad=0.03, label="RMS sensitivity (sigma-normalized, log scale)")
    ax1 = fig.add_subplot(gs[0, 1])
    structural_s = np.asarray(structural["singular_values"]) / structural["singular_values"][0]
    practical_s = np.asarray(practical["singular_values"]) / practical["singular_values"][0]
    ax1.semilogy(np.arange(1, structural_s.size + 1), structural_s, "o-", ms=3, color=COLORS["purple"], label="structural full model")
    ax1.semilogy(np.arange(1, practical_s.size + 1), practical_s, "s-", ms=3, color=COLORS["blue"], label="identifiable practical model")
    ax1.axhline(10.0 ** (-10), color="#999999", ls=":", lw=0.8)
    ax1.set_xlabel("Singular-value index")
    ax1.set_ylabel("Normalized singular value")
    ax1.set_title("Sensitivity spectra")
    ax1.legend(fontsize=7)
    ax2 = fig.add_subplot(gs[1, :])
    correlations = np.asarray(practical["parameter_correlations"], dtype=float)
    image2 = ax2.imshow(np.clip(correlations, -1, 1), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(parameter_names)))
    ax2.set_xticklabels(parameter_names, rotation=70, ha="right", fontsize=6.3)
    ax2.set_yticks(range(len(parameter_names)))
    ax2.set_yticklabels(parameter_names, fontsize=6.3)
    ax2.set_title("Local parameter correlation matrix at the M3 estimate")
    fig.colorbar(image2, ax=ax2, fraction=0.025, pad=0.02, label="Correlation")
    fig.suptitle("Phase 2 local identifiability diagnostics (local Fisher information, not a global proof)", fontsize=12, weight="bold", y=0.995)
    return _save(fig, figure_dir, "figP2_07_parameter_identifiability", save_svg=save_svg)


def _fig8_observability(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    named = _read_json(results_dir / "observability" / "named_configurations.json")
    labels = list(named)
    ranks = [named[key]["rank"] for key in labels]
    short = ["1 sensor", "2 sensors", "3 sensors", "4 sensors", "4 + XY", "4 + XYZ"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax1.bar(range(len(labels)), ranks, color=[COLORS["grey"]] * 4 + [COLORS["blue"]] * 2)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(short, rotation=20, ha="right")
    ax1.set_ylim(0, 6.6)
    ax1.set_ylabel("Observable state dimension (rank)")
    ax1.set_title("Observability rank by measurement configuration")
    for index, rank in enumerate(ranks):
        ax1.text(index, rank + 0.08, str(rank), ha="center", fontsize=8)
    for key, label, color in (
        ("4_holder_sensors", "4 temperature sensors", COLORS["grey"]),
        ("4_holder_sensors_plus_XY", "4 sensors + XY drift", COLORS["blue"]),
        ("4_holder_sensors_plus_XYZ", "4 sensors + XYZ drift", COLORS["green"]),
    ):
        eigenvalues = np.asarray(named[key]["gramian_eigenvalues"])
        positive = np.maximum(eigenvalues, 1.0e-30)
        ax2.semilogy(np.arange(1, positive.size + 1), positive, "o-", label=label, color=color, ms=4)
    ax2.set_xlabel("Gramian eigenvalue index")
    ax2.set_ylabel("Scaled finite-horizon Gramian eigenvalue")
    ax2.set_title("Observability spectra (state- and noise-scaled)")
    ax2.legend()
    fig.suptitle("Hidden thermal states: holder-only observations do not resolve them; drift adds a direct output but not a guarantee of practical precision", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, figure_dir, "figP2_08_hidden_state_observability", save_svg=save_svg)


def _fig9_sensor_subsets(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    spectral = pd.read_csv(results_dir / "observability" / "all_sensor_subsets_spectral.csv")
    practical = _read_json(results_dir / "observability" / "sensor_subset_practical_analysis.json")["rows"]
    practical = sorted(
        practical,
        key=lambda row: (len(row["sensor_indices"]), tuple(row["sensor_indices"])),
    )
    subset_labels = ["".join(str(i + 1) for i in row["sensor_indices"]) for row in practical]
    temp_rank = []
    full_rank = []
    for row in practical:
        sensors = tuple(row["sensor_indices"])
        temp = spectral[
            (spectral["label"].str.startswith("sensors_"))
            & (spectral["label"].str.endswith("_temperature_only"))
            & (spectral["sensor_indices"].astype(str) == str(list(sensors)))
        ]
        full = spectral[
            (spectral["label"].str.startswith("sensors_"))
            & (spectral["label"].str.endswith("_with_XYZ_drift"))
            & (spectral["sensor_indices"].astype(str) == str(list(sensors)))
        ]
        temp_rank.append(int(temp["rank"].iloc[0]) if len(temp) else np.nan)
        full_rank.append(int(full["rank"].iloc[0]) if len(full) else np.nan)
    rmse = [row["heldout_lateral_rmse_nm"] for row in practical]
    x = np.arange(len(subset_labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    ax1.bar(x - 0.18, temp_rank, width=0.36, color=COLORS["grey"], label="temperature only")
    ax1.bar(x + 0.18, full_rank, width=0.36, color=COLORS["blue"], label="temperature + XYZ drift")
    ax1.set_xticks(x)
    ax1.set_xticklabels(subset_labels, rotation=45)
    ax1.set_xlabel("Holder-sensor subset")
    ax1.set_ylabel("Observable state dimension")
    ax1.set_title("Observability across all 15 nonempty subsets")
    ax1.legend()
    ax2.bar(x, rmse, color=COLORS["orange"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(subset_labels, rotation=45)
    ax2.set_xlabel("Holder-sensor subset")
    ax2.set_ylabel("Held-out lateral drift RMSE (nm)")
    ax2.set_title("Practical held-out drift accuracy")
    fig.suptitle("Sensor-subset analysis: drift can appear well predicted through effective coupling even when unobserved thermal states remain wrong", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, figure_dir, "figP2_09_sensor_subset_analysis", save_svg=save_svg)


def _fig10_uncertainty(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    data = np.load(results_dir / "uncertainty" / "uncertainty_arrays.npz")
    t = data["time_s"]
    temp_samples = data["temperature_samples_C"]
    temp_median = np.median(temp_samples, axis=0)
    temp_low = np.percentile(temp_samples, 2.5, axis=0)
    temp_high = np.percentile(temp_samples, 97.5, axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), sharex=True)
    thermal_indices = (0, 4, 5)
    thermal_labels = ("holder 1 temperature", "frame temperature", "scanner temperature")
    for ax, index, label in zip(axes[0], thermal_indices, thermal_labels):
        ax.fill_between(t, temp_low[:, index], temp_high[:, index], color=COLORS["sky"], alpha=0.35, label="approx. 95% parameter interval")
        ax.plot(t, temp_median[:, index], color=COLORS["blue"], lw=1.2)
        ax.set_title(label)
        ax.set_ylabel("Temperature (°C)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    for i, axis in enumerate(["X", "Y", "Z"]):
        ax = axes[1, i]
        drift_low = data["drift_parameter_lower_nm"][:, i]
        drift_high = data["drift_parameter_upper_nm"][:, i]
        pred_low = data["drift_prediction_lower_nm"][:, i]
        pred_high = data["drift_prediction_upper_nm"][:, i]
        median = data["drift_parameter_median_nm"][:, i]
        ax.fill_between(t, pred_low, pred_high, color="#F4C2A1", alpha=0.35, label="prediction interval")
        ax.fill_between(t, drift_low, drift_high, color=COLORS["sky"], alpha=0.45, label="parameter interval")
        ax.plot(t, median, color=COLORS["orange"], lw=1.2)
        ax.set_title(f"{axis} drift")
        ax.set_ylabel("Displacement (nm)")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
    axes[1, 0].legend(fontsize=7)
    fig.suptitle(
        "Parameter-induced uncertainty propagation on held-out protocol P5 (local Gaussian approximation; measurement-noise prediction intervals shown)",
        fontsize=9.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, figure_dir, "figP2_10_uncertainty_propagation", save_svg=save_svg)


def _fig11_validation(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    pred = np.load(results_dir / "validation" / "model_predictions.npz")
    truth = np.load(
        results_dir
        / "synthetic_benchmark"
        / "ground_truth"
        / "matched"
        / "I0"
        / "P5__nominal.npz"
    )
    time = truth["time_s"]
    truth_drift = truth["drift_nm"]
    model_names = [
        ("M0_uncalibrated", "M0 uncalibrated", COLORS["black"]),
        ("M1_holder_thermal", "M1 holder thermal", COLORS["grey"]),
        ("M2_calibrated_coupling", "M2 coupling", COLORS["green"]),
        ("M3_joint_identifiable", "M3 joint identifiable", COLORS["orange"]),
        ("M4_bidirectional_network", "M4 reciprocal network", COLORS["purple"]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 8.2), sharex=True)
    for i, (ax, axis) in enumerate(zip(axes, ["X", "Y", "Z"])):
        ax.plot(time, truth_drift[:, i], color=COLORS["blue"], lw=2.0, label="ground truth (unseen P5)")
        for key, label, color in model_names:
            drift = pred[f"P5_{key}_drift_nm"]
            ax.plot(time, drift[:, i], color=color, lw=0.9, alpha=0.9, label=label)
        ax.set_ylabel(f"{axis} drift (nm)")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=3, fontsize=6.8, loc="upper right")
    axes[0].set_title("Held-out protocol P5: calibrated models versus independent synthetic truth")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return _save(fig, figure_dir, "figP2_11_heldout_protocol_validation", save_svg=save_svg)


def _fig12_images(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    data = np.load(results_dir / "validation" / "images.npz")
    reference = data["P5_reference_image_nm"]
    truth = data["P5_ground_truth_image_nm"]
    m0 = data["P5_M0_uncalibrated_image_nm"]
    m3 = data["P5_M3_joint_identifiable_image_nm"]
    residual = m3 - truth
    vmin = float(np.nanmin([reference, truth, m0, m3]))
    vmax = float(np.nanmax([reference, truth, m0, m3]))
    vlim = max(abs(vmin), abs(vmax))
    fig, axes = plt.subplots(1, 5, figsize=(17.0, 4.0), constrained_layout=True)
    for ax, image, title in zip(
        axes[:4],
        [reference, truth, m0, m3],
        ["Undistorted reference", "Ground-truth distorted", "M0 uncalibrated prediction", "M3 calibrated prediction (not corrected)"],
    ):
        image_obj = ax.imshow(image, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image_obj, ax=list(axes[:4]), fraction=0.025, pad=0.01, label="Height (nm)")
    residual_limit = float(np.nanpercentile(np.abs(residual), 99.5))
    residual_limit = max(residual_limit, 1.0e-6)
    residual_obj = axes[4].imshow(residual, origin="lower", cmap="coolwarm", vmin=-residual_limit, vmax=residual_limit, aspect="equal")
    axes[4].set_title("M3 prediction residual (M3 − truth)", fontsize=8.5)
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    fig.colorbar(residual_obj, ax=axes[4], fraction=0.045, pad=0.04, label="Residual (nm)")
    fig.suptitle("AFM height-map prediction on held-out protocol P5 (predicted images; no image correction is performed)", fontsize=10.5)
    return _save(fig, figure_dir, "figP2_12_afm_image_prediction", save_svg=save_svg)


def _fig13_mismatch(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    frame = pd.read_csv(results_dir / "validation" / "model_mismatch_robustness.csv")
    labels = [
        label.replace("mismatch_", "").replace("_", " ") if label != "matched" else "matched"
        for label in frame["category"]
    ]
    drift_combined = np.sqrt(
        frame["test_drift_rmse_x_nm"] ** 2
        + frame["test_drift_rmse_y_nm"] ** 2
        + frame["test_drift_rmse_z_nm"] ** 2
    )
    image_rmse = frame["test_image_rmse_vs_ground_truth_nm"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    x = np.arange(len(labels))
    ax1.bar(x, drift_combined, color=[COLORS["blue"]] + [COLORS["orange"]] * (len(labels) - 1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Held-out combined drift error (nm)")
    ax1.set_title("Drift prediction under model mismatch")
    ax2.bar(x, image_rmse, color=[COLORS["blue"]] + [COLORS["orange"]] * (len(labels) - 1))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_ylabel("Held-out image RMSE vs ground truth (nm)")
    ax2.set_title("Image prediction under model mismatch")
    fig.suptitle("Robustness to separately configured physical model-mismatch mechanisms", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, figure_dir, "figP2_13_model_mismatch_robustness", save_svg=save_svg)


def _fig14_design(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    frame = pd.read_csv(results_dir / "experimental_design" / "design_protocol_scores.csv")
    protocols = frame["protocol"].astype(str).tolist()
    x = np.arange(len(protocols))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    bars = ax1.bar(x, frame["expected_drift_prediction_rms_std_nm"], color=COLORS["blue"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(protocols)
    ax1.set_ylabel("Expected drift prediction RMS std (nm)")
    ax1.set_title("Expected held-out drift uncertainty")
    for bar, value in zip(bars, frame["expected_drift_prediction_rms_std_nm"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax2.plot(x, frame["min_informative_singular_value"], "o-", color=COLORS["orange"], lw=1.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(protocols)
    ax2.set_ylabel("Minimum informative singular value")
    ax2.set_title("Smallest retained information singular value")
    ax2.grid(alpha=0.2)
    fig.suptitle("Experimental design: protocol-level information content (rank-aware FIM on the identifiable subspace)", fontsize=10.5, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, figure_dir, "figP2_14_experimental_design", save_svg=save_svg)


def _fig_data_interface(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    """Synthetic-only diagnostic plot of raw and aligned experimental-interface data."""
    from .experimental_data import (
        ExperimentalDataConfig,
        ExperimentalTrajectory,
        align_experimental_trajectory,
    )

    observation_path = (
        results_dir
        / "synthetic_benchmark"
        / "observations"
        / "matched"
        / "I0"
        / "P1__nominal.npz"
    )
    with np.load(observation_path) as data:
        time_s = data["time_s"]
        sensors = data["sensor_values_C"]
        sensor_sigma = data["sensor_sigma_C"]
        sensor_mask = data["sensor_mask"]
        drift = data["drift_values_nm"]
        drift_sigma = data["drift_sigma_nm"]
        drift_mask = data["drift_mask"]
        ambient = float(data["ambient_temperature_C"])
    protocol = pd.read_csv(
        results_dir / "synthetic_benchmark" / "protocols" / "P1_temperature_program.csv"
    )
    stage = np.interp(time_s, protocol["time_s"], protocol["stage_temperature_C"])
    config = ExperimentalDataConfig(drift_reference_time_s=0.0)
    trajectory = ExperimentalTrajectory(
        experiment_id="synthetic_interface_diagnostic",
        time_s=time_s,
        stage_temperature_C=stage,
        sensor_temperatures_C=sensors,
        drift_nm=drift,
        sensor_uncertainty_C=sensor_sigma,
        drift_uncertainty_nm=drift_sigma,
        frame_index=None,
        frame_start_time_s=None,
        frame_end_time_s=None,
        frame_rate_Hz=None,
        pixel_size_nm=None,
        scan_direction=None,
        ambient_temperature_C=ambient,
        drift_reference_time_s=0.0,
        reference_aligned=False,
        config=config,
        metadata={"is_synthetic": True},
    )
    aligned = align_experimental_trajectory(
        trajectory,
        np.arange(0.0, time_s[-1] + 1.0e-9, 2.0),
        max_gap_s=4.0,
    )
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.2), sharex=True)
    axes[0].plot(time_s, sensors[:, 0], ".", ms=2.0, color="#8A8A8A", alpha=0.45, label="raw (1 s)")
    axes[0].plot(aligned.time_s, aligned.sensor_temperatures_C[:, 0], color=COLORS["blue"], lw=1.0, label="aligned (2 s grid)")
    axes[0].set_ylabel("Sensor 1 (°C)")
    axes[0].legend()
    axes[1].plot(time_s, drift[:, 0], ".", ms=2.0, color="#8A8A8A", alpha=0.45, label="raw (1 s)")
    axes[1].plot(aligned.time_s, aligned.drift_nm[:, 0], color=COLORS["orange"], lw=1.0, label="aligned (2 s grid)")
    axes[1].set_ylabel("X drift (nm)")
    axes[2].plot(time_s, drift[:, 2], ".", ms=2.0, color="#8A8A8A", alpha=0.45, label="raw (1 s)")
    axes[2].plot(aligned.time_s, aligned.drift_nm[:, 2], color=COLORS["green"], lw=1.0, label="aligned (2 s grid)")
    axes[2].set_ylabel("Z drift (nm)")
    axes[2].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Experimental data interface diagnostic (synthetic Mode A example; no experimental data)",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, figure_dir, "figP2_S2_experimental_data_interface_diagnostics", save_svg=save_svg)


def _fig_profile(figure_dir: Path, results_dir: Path, save_svg: bool) -> str:
    profiles = _read_json(results_dir / "identifiability" / "profile_likelihoods.json")
    if not profiles:
        raise ValueError("No profile-likelihood results are available")
    fig, axes = plt.subplots(1, len(profiles), figsize=(6.4 * len(profiles), 4.2), squeeze=False)
    threshold = 3.841458820694124
    for ax, (name, profile) in zip(axes[0], profiles.items()):
        records = profile["records"]
        x = np.asarray([record["value"] for record in records], dtype=float)
        y = np.asarray([record["delta_chi2"] for record in records], dtype=float)
        ax.plot(x, y, "o-", color=COLORS["blue"])
        ax.axhline(threshold, color=COLORS["orange"], ls="--", label="95% threshold (1 dof)")
        if "tau" in name:
            xlabel = name.replace("log_tau_holder_", "holder ") + " time constant (s)"
        else:
            xlabel = name.replace("_", " ") + " (nm/K)"
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Delta chi-squared")
        ax.set_title("Profile likelihood")
        ax.legend(fontsize=7)
    fig.suptitle("Profile likelihoods for selected thermal and coupling parameters", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, figure_dir, "figP2_S1_profile_likelihoods", save_svg=save_svg)


def plot_all_phase2_figures(
    *,
    project_root: str | Path,
    results_dir: str | Path,
    save_svg: bool = False,
) -> dict[str, str]:
    """Generate all required P2 figures from persisted Phase 2 artifacts."""
    results = Path(results_dir)
    figure_dir = results / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    paths["P2-1"] = _fig1_architecture(figure_dir, results, save_svg)
    paths["P2-2"] = _fig2_protocols(figure_dir, results, save_svg)
    paths["P2-3"] = _fig3_thermal_parameters(figure_dir, results, save_svg)
    paths["P2-4"] = _fig4_temperature_fit(figure_dir, results, save_svg)
    paths["P2-5"] = _fig5_coupling(figure_dir, results, save_svg)
    paths["P2-6"] = _fig6_drift_fit(figure_dir, results, save_svg)
    paths["P2-7"] = _fig7_identifiability(figure_dir, results, save_svg)
    paths["P2-8"] = _fig8_observability(figure_dir, results, save_svg)
    paths["P2-9"] = _fig9_sensor_subsets(figure_dir, results, save_svg)
    paths["P2-10"] = _fig10_uncertainty(figure_dir, results, save_svg)
    paths["P2-11"] = _fig11_validation(figure_dir, results, save_svg)
    paths["P2-12"] = _fig12_images(figure_dir, results, save_svg)
    paths["P2-13"] = _fig13_mismatch(figure_dir, results, save_svg)
    paths["P2-14"] = _fig14_design(figure_dir, results, save_svg)
    try:
        paths["P2-S1"] = _fig_profile(figure_dir, results, save_svg)
    except Exception:
        # Profile figure is supplementary; the required 14 figures remain.
        pass
    try:
        paths["P2-S2"] = _fig_data_interface(figure_dir, results, save_svg)
    except Exception:
        # Supplementary interface diagnostic; the required 14 figures remain.
        pass
    manifest = {"figures": paths, "dpi": 300, "svg": bool(save_svg)}
    (figure_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return paths


__all__ = ["plot_all_phase2_figures"]
