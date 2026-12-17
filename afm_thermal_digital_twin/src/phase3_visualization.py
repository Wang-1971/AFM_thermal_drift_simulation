"""English-labelled Phase 3A figures and a representative image diagnostic.

All figures are synthetic diagnostics.  The predicted images are model
predictions, never corrected or restored images.  The final confirmation
protocols are not used here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .phase3_forecast import physical_increment
from .raster_scan import simulate_raster_scan


def _save(fig: plt.Figure, path_png: Path, path_svg: Path) -> None:
    fig.savefig(path_png, dpi=170, bbox_inches="tight")
    fig.savefig(path_svg, bbox_inches="tight")
    plt.close(fig)


def _hashes(files: list[Path]) -> dict[str, str]:
    import hashlib

    out: dict[str, str] = {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out[path.name] = digest
    return out


def _prediction_rows(
    predictions: pd.DataFrame,
    *,
    scenario: str,
    group_id: str,
    track: str,
    model: str,
    observer: bool,
    member: str | None = None,
    strength: str | None = None,
) -> pd.DataFrame:
    selected = predictions[
        (predictions["scenario"] == scenario)
        & (predictions["group_id"] == group_id)
        & (predictions["track"] == track)
        & (predictions["model_name"] == model)
        & (predictions["observer"] == bool(observer))
    ]
    if member is not None:
        selected = selected[selected["member"] == member]
    if strength is not None:
        selected = selected[selected["strength_name"] == strength]
    return selected.sort_values("horizon_s")


def make_phase3a_figures(
    results_dir: str | Path,
    project_root: str | Path,
    *,
    runner: Any | None = None,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    figure_dir = results_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(results_dir / "run_predictions.csv")
    metrics = pd.read_csv(results_dir / "run_metrics.csv")
    paired = json.loads((results_dir / "paired_analysis.json").read_text(encoding="utf-8"))
    coverage = json.loads(
        (results_dir / "audit" / "phase2_coverage_audit.json").read_text(encoding="utf-8")
    )
    outputs: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # 1. Paired hidden-frame example and shared-prediction bound
    # ------------------------------------------------------------------
    paired_group = predictions[
        predictions["scenario"] == "paired_hidden_nominal"
    ]["group_id"].iloc[0]
    horizons = np.sort(predictions["horizon_s"].unique())
    s = np.linspace(0.0, 240.0, 241)
    tau = 420.0
    amp = 0.1
    b_xf = -13.0
    frame_dev = amp * np.exp(-s / tau)
    sep_x = 2.0 * abs(b_xf) * amp * (1.0 - np.exp(-s / tau))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.7))
    axes[0, 0].plot(s, frame_dev, color="#1f77b4", lw=2.0)
    axes[0, 0].plot(s, -frame_dev, color="#d62728", lw=2.0)
    axes[0, 0].set_xlabel("Time after decision origin s (s)")
    axes[0, 0].set_ylabel("Hidden frame deviation (K)")
    axes[0, 0].set_title("(a) Opposite hidden-frame perturbations")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 1].plot(s, sep_x, color="black", lw=2.0, label="Analytical X separation")
    observed_sep = []
    for h in horizons:
        rows = _prediction_rows(
            predictions,
            scenario="paired_hidden_nominal",
            group_id=paired_group,
            track="U",
            model="NominalControl",
            observer=False,
        )
        rows = rows[rows["horizon_s"] == h]
        if len(rows) == 2:
            observed_sep.append(abs(rows["true_x_nm"].iloc[0] - rows["true_x_nm"].iloc[1]))
    axes[0, 1].scatter(
        horizons,
        observed_sep,
        color="#d62728",
        zorder=3,
        label="Synthesized truth at scored horizons",
    )
    axes[0, 1].axhline(
        paired["nominal_control"]["theoretical_half_separation_nm"],
        color="grey",
        ls=":",
        lw=1.3,
        label="Half-separation bound",
    )
    axes[0, 1].set_xlabel("Horizon h (s)")
    axes[0, 1].set_ylabel("Absolute X-increment separation (nm)")
    axes[0, 1].set_title("(b) Paired analytical bound at h = 240 s")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)
    shared = _prediction_rows(
        predictions,
        scenario="paired_hidden_nominal",
        group_id=paired_group,
        track="U",
        model="NominalControl",
        observer=False,
    )
    for member, color in (("plus", "#d62728"), ("minus", "#1f77b4")):
        subset = shared[shared["member"] == member]
        axes[1, 0].plot(
            subset["horizon_s"],
            subset["true_x_nm"],
            color=color,
            ls="--",
            marker="o",
            label=f"truth {member}",
        )
    pred_plus = shared[shared["member"] == "plus"]
    axes[1, 0].plot(
        pred_plus["horizon_s"],
        pred_plus["pred_x_nm"],
        color="black",
        lw=1.6,
        marker="s",
        label="shared holder-only prediction",
    )
    axes[1, 0].set_xlabel("Horizon h (s)")
    axes[1, 0].set_ylabel("X increment from t0 (nm)")
    axes[1, 0].set_title("(c) Shared forecast cannot distinguish pair members")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)
    for member, color in (("plus", "#d62728"), ("minus", "#1f77b4")):
        dense = _prediction_rows(
            predictions,
            scenario="paired_hidden_nominal",
            group_id=paired_group,
            track="T+XY_dense",
            model="NominalControl",
            observer=True,
            member=member,
        )
        sparse = _prediction_rows(
            predictions,
            scenario="paired_hidden_nominal",
            group_id=paired_group,
            track="T+XY_sparse",
            model="NominalControl",
            observer=True,
            member=member,
        )
        truth = shared[shared["member"] == member]
        axes[1, 1].plot(
            truth["horizon_s"],
            truth["true_x_nm"],
            color=color,
            ls="--",
            lw=1.2,
            label=f"truth {member}",
        )
        axes[1, 1].plot(
            dense["horizon_s"],
            dense["pred_x_nm"],
            color=color,
            marker="o",
            lw=1.8,
            label=f"dense XY observer {member}",
        )
        axes[1, 1].plot(
            sparse["horizon_s"],
            sparse["pred_x_nm"],
            color=color,
            marker="x",
            ls=":",
            lw=1.4,
            label=f"delayed sparse fallback {member}",
        )
    axes[1, 1].set_xlabel("Horizon h (s)")
    axes[1, 1].set_ylabel("X increment from t0 (nm)")
    axes[1, 1].set_title("(d) Dense history helps; delayed frames do not arrive")
    axes[1, 1].legend(fontsize=7, ncol=2)
    axes[1, 1].grid(alpha=0.25)
    fig.suptitle(
        "Phase 3A paired hidden-frame control (synthetic; nominal analytical generator)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    png = figure_dir / "figP3A_01_paired_hidden_frame.png"
    svg = figure_dir / "figP3A_01_paired_hidden_frame.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Paired hidden-frame perturbation, analytical X bound, shared forecast, and dense-versus-delayed observer.",
        }
    )

    # ------------------------------------------------------------------
    # 2. Horizon errors
    # ------------------------------------------------------------------
    def mean_horizon_curve(
        scenario: str,
        track: str,
        model: str,
        observer: bool,
        strength: str | None = None,
    ) -> pd.DataFrame:
        selected = predictions[
            (predictions["scenario"] == scenario)
            & (predictions["track"] == track)
            & (predictions["model_name"] == model)
            & (predictions["observer"] == bool(observer))
        ]
        if strength is not None:
            selected = selected[selected["strength_name"] == strength]
        return (
            selected.groupby("horizon_s")["error_xy_nm"]
            .mean()
            .reset_index()
        )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), sharey=False)
    curves = [
        ("M3", "U", False, "#1f77b4", "M3 U"),
        ("M3", "T", False, "#2ca02c", "M3 T"),
        ("M3", "T+XY_dense", True, "#d62728", "M3 T+XY dense + observer"),
        ("TCpl_matched", "T", False, "#9467bd", "TCpl_matched T"),
    ]
    for model, track, observer, color, label in curves:
        curve = mean_horizon_curve("matched", track, model, observer)
        axes[0].plot(curve["horizon_s"], curve["error_xy_nm"], marker="o", label=label, color=color)
    axes[0].set_title("Matched-model control")
    axes[0].set_xlabel("Horizon h (s)")
    axes[0].set_ylabel("Mean XY increment error (nm)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)
    temp_curves = [
        ("M3", "T", False, "#2ca02c", "M3 T"),
        ("TCpl_nominal", "T", False, "#9467bd", "TCpl_nominal T"),
        ("M3", "T+XY_dense", True, "#d62728", "M3 T+XY dense + observer"),
        ("TCpl_nominal", "T+XY_dense", True, "#ff7f0e", "TCpl_nominal T+XY dense + observer"),
    ]
    for ax, strength, title in (
        (axes[1], "nominal", "Temperature coupling: nominal strength"),
        (axes[2], "high", "Temperature coupling: high strength"),
    ):
        for model, track, observer, color, label in temp_curves:
            curve = mean_horizon_curve(
                "temperature_coupling", track, model, observer, strength=strength
            )
            ax.plot(curve["horizon_s"], curve["error_xy_nm"], marker="o", label=label, color=color)
        ax.set_title(title)
        ax.set_xlabel("Horizon h (s)")
        ax.set_ylabel("Mean XY increment error (nm)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle("Phase 3A multi-horizon forecast errors (synthetic development runs)", fontsize=12)
    png = figure_dir / "figP3A_02_horizon_errors.png"
    svg = figure_dir / "figP3A_02_horizon_errors.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Mean Euclidean XY increment error versus horizon for matched, nominal-strength, and high-strength temperature coupling.",
        }
    )

    # ------------------------------------------------------------------
    # 3. Temperature-coupling strength comparison
    # ------------------------------------------------------------------
    strengths = ["low", "nominal", "high"]
    series = [
        ("M3", "T", False, "M3 T"),
        ("TCpl_nominal", "T", False, "TCpl_nominal T"),
        ("M3", "T+XY_dense", True, "M3 dense observer"),
        ("TCpl_nominal", "T+XY_dense", True, "TCpl_nominal dense observer"),
    ]
    x = np.arange(len(strengths))
    width = 0.18
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for idx, (model, track, observer, label) in enumerate(series):
        means = []
        for strength in strengths:
            selected = metrics[
                (metrics["scenario"] == "temperature_coupling")
                & (metrics["strength_name"] == strength)
                & (metrics["track"] == track)
                & (metrics["model_name"] == model)
                & (metrics["observer"] == bool(observer))
            ]
            means.append(float(selected["pixel_rmse_xy_nm"].mean()))
        ax.bar(
            x + (idx - 1.5) * width,
            means,
            width=width,
            label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Low (0.0025 /K)", "Nominal (0.005 /K)", "High (0.010 /K)"])
    ax.set_ylabel("Per-scan pixel RMSE of XY increment (nm)")
    ax.set_title("Phase 3A temperature-dependent coupling: error by mismatch strength")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png = figure_dir / "figP3A_03_temperature_coupling_strength.png"
    svg = figure_dir / "figP3A_03_temperature_coupling_strength.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Model comparison across low, nominal, and high temperature-dependent coupling strengths.",
        }
    )

    # ------------------------------------------------------------------
    # 4. Delayed measurements
    # ------------------------------------------------------------------
    conditions = [
        ("matched", "M3", "T+XY", "M3 (matched)"),
        ("temperature_coupling", "M3", "T+XY", "M3 (temperature, nominal)"),
        ("temperature_coupling", "TCpl_nominal", "T+XY", "TCpl_nominal (temperature, nominal)"),
        ("paired_hidden_nominal", "NominalControl", "T+XY", "NominalControl (paired)"),
    ]
    x = np.arange(len(conditions))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for idx, (scenario, model, track, label) in enumerate(conditions):
        vals = []
        for cadence in ("dense", "sparse"):
            selected = metrics[
                (metrics["scenario"] == scenario)
                & (metrics["model_name"] == model)
                & (metrics["track"] == f"T+XY_{cadence}")
                & (metrics["observer"] == True)
            ]
            if scenario == "temperature_coupling":
                selected = selected[selected["strength_name"] == "nominal"]
            vals.append(float(selected["pixel_rmse_xy_nm"].mean()))
        axes[0].bar(
            x[idx] - 0.18,
            vals[0],
            width=0.35,
            color="#1f77b4",
            label="dense 1 s" if idx == 0 else None,
        )
        axes[0].bar(
            x[idx] + 0.18,
            vals[1],
            width=0.35,
            color="#ff7f0e",
            label="delayed 240 s frames" if idx == 0 else None,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c[3] for c in conditions], rotation=20, ha="right")
    axes[0].set_ylabel("Per-scan pixel RMSE (nm)")
    axes[0].set_title("(a) Dense versus delayed observer performance")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    # Observation counts in the 120 s causal observer window.
    counts_dense = []
    counts_sparse = []
    for scenario, model, track, label in conditions:
        for cadence, target in (("dense", counts_dense), ("sparse", counts_sparse)):
            selected = metrics[
                (metrics["scenario"] == scenario)
                & (metrics["model_name"] == model)
                & (metrics["track"] == f"T+XY_{cadence}")
                & (metrics["observer"] == True)
            ]
            if scenario == "temperature_coupling":
                selected = selected[selected["strength_name"] == "nominal"]
            target.append(float(selected["n_xy_observations_window"].mean()))
    axes[1].bar(x - 0.18, counts_dense, width=0.35, color="#1f77b4", label="dense 1 s")
    axes[1].bar(x + 0.18, counts_sparse, width=0.35, color="#ff7f0e", label="delayed 240 s frames")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c[3] for c in conditions], rotation=20, ha="right")
    axes[1].set_ylabel("Mean released observations in 120 s window")
    axes[1].set_title("(b) Observations available before the decision")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png = figure_dir / "figP3A_04_delayed_measurements.png"
    svg = figure_dir / "figP3A_04_delayed_measurements.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Dense versus sparse delayed XY history: observer error and released observation counts in the causal window.",
        }
    )

    # ------------------------------------------------------------------
    # 5. Phase 2 coverage audit figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels = ["Drift X", "Drift Y", "Drift Z", "Holder temp"]
    pred = [
        coverage["reported_prediction_coverage"]["x"],
        coverage["reported_prediction_coverage"]["y"],
        coverage["reported_prediction_coverage"]["z"],
        coverage["reported_holder_prediction_coverage"],
    ]
    axes[0].bar(labels, pred, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"])
    axes[0].axhline(0.95, color="black", ls="--", lw=1.2, label="Nominal 95%")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Empirical predictive coverage")
    axes[0].set_title("(a) New-observation prediction intervals")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    param_labels = ["B X", "B Y", "B Z", "T1", "T2", "T3", "T4"]
    param_values = [
        coverage["parameter_interval_coverage"]["x"],
        coverage["parameter_interval_coverage"]["y"],
        coverage["parameter_interval_coverage"]["z"],
        *coverage["parameter_interval_holder_coverage"],
    ]
    axes[1].bar(param_labels, param_values, color="#8c564b")
    axes[1].axhline(0.95, color="black", ls="--", lw=1.2)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("Empirical parameter-interval coverage")
    axes[1].set_title("(b) Parameter intervals: sensor 2 is the failure")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Phase 2 coverage audit (P5; 100 noise replicates x 2401 times per axis; nominal 95%)",
        fontsize=11,
    )
    fig.tight_layout()
    png = figure_dir / "figP3A_05_phase2_coverage_audit.png"
    svg = figure_dir / "figP3A_05_phase2_coverage_audit.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Audit of the preserved Phase 2 coverage: ~82% predictive coverage versus near-zero sensor-2 parameter-interval coverage.",
        }
    )

    # ------------------------------------------------------------------
    # 6. Representative predicted-image residual diagnostic
    # ------------------------------------------------------------------
    if runner is not None:
        image_files = _make_image_diagnostic(runner, results_dir, figure_dir)
        if image_files:
            outputs.append(
                {
                    "file": image_files["figure"],
                    "caption": (
                        "Representative high-strength temperature-coupling run: clean reference, "
                        "true distorted image, and predicted distorted images with residuals. "
                        "The XY-only extension uses the frozen M3 Z prediction as a declared fallback."
                    ),
                }
            )

    manifest = {
        "phase": "3a",
        "synthetic_only": True,
        "figures": outputs,
        "file_hashes": _hashes([figure_dir / item["file"] for item in outputs]),
        "note": (
            "Figures are generated from development runs only. The sealed final "
            "confirmation protocols were not used."
        ),
    }
    (results_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _make_image_diagnostic(runner: Any, results_dir: Path, figure_dir: Path) -> dict[str, Any] | None:
    """Render a representative predicted distorted image using the raster engine."""

    specs = [
        spec
        for spec in runner.run_specs
        if spec.scenario == "temperature_coupling"
        and spec.strength_name == "high"
        and spec.group_id.endswith("G000")
    ]
    if not specs:
        return None
    spec = specs[0]
    program = runner.protocols[spec.protocol_name]
    from .phase3_simulation import dense_xy_history
    from .synthetic_benchmark import GeneralDriftTrajectory

    # The histories are generated from the evaluation truth but only the
    # causal dense history is used by the diagnostic temperature-only model.
    histories = runner._histories_for_spec(spec)
    context = runner._t_context(
        spec.protocol_name,
        runner.models["M3"].thermal_config,
        histories["temperature"],
    )
    times_full = np.asarray(context["result"].time_s, dtype=float)
    mask = (times_full >= runner.config.t0_s - 1.0e-9) & (
        times_full <= runner.config.t0_s + runner.config.frame_time_s + 1.0e-9
    )
    times = times_full[mask]
    theta_subset = np.asarray(context["theta_t_grid"], dtype=float)[mask]
    theta_t0 = np.asarray(context["theta_t_t0"], dtype=float)
    m3 = runner.models["M3"]
    extension = runner.calibration_models["nominal"]
    pred_m3 = physical_increment(m3, theta_t0, theta_subset)
    pred_ext = physical_increment(extension, theta_t0, theta_subset)
    # Declared Z fallback: the XY-only extension has no fitted Z interaction.
    pred_ext_full = np.column_stack(
        [pred_ext[:, 0], pred_ext[:, 1], pred_m3[:, 2]]
    )
    zeros_theta = np.zeros((times.size, 5), dtype=float)
    zeros_contrib = np.zeros((times.size, 3, 5), dtype=float)
    feature_names = (
        "holder_mean",
        "east_west_difference",
        "north_south_difference",
        "frame",
        "scanner",
    )
    config = None

    def render(displacement_nm: np.ndarray):
        trajectory = GeneralDriftTrajectory(
            time_s=times,
            displacement_nm=displacement_nm,
            velocity_nm_s=np.zeros_like(displacement_nm),
            theta=zeros_theta,
            mode_contributions_nm=zeros_contrib,
            feature_names=feature_names,
            coupling_matrix=np.zeros((3, 5), dtype=float),
            config=config,
        )
        return simulate_raster_scan(
            trajectory, runner.surface, runner.scan_config, program
        )

    truth_scan = runner._truth_scan(spec)
    scan_m3 = render(pred_m3)
    scan_ext = render(pred_ext_full)
    true_image = truth_scan.image_xyz_nm
    clean = truth_scan.reference_height_nm
    valid = truth_scan.valid_mask
    rmse_m3 = float(np.sqrt(np.mean((scan_m3.image_xyz_nm[valid] - true_image[valid]) ** 2)))
    rmse_ext = float(np.sqrt(np.mean((scan_ext.image_xyz_nm[valid] - true_image[valid]) ** 2)))
    payload = {
        "group_id": spec.group_id,
        "run_id": spec.run_id,
        "protocol_name": spec.protocol_name,
        "strength_1_per_K": spec.strength_value,
        "truth_image": true_image,
        "clean_reference_image": clean,
        "predicted_image_M3": scan_m3.image_xyz_nm,
        "predicted_image_TCpl_nominal": scan_ext.image_xyz_nm,
        "residual_M3_vs_truth": scan_m3.image_xyz_nm - true_image,
        "residual_TCpl_vs_truth": scan_ext.image_xyz_nm - true_image,
        "valid_mask": valid,
        "acquisition_time_s": truth_scan.acquisition_time_s,
        "image_rmse_M3_nm": rmse_m3,
        "image_rmse_TCpl_nominal_nm": rmse_ext,
        "z_source": (
            "M3 frozen Z prediction for both images; TCpl_nominal was fitted "
            "from XY-only observations and has no identified Z interaction"
        ),
        "note": "predicted distorted images, not corrected or restored images",
    }
    np.savez_compressed(results_dir / "image_diagnostic.npz", **payload)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    panels = [
        (truth_scan.reference_height_nm, "Clean reference surface"),
        (true_image, "True distorted image"),
        (scan_m3.image_xyz_nm, f"M3 prediction (RMSE {rmse_m3:.3f} nm)"),
        (
            scan_ext.image_xyz_nm,
            f"TCpl_nominal + M3 Z (RMSE {rmse_ext:.3f} nm)",
        ),
        (scan_m3.image_xyz_nm - true_image, "M3 residual vs truth"),
        (scan_ext.image_xyz_nm - true_image, "TCpl residual vs truth"),
    ]
    vmin = float(np.nanmin(clean))
    vmax = float(np.nanmax(clean))
    for ax, (data, title) in zip(axes.flat, panels):
        image = np.ma.array(data, mask=~valid)
        if "residual" in title.lower():
            limit = float(np.nanpercentile(np.abs(data[valid]), 99.0))
            im = ax.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit)
        else:
            im = ax.imshow(image, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Fast-scan pixel")
        ax.set_ylabel("Slow-scan pixel")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Phase 3A eligible predicted-image diagnostic: high temperature-coupling strength (synthetic)",
        fontsize=12,
    )
    fig.tight_layout()
    png = figure_dir / "figP3A_06_predicted_image_residual.png"
    svg = figure_dir / "figP3A_06_predicted_image_residual.svg"
    fig.savefig(png, dpi=170, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    (results_dir / "image_diagnostic.json").write_text(
        json.dumps(
            {
                "group_id": spec.group_id,
                "run_id": spec.run_id,
                "image_rmse_M3_nm": rmse_m3,
                "image_rmse_TCpl_nominal_nm": rmse_ext,
                "z_source": payload["z_source"],
                "valid_fraction": float(np.mean(valid)),
                "note": payload["note"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"figure": png.name}
