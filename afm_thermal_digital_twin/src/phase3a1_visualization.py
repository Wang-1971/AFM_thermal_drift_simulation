"""English-labelled Phase 3A.1 figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .phase3a1_estimation import decomposition_components
from .phase3a1_simulation import make_a1_histories


def _save(fig: plt.Figure, png: Path, svg: Path) -> None:
    fig.savefig(png, dpi=170, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)


def make_phase3a1_figures(
    runner: Any,
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    results_dir: str | Path,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    figure_dir = results_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # 1. Historical vs future strength sensitivity and conditional SE
    # ------------------------------------------------------------------
    first_spec = next(spec for spec in runner.run_specs if spec.kind == "strength")
    histories = make_a1_histories(first_spec, runner.config)
    runner.service.context_cache.clear()
    ctx = runner.service._t_context(
        first_spec.protocol_name,
        runner.decomposition.thermal_config,
        histories["temperature"],
    )
    times = np.asarray(ctx["result"].time_s, dtype=float)
    theta = np.asarray(ctx["theta_t_grid"], dtype=float)
    _, q_abs = decomposition_components(runner.decomposition, theta)
    q_at_zero = decomposition_components(
        runner.decomposition,
        theta[np.argmin(np.abs(times)) : np.argmin(np.abs(times)) + 1],
    )[1][0]
    q_at_t0 = decomposition_components(
        runner.decomposition,
        theta[np.argmin(np.abs(times - runner.config.t0_s)) : np.argmin(np.abs(times - runner.config.t0_s)) + 1],
    )[1][0]
    historical_mask = times <= runner.config.t0_s + 1.0e-9
    future_mask = times >= runner.config.t0_s - 1.0e-9
    historical_signal = np.linalg.norm(q_abs - q_at_zero[None, :], axis=1)
    future_signal = np.linalg.norm(q_abs - q_at_t0[None, :], axis=1)
    se = (
        frame[
            (frame["kind"] == "strength")
            & (frame["method"] == "A1_scalar")
            & (frame["budget"] == "nominal")
        ]
        .groupby("history")["conditional_se_a"]
        .mean()
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].plot(
        times[historical_mask] - runner.config.t0_s,
        historical_signal[historical_mask],
        color="#1f77b4",
        label="historical |q(t)-q(0)|",
    )
    axes[0].plot(
        times[future_mask] - runner.config.t0_s,
        future_signal[future_mask],
        color="#d62728",
        label="future |q(t)-q(t0)|",
    )
    axes[0].axvline(0.0, color="black", ls="--", lw=1.0)
    axes[0].set_xlabel("Time relative to decision origin (s)")
    axes[0].set_ylabel("Interaction displacement per unit a (nm)")
    axes[0].set_title("(a) Learned strength pattern")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)
    cadence_values = []
    for name in ("dense", "sparse_released", "sparse_window"):
        value = float(se.get(name, np.nan)) if name in se.index else np.nan
        cadence_values.append(value if np.isfinite(value) else np.nan)
    positions = [0.0, 1.0, 2.0]
    axes[1].bar(
        positions,
        cadence_values,
        color=["#1f77b4", "#ff7f0e", "#7f7f7f"],
    )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(["dense", "sparse released", "sparse window"])
    axes[1].set_xlim(-0.5, 2.5)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1.0e-3, 1.2)
    axes[1].set_ylabel("Conditional SE of a (log scale)")
    axes[1].set_title("(b) Pre-scan strength information")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].text(2.0, 2.0e-3, "no data", ha="center", va="bottom", fontsize=8)
    horizon_mask = times >= runner.config.t0_s - 1.0e-9
    future_times = times[horizon_mask] - runner.config.t0_s
    axes[2].plot(future_times, future_signal[horizon_mask], color="#d62728")
    axes[2].set_xlabel("Horizon s (s)")
    axes[2].set_ylabel("Future interaction displacement per unit a (nm)")
    axes[2].set_title("(c) Future strength sensitivity")
    axes[2].grid(alpha=0.25)
    fig.suptitle("Phase 3A.1 historical vs future interaction-strength sensitivity (synthetic)", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    png = figure_dir / "figP3A1_01_strength_sensitivity.png"
    svg = figure_dir / "figP3A1_01_strength_sensitivity.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Learned interaction signal in the past and future, and conditional pre-scan strength uncertainty by observation cadence.",
        }
    )

    # ------------------------------------------------------------------
    # 2. Error by strength and cadence
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, cadence in zip(axes, ("dense", "sparse_released")):
        track = f"T+XY_{cadence}"
        for method, color in (("TCpl_nominal", "#7f7f7f"), ("A1_adaptive", "#1f77b4")):
            means = []
            for strength in runner.config.strength_labels:
                selected = frame[
                    (frame["kind"] == "strength")
                    & (frame["strength_name"] == strength)
                    & (frame["track"] == track)
                    & (frame["method"] == method)
                    & (frame["budget"] == "nominal")
                ]
                means.append(float(selected["pixel_rmse_xy_nm"].mean()))
            ax.plot(
                runner.config.strength_labels,
                means,
                marker="o",
                label=method,
                color=color,
            )
        ax.set_title("(a) Dense 1 s" if cadence == "dense" else "(b) Released 240 s frames")
        ax.set_xlabel("Strength group")
        ax.set_ylabel("Mean per-scan pixel XY RMSE (nm)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 3A.1 error by strength and observation cadence (no hidden perturbation)", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    png = figure_dir / "figP3A1_02_error_by_strength_cadence.png"
    svg = figure_dir / "figP3A1_02_error_by_strength_cadence.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Pixel-time XY error by strength level and observation cadence for the fixed interaction and gated adaptive estimator.",
        }
    )

    # ------------------------------------------------------------------
    # 3. Paired group improvement and fallback frequency
    # ------------------------------------------------------------------
    individual_path = results_dir / "group_comparison_individual.csv"
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    if individual_path.exists():
        individual = pd.read_csv(individual_path)
        primary = individual[individual["comparison"] == "primary_nominal_adaptive_minus_TCpl_sparse_released"]
        if not primary.empty:
            axes[0].bar(
                primary["group_id"].str.split("|").str[-1],
                primary["improvement_baseline_minus_candidate_nm"],
                color="#2ca02c",
            )
            axes[0].axhline(0.0, color="black", lw=0.8)
            axes[0].set_xlabel("Independent group")
            axes[0].set_ylabel("Improvement, baseline minus adaptive (nm)")
            axes[0].set_title("(a) Group-level improvement on primary cadence")
            axes[0].tick_params(axis="x", rotation=45)
    fallback = (
        frame[
            (frame["method"] == "A1_adaptive")
            & (frame["track"] == runner.config.primary_track)
            & (frame["budget"] == "nominal")
        ]
        .groupby("strength_name")["fallback"]
        .mean()
        .reindex(runner.config.strength_labels)
    )
    axes[1].bar(
        runner.config.strength_labels,
        [float(v) if np.isfinite(v) else 0.0 for v in fallback.to_numpy()],
        color="#d62728",
    )
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("Strength group")
    axes[1].set_ylabel("Fallback fraction")
    axes[1].set_title("(b) Fallback frequency on primary cadence")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.1 paired group improvement and fallback frequency", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    png = figure_dir / "figP3A1_03_group_improvement_fallback.png"
    svg = figure_dir / "figP3A1_03_group_improvement_fallback.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Individual independent-group improvements and fallback frequency for the deployment-relevant sparse cadence.",
        }
    )

    # ------------------------------------------------------------------
    # 4. Hidden-mode confounding diagnostic
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    selected = frame[
        (frame["track"] == "T+XY_dense")
        & (frame["method"] == "A1_combined")
        & (frame["budget"] == "nominal")
    ].copy()
    selected["max_abs_mode"] = selected[
        ["c_frame_hat_K", "c_scanner_hat_K"]
    ].abs().max(axis=1)
    for kind, color in (
        ("strength", "#1f77b4"),
        ("hidden_nominal", "#d62728"),
        ("combined", "#9467bd"),
    ):
        values = selected[selected["kind"] == kind]["max_abs_mode"].to_numpy(dtype=float)
        if values.size:
            ax.hist(
                values,
                bins=np.linspace(0.0, max(0.6, np.nanmax(values) + 0.05), 12),
                alpha=0.5,
                label=kind,
                color=color,
            )
    ax.set_xlabel("Maximum fitted hidden-mode amplitude (K)")
    ax.set_ylabel("Run count")
    ax.set_title("Fitted mode amplitudes overlap across strength-only, hidden, and combined runs")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png = figure_dir / "figP3A1_04_mode_confounding.png"
    svg = figure_dir / "figP3A1_04_mode_confounding.svg"
    _save(fig, png, svg)
    outputs.append(
        {
            "file": png.name,
            "caption": "Distribution of fitted hidden-mode amplitudes in strength-only, hidden-frame, and combined runs on the dense cadence.",
        }
    )

    manifest = {
        "phase": "3a1",
        "synthetic_only": True,
        "figures": outputs,
        "note": "Development figures; sealed confirmation protocols were not accessed.",
    }
    (results_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
