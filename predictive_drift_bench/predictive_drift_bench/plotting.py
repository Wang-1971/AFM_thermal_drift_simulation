"""Figures for the offline multi-frame drift benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


LABEL_COLORS = {"A": "tab:blue", "B": "tab:orange"}


def _read(output_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(output_dir / name)


def figure_trajectory_noise(output_dir: Path, figures_dir: Path, dpi: int) -> Path:
    data = _read(output_dir, "trajectory_results.csv")
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    styles = {
        ("adjacent", "A"): ("--", "o"),
        ("global_all", "A"): ("-", "s"),
        ("adjacent", "B"): ("--", "o"),
        ("global_all", "B"): ("-", "s"),
    }
    for row_index, mode in enumerate(("rigid", "raster")):
        for col_index, frame_time in enumerate((30.0, 60.0)):
            ax = axes[row_index, col_index]
            for method in ("adjacent", "global_all"):
                for label in ("A", "B"):
                    subset = data[
                        (data["mode"] == mode)
                        & (data["frame_time_s"] == frame_time)
                        & (data["method"] == method)
                        & (data["label"] == label)
                    ].sort_values("noise_sigma_nm")
                    linestyle, marker = styles[(method, label)]
                    ax.plot(
                        subset["noise_sigma_nm"],
                        subset["trajectory_rmse_nm"],
                        color=LABEL_COLORS[label],
                        linestyle=linestyle,
                        marker=marker,
                        markersize=4,
                        linewidth=1.4,
                        label=f"{label} {method}",
                    )
            ax.set_yscale("log")
            ax.set_ylim(0.01, 10.0)
            ax.set_xlabel("Height noise sigma (nm)")
            if col_index == 0:
                ax.set_ylabel("Trajectory vector RMSE (nm)")
            ax.set_title(
                f"({'abcd'[2 * row_index + col_index]}) {mode.capitalize()} frames, {frame_time:.0f} s",
                fontsize=10,
            )
            ax.grid(alpha=0.25, which="both")
            if row_index == 0 and col_index == 0:
                ax.legend(fontsize=7, ncol=2, loc="lower right")
    figure.suptitle(
        "Trajectory reconstruction: global least squares versus adjacent accumulation",
        fontsize=12,
    )
    path = figures_dir / "01_trajectory_noise.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def figure_frame_duration_bias(output_dir: Path, figures_dir: Path, dpi: int) -> Path:
    data = _read(output_dir, "trajectory_results.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    for col_index, mode in enumerate(("rigid", "raster")):
        ax = axes[col_index]
        for method, linestyle, marker in (("adjacent", "--", "o"), ("global_all", "-", "s")):
            for label in ("A", "B"):
                subset = data[
                    (data["mode"] == mode)
                    & (data["noise_sigma_nm"] == 0.0)
                    & (data["method"] == method)
                    & (data["label"] == label)
                ].sort_values("frame_time_s")
                ax.plot(
                    subset["frame_time_s"],
                    subset["trajectory_rmse_nm"],
                    color=LABEL_COLORS[label],
                    linestyle=linestyle,
                    marker=marker,
                    markersize=4,
                    linewidth=1.4,
                    label=f"{label} {method}",
                )
        ax.set_xticks([30.0, 60.0, 120.0])
        ax.set_xlabel("Frame acquisition time (s)")
        if col_index == 0:
            ax.set_ylabel("Clean-frame trajectory RMSE (nm)")
        ax.set_title(
            f"({'ab'[col_index]}) {'Rigid frames (pure translations)' if mode == 'rigid' else 'Raster frames (finite acquisition time)'}",
            fontsize=10,
        )
        ax.grid(alpha=0.25)
        if col_index == 0:
            ax.legend(fontsize=7, ncol=2)
    figure.suptitle("Clean-frame bias versus frame duration", fontsize=12)
    path = figures_dir / "02_frame_duration_bias.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def figure_prediction_windows(output_dir: Path, figures_dir: Path, dpi: int) -> Path:
    data = _read(output_dir, "prediction_results.csv")
    labels = ["growing d1", "growing d2", "sliding_3 d1", "sliding_3 d2"]
    keys = [
        ("growing", 1),
        ("growing", 2),
        ("sliding_3", 1),
        ("sliding_3", 2),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    width = 0.25
    x = np.arange(len(keys))
    method_order = ["adjacent", "global_all", "oracle"]
    colors = {"adjacent": "0.55", "global_all": "tab:blue", "oracle": "tab:green"}
    for panel_index, label in enumerate(("A", "B")):
        ax = axes[panel_index]
        for method_index, method in enumerate(method_order):
            values = []
            for window, degree in keys:
                row = data[
                    (data["label"] == label)
                    & (data["mode"] == "rigid")
                    & (data["frame_time_s"] == 30.0)
                    & (data["noise_sigma_nm"] == 0.5)
                    & (data["method"] == method)
                    & (data["window"] == window)
                    & (data["degree"] == degree)
                ]
                if len(row) != 1:
                    raise ValueError("Expected exactly one prediction row per condition")
                values.append(float(row.iloc[0]["prediction_rmse_nm"]))
            ax.bar(
                x + (method_index - 1) * width,
                values,
                width=width,
                color=colors[method],
                label=method,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("One-step prediction RMSE (nm)")
        ax.set_title(f"({'ab'[panel_index]}) Protocol {label}", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if panel_index == 0:
            ax.legend(fontsize=7)
    figure.suptitle(
        "Rigid frames, 30 s, 0.5 nm noise: the predictor window dominates",
        fontsize=12,
    )
    path = figures_dir / "03_prediction_windows.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def figure_reference_convention(output_dir: Path, figures_dir: Path, dpi: int) -> Path:
    data = _read(output_dir, "reference_truth.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    for panel_index, label in enumerate(("A", "B")):
        ax = axes[panel_index]
        zero = data[
            (data["label"] == label)
            & (data["frame_time_s"] == 60.0)
            & (data["reference"] == "zero")
        ].sort_values("frame_index")
        scan_start = data[
            (data["label"] == label)
            & (data["frame_time_s"] == 60.0)
            & (data["reference"] == "scan_start")
        ].sort_values("frame_index")
        ax.plot(
            zero["frame_index"],
            np.hypot(zero["absolute_x_nm"], zero["absolute_y_nm"]),
            color="tab:blue",
            marker="o",
            linewidth=1.5,
            label="absolute drift (fixed scan origin)",
        )
        ax.plot(
            scan_start["frame_index"],
            np.hypot(scan_start["visible_x_nm"], scan_start["visible_y_nm"]),
            color="tab:orange",
            marker="s",
            linewidth=1.5,
            label="visible within-frame offset (per-frame scan-start baseline)",
        )
        ax.set_xlabel("Frame index")
        if panel_index == 0:
            ax.set_ylabel("Displacement magnitude (nm)")
        ax.set_title(f"({'ab'[panel_index]}) Protocol {label}, 60 s frames", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    figure.suptitle(
        "Per-frame scan-start baseline removes most of the inter-frame drift",
        fontsize=12,
    )
    path = figures_dir / "04_reference_convention.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def make_figures(output_dir: str | Path, *, dpi: int = 200) -> list[Path]:
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        figure_trajectory_noise(output_dir, figures_dir, dpi),
        figure_frame_duration_bias(output_dir, figures_dir, dpi),
        figure_prediction_windows(output_dir, figures_dir, dpi),
        figure_reference_convention(output_dir, figures_dir, dpi),
    ]
