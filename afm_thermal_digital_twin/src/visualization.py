"""Publication-quality figures for the Phase 1 AFM thermal-drift digital twin."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from .drift_model import (
    AXIS_NAMES,
    MODE_LABELS,
    MODE_NAMES,
    relative_drift,
)
from .pipeline import ProtocolRun
from .reference_surface import ReferenceSurface
from .virtual_sensors import (
    SENSOR_LABELS,
    SENSOR_NAMES,
    SENSOR_POSITIONS_NORMALIZED,
)

# Okabe-Ito-inspired, colour-blind-friendly palette.
FAST_COLOR = "#0072B2"
SLOW_COLOR = "#D55E00"
HOLDER_COLORS = ("#0072B2", "#56B4E9", "#009E73", "#E69F00")
FRAME_COLOR = "#CC79A7"
SCANNER_COLOR = "#7A5195"
MODE_COLORS = ("#0072B2", "#009E73", "#E69F00", "#CC79A7", "#7A5195")
STAGE_COLORS = {
    "heating": "#F0E442",
    "holding": "#009E73",
    "cooling": "#56B4E9",
    "recovery": "#E69F00",
}


def set_publication_style() -> None:
    """Set consistent, readable typography and line weights for all figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "axes.titleweight": "bold",
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.35,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "figure.autolayout": False,
            "axes.formatter.use_mathtext": True,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path, *, save_svg: bool = False) -> Path:
    """Save a figure as a high-resolution PNG and optionally an SVG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    if save_svg:
        fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    return path


def _hold_shade(ax: plt.Axes, run: ProtocolRun, *, label: str | None = None) -> None:
    hold_start = run.program.phase_start_time("holding")
    hold_end = run.program.phase_end_time("holding")
    ax.axvspan(
        hold_start,
        hold_end,
        color="#F0E442",
        alpha=0.16,
        linewidth=0.0,
        label=label,
        zorder=0,
    )


def _scan_shade(
    ax: plt.Axes,
    run: ProtocolRun,
    *,
    color: str = "0.35",
    alpha: float = 0.18,
    label: str | None = None,
    hatch: str = "////",
) -> None:
    ax.axvspan(
        run.scan.scan_start_time_s,
        run.scan.scan_end_time_s,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        hatch=hatch,
        linewidth=0.0,
        label=label,
        zorder=0,
    )


def fig_architecture(path: str | Path, *, save_svg: bool = False) -> Path:
    """Figure 1: complete forward-simulation architecture."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(14.0, 8.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    palette = {
        "program": ("#F6D55C", "#FFF2CC"),
        "thermal": ("#2B7BBA", "#E3F0F8"),
        "sensor": ("#2A9D8F", "#DFF3EF"),
        "drift": ("#7B57A5", "#EEE5F5"),
        "surface": ("#3A923A", "#E4F2E4"),
        "scan": ("#666666", "#EDEDED"),
        "image": ("#C0392B", "#F9E5E1"),
        "eval": ("#8C6D1F", "#F5EEDC"),
    }

    def box(
        center: tuple[float, float],
        width: float,
        height: float,
        title: str,
        body: str,
        key: str,
        *,
        title_size: float = 10.5,
        body_size: float = 8.1,
    ) -> tuple[FancyBboxPatch, tuple[float, float], tuple[float, float]]:
        edge, face = palette[key]
        x0 = center[0] - width / 2
        y0 = center[1] - height / 2
        patch = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            linewidth=1.35,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            center[0],
            center[1] + height * 0.23,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#222222",
            zorder=3,
        )
        ax.text(
            center[0],
            center[1] - height * 0.16,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#333333",
            linespacing=1.25,
            zorder=3,
        )
        return patch, (center[0], center[1]), (width, height)

    def arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        color: str = "#444444",
        style: str = "-|>",
        connection: str = "arc3,rad=0.0",
        linewidth: float = 1.1,
        linestyle: str = "-",
    ) -> None:
        arrow_patch = FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            connectionstyle=connection,
            shrinkA=6,
            shrinkB=6,
            zorder=1,
        )
        ax.add_patch(arrow_patch)

    # Main chain (left to right, then down).
    box(
        (15.5, 78),
        25,
        13,
        "Temperature program",
        r"$T_{\mathrm{stage}}(t)$: heating, holding," + "\n"
        + "cooling, recovery; protocol file",
        "program",
    )
    box(
        (45.5, 78),
        27,
        15,
        "Six-state thermal model",
        r"$T_1,\ldots,T_4$ holder regions" + "\n"
        + r"$T_{\mathrm{frame}}$, $T_{\mathrm{scanner}}$ hidden" + "\n"
        + r"$\tau_i$, gains; solve_ivp",
        "thermal",
    )
    box(
        (79.5, 77.0),
        30,
        12.5,
        "Virtual temperature sensors",
        r"$y_i(t)=T_i(t)+b_i+\varepsilon_i(t)$" + "\n"
        + r"$\sigma_\varepsilon=0.035$ °C; fixed seed",
        "sensor",
        title_size=10.0,
    )
    box(
        (45.5, 48.5),
        27,
        14.5,
        "Thermo-mechanical drift",
        r"$d(t)=B\,\theta(t)$" + "\n"
        + r"$\theta=[\bar{T}-T_{\mathrm{amb}},\Delta T_{\mathrm{EW}},\Delta T_{\mathrm{NS}},$" + "\n"
        + r"$T_{\mathrm{frame}}-T_{\mathrm{amb}},T_{\mathrm{scanner}}-T_{\mathrm{amb}}]$",
        "drift",
        title_size=10.3,
        body_size=7.8,
    )
    box(
        (14.0, 47.5),
        23,
        15,
        "Reference surface",
        r"$h_{\mathrm{ref}}(x,y)$" + "\n"
        + "high-resolution, larger domain\n"
        + "Gaussians, array, calibration bar",
        "surface",
        body_size=7.7,
    )
    box(
        (75.5, 47.5),
        25,
        15,
        "Raster scan",
        r"$t_{ij}=t_{\mathrm{start}}+iT_{\mathrm{line}}$" + "\n"
        + r"$+\frac{j+0.5}{N_x}T_{\mathrm{trace}}$" + "\n"
        + "X-fast, Y-slow; retrace time",
        "scan",
        body_size=7.7,
    )
    box(
        (75.5, 19.0),
        29,
        14,
        "Distorted AFM height maps",
        r"$h_{\mathrm{obs}}=h_{\mathrm{ref}}(x_{\mathrm{actual}},y_{\mathrm{actual}})"
        + r"+\delta d_z$" + "\n"
        + "reference, XY-only, Z-only, XYZ",
        "image",
        title_size=10.0,
    )
    box(
        (43.0, 19.0),
        26,
        13,
        "Quantitative evaluation",
        "RMSE, MAE, SSIM vs static reference\n"
        + "feature localization; fast vs slow drift metrics",
        "eval",
        title_size=10.0,
        body_size=7.8,
    )

    arrow((28.0, 78.0), (31.5, 78.0))
    arrow((59.2, 79.0), (64.3, 78.0), connection="arc3,rad=-0.10")
    ax.text(
        79.5,
        67.4,
        "noisy observations stored for Phase 2;\n"
        "not used in forward physics",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#2A6F66",
        style="italic",
        linespacing=1.2,
    )
    arrow((45.5, 70.2), (45.5, 56.2))
    arrow((59.2, 48.5), (62.5, 48.5))
    # Route reference heights below the drift block so the visible arrow does
    # not appear to terminate on the wrong processing block.
    ax.plot(
        [14.0, 14.0, 68.0],
        [39.5, 33.6, 33.6],
        color="#444444",
        lw=1.0,
        zorder=1,
    )
    arrow((68.0, 33.6), (68.0, 39.7))
    ax.text(40.0, 34.7, "reference heights", fontsize=7.4, color="#555555", ha="center")
    arrow((75.5, 39.7), (75.5, 26.4))
    arrow((61.0, 18.5), (56.4, 18.5))
    # Route the scan schedule from the protocol to the raster block without
    # crossing the thermal/drift boxes.
    ax.plot(
        [15.5, 15.5, 68.0],
        [71.2, 64.2, 64.2],
        color="#444444",
        lw=1.0,
        linestyle="--",
        zorder=1,
    )
    arrow((68.0, 64.2), (68.0, 55.6), linestyle="--")
    ax.text(42.0, 65.3, "scan timing", fontsize=7.4, color="#555555", ha="center")

    # Phase boundary around the physics chain, with the observation branch outside.
    physics_box = FancyBboxPatch(
        (0.8, 24.5),
        61.0,
        65.0,
        boxstyle="round,pad=0.5,rounding_size=1.2",
        linewidth=1.1,
        edgecolor="#2B7BBA",
        facecolor="none",
        linestyle=(0, (4, 3)),
        zorder=0,
    )
    ax.add_patch(physics_box)
    ax.text(
        1.7,
        87.5,
        "Forward physics uses only true thermal states",
        fontsize=8.2,
        color="#2B7BBA",
        fontweight="bold",
        ha="left",
    )

    ax.text(
        50,
        97.5,
        "Phase 1 forward digital twin: protocol → thermal dynamics → drift → raster image",
        ha="center",
        va="top",
        fontsize=14.5,
        fontweight="bold",
    )
    ax.text(
        50,
        93.4,
        "Two independent protocols (fast and slow heating) share the same instrument, surface, and scan settings",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#444444",
    )
    # Small legend for line meaning.
    handles = [
        Line2D([0], [0], color="#444444", lw=1.2, label="forward data flow"),
        Line2D([0], [0], color="#444444", lw=1.2, linestyle="--", label="observation/timing support"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.0)
    return save_figure(fig, path, save_svg=save_svg)


def fig_temperature_programs(
    fast: ProtocolRun,
    slow: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 2: synthetic temperature programs with stage and scan annotations."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

    # (a) Stage-annotated fast protocol.
    ax = axes[0]
    program = fast.program
    for phase in ("heating", "holding", "cooling", "recovery"):
        start, end = program.phase_interval(phase)
        ax.axvspan(start, end, color=STAGE_COLORS[phase], alpha=0.22, lw=0.0, zorder=0)
        ax.text(
            0.5 * (start + end),
            program.target_temperature_C + 0.7,
            phase.capitalize(),
            ha="center",
            va="bottom",
            fontsize=8.1,
            color="#333333",
        )
    times = fast.thermal_main.time_s
    ax.plot(times, fast.thermal_main.stage_temperature_C, color="black", lw=1.6)
    _scan_shade(ax, fast, color="0.25", alpha=0.22)
    ax.set_xlim(0, program.total_duration_s)
    ax.set_ylim(program.initial_temperature_C - 1.0, program.target_temperature_C + 3.3)
    ax.set_xlabel("Absolute experimental time (s)")
    ax.set_ylabel("Stage temperature (°C)")
    ax.set_title("(a) Fast-heating program with annotated stages")
    ax.text(
        fast.scan.scan_start_time_s + 0.5 * fast.scan.config.frame_time_s,
        27.2,
        "isothermal hold / scan",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.5,
        color="#333333",
    )

    # (b) Both protocols on an absolute-time axis.
    ax = axes[1]
    for run, color, label, hatch in (
        (fast, FAST_COLOR, "Fast heating", "///"),
        (slow, SLOW_COLOR, "Slow heating", "xxx"),
    ):
        ax.plot(
            run.thermal_main.time_s,
            run.thermal_main.stage_temperature_C,
            color=color,
            lw=1.7,
            label=label,
        )
        ax.axvspan(
            run.scan.scan_start_time_s,
            run.scan.scan_end_time_s,
            facecolor=color,
            edgecolor=color,
            alpha=0.14,
            hatch=hatch,
            lw=0.0,
            label=f"{label} scan window",
        )
    ax.set_xlim(0, max(fast.program.total_duration_s, slow.program.total_duration_s))
    ax.set_ylim(fast.program.initial_temperature_C - 1.0, fast.program.target_temperature_C + 1.8)
    ax.set_xlabel("Absolute experimental time (s)")
    ax.set_ylabel("Stage temperature (°C)")
    ax.set_title("(b) Protocol comparison and scan windows")
    ax.legend(loc="lower right", frameon=False, ncol=2)
    return save_figure(fig, path, save_svg=save_svg)


def _six_state_axes() -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True, constrained_layout=True)
    return fig, axes


def fig_six_state_thermal(
    fast: ProtocolRun,
    slow: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 3: six-state thermal response for fast and slow heating."""
    set_publication_style()
    fig, axes = _six_state_axes()
    for ax, run, panel in zip(axes, (fast, slow), ("(a) Fast heating", "(b) Slow heating")):
        t = run.thermal_main.time_s
        _scan_shade(ax, run, color="0.15", alpha=0.10, label="scan window")
        ax.plot(t, run.thermal_main.stage_temperature_C, color="black", lw=1.4, ls="--", label=r"$T_{\mathrm{stage}}$")
        for idx, color in enumerate(HOLDER_COLORS):
            ax.plot(
                t,
                run.thermal_main.temperatures_C[:, idx],
                color=color,
                lw=1.25,
                label=f"T{idx + 1} {['NW','NE','SW','SE'][idx]} holder",
            )
        ax.plot(t, run.thermal_main.frame_temperature_C, color=FRAME_COLOR, lw=1.4, label="T5 frame")
        ax.plot(t, run.thermal_main.scanner_temperature_C, color=SCANNER_COLOR, lw=1.4, label="T6 scanner")
        ax.axhline(run.instrument.thermal.ambient_temperature_C, color="0.45", lw=0.7, ls=":")
        ax.set_xlim(0, run.program.total_duration_s)
        ax.set_xlabel("Absolute experimental time (s)")
        ax.set_title(panel)
        ax.set_ylabel("Temperature (°C)")
    axes[0].legend(loc="lower right", frameon=False, ncol=2, fontsize=7.3)
    fig.suptitle("Six-state reduced-order thermal response", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def _draw_sensor_schematic(ax: plt.Axes, run: ProtocolRun) -> None:
    ax.set_xlim(-0.15, 1.35)
    ax.set_ylim(-0.18, 1.28)
    ax.set_aspect("equal")
    ax.axis("off")
    holder = Rectangle((0, 0), 1, 1, facecolor="#EEF4F8", edgecolor="#333333", lw=1.4)
    ax.add_patch(holder)
    ax.text(0.5, 0.52, "sample holder\n(conceptual top view)", ha="center", va="center", fontsize=8.1, color="#555555")
    ax.annotate(
        "",
        xy=(1.15, 0.0),
        xytext=(0.95, 0.0),
        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.0),
    )
    ax.text(1.13, -0.10, "East (+X)", ha="center", va="top", fontsize=7.5)
    ax.annotate(
        "",
        xy=(0.0, 1.15),
        xytext=(0.0, 0.95),
        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.0),
    )
    ax.text(0.0, 1.18, "North (+Y)", ha="left", va="bottom", fontsize=7.5)
    region_names = ("T1 NW", "T2 NE", "T3 SW", "T4 SE")
    for idx, (name, color) in enumerate(zip(SENSOR_NAMES, HOLDER_COLORS)):
        px, py = SENSOR_POSITIONS_NORMALIZED[name]
        # Place the markers just inside the holder corners.
        x = 0.10 + 0.80 * px
        y = 0.10 + 0.80 * py
        ax.plot(x, y, marker="o", ms=8.0, color=color, markeredgecolor="white", markeredgewidth=1.1, zorder=4)
        ha = "left" if px > 0.5 else "right"
        dx = 0.035 if px > 0.5 else -0.035
        va = "bottom" if py > 0.5 else "top"
        dy = 0.035 if py > 0.5 else -0.035
        ax.text(
            x + dx,
            y + dy,
            f"Y{idx + 1}\n{region_names[idx]}",
            ha=ha,
            va=va,
            fontsize=7.4,
            color="#333333",
        )
    ax.set_title("(a) Sensor placement (schematic)", loc="left")


def fig_virtual_sensors(
    run: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 4: virtual sensor measurements, residuals, and zoom."""
    set_publication_style()
    fig = plt.figure(figsize=(13.2, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.65], height_ratios=[0.9, 1.0])
    ax_schematic = fig.add_subplot(gs[0, 0])
    ax_trace = fig.add_subplot(gs[0, 1])
    ax_resid = fig.add_subplot(gs[1, 0])
    ax_zoom = fig.add_subplot(gs[1, 1])
    _draw_sensor_schematic(ax_schematic, run)

    times = run.sensors.times_s
    true = run.sensors.true_temperatures_C
    measured = run.sensors.measurements_C
    for idx, color in enumerate(HOLDER_COLORS):
        label = SENSOR_LABELS[idx]
        ax_trace.plot(times, true[:, idx], color=color, lw=0.9, ls="--", alpha=0.9)
        ax_trace.plot(times, measured[:, idx], color=color, lw=0.9, alpha=0.9, label=label)
    handles = [
        Line2D([0], [0], color="black", lw=0.9, ls="--", label="true $T_i(t)$"),
        Line2D([0], [0], color="black", lw=0.9, ls="-", label="noisy $y_i(t)$"),
    ] + [Line2D([0], [0], color=color, lw=1.2, label=label) for color, label in zip(HOLDER_COLORS, SENSOR_LABELS)]
    ax_trace.legend(handles=handles, ncol=2, frameon=False, loc="lower right", fontsize=7.2)
    ax_trace.set_xlabel("Absolute experimental time (s)")
    ax_trace.set_ylabel("Temperature (°C)")
    ax_trace.set_title("(b) True temperatures and noisy virtual readings")
    _scan_shade(ax_trace, run, color="0.1", alpha=0.10)
    ax_trace.set_xlim(0, run.program.total_duration_s)

    residuals = run.sensors.residuals_C
    for idx, color in enumerate(HOLDER_COLORS):
        ax_resid.plot(times, residuals[:, idx], color=color, lw=0.8, label=SENSOR_LABELS[idx])
    sigma = run.instrument.sensors.noise_std_C
    for sign in (-1.0, 1.0):
        ax_resid.axhline(sign * sigma, color="0.25", lw=0.8, ls=":")
    ax_resid.axhline(0.0, color="0.25", lw=0.7)
    ax_resid.set_xlabel("Absolute experimental time (s)")
    ax_resid.set_ylabel("Measurement residual $y_i-T_i$ (°C)")
    ax_resid.set_title("(c) Measurement noise and bias check")
    ax_resid.set_xlim(0, run.program.total_duration_s)
    ax_resid.legend(ncol=2, frameon=False, fontsize=7.0, loc="upper right")

    # Zoom around the scan onset.  The four sensors are separated by small
    # constant vertical offsets that are explicitly stated in the legend.
    scan_start = run.scan.scan_start_time_s
    zoom_lo = scan_start
    zoom_hi = min(scan_start + 30.0, run.program.total_duration_s)
    mask = (times >= zoom_lo) & (times <= zoom_hi)
    all_values = np.concatenate([true[mask].ravel(), measured[mask].ravel()])
    span = max(0.35, float(np.percentile(all_values, 99) - np.percentile(all_values, 1)) * 0.35)
    middle = 0.5 * (float(np.percentile(all_values, 1)) + float(np.percentile(all_values, 99)))
    # Show the four sensors with a small vertical offset only for visual
    # separation; the offset is stated explicitly.
    for idx, color in enumerate(HOLDER_COLORS):
        offset = (1.5 - idx) * span * 0.55
        ax_zoom.plot(
            times[mask],
            measured[mask, idx] + offset,
            color=color,
            lw=0.8,
            label=f"Y{idx + 1} + {offset:+.2f} °C",
        )
        ax_zoom.plot(times[mask], true[mask, idx] + offset, color=color, lw=0.9, ls="--", alpha=0.9)
    ax_zoom.set_xlim(zoom_lo, zoom_hi)
    ax_zoom.set_xlabel("Absolute experimental time (s)")
    ax_zoom.set_ylabel("Temperature (°C, vertically offset)")
    ax_zoom.set_title("(d) Scan-onset zoom (small offsets aid comparison)")
    ax_zoom.legend(ncol=2, frameon=False, fontsize=6.8, loc="lower right")
    ax_zoom.text(
        0.02,
        0.98,
        "dashed: true; solid/dots: measured",
        transform=ax_zoom.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#333333",
    )
    fig.suptitle("Virtual temperature sensors: true states versus noisy observations", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def fig_thermal_modes(
    run: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 5: mean, directional, and hidden thermal modes."""
    set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)
    t = run.thermal_main.time_s
    ambient = run.instrument.thermal.ambient_temperature_C

    ax = axes[0]
    _hold_shade(ax, run, label="isothermal hold")
    _scan_shade(ax, run, label="scan window")
    ax.plot(t, run.thermal_main.stage_temperature_C, color="black", ls="--", lw=1.2, label=r"$T_{\mathrm{stage}}$")
    ax.plot(t, run.thermal_main.holder_mean_C, color=FAST_COLOR, lw=1.6, label=r"$T_{\mathrm{mean}}$")
    ax.set_xlim(0, run.program.total_duration_s)
    ax.set_xlabel("Absolute experimental time (s)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("(a) Mean holder temperature")
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)

    ax = axes[1]
    _scan_shade(ax, run)
    ax.plot(t, run.thermal_main.temperature_difference_EW_K, color="#0072B2", lw=1.4, label=r"$\Delta T_{\mathrm{EW}}$")
    ax.plot(t, run.thermal_main.temperature_difference_NS_K, color="#D55E00", lw=1.4, label=r"$\Delta T_{\mathrm{NS}}$")
    ax.axhline(0.0, color="0.35", lw=0.7)
    ax.set_xlim(0, run.program.total_duration_s)
    ax.set_xlabel("Absolute experimental time (s)")
    ax.set_ylabel("Directional temperature difference (K)")
    ax.set_title("(b) East–west and north–south modes")
    ax.legend(loc="upper right", frameon=False, fontsize=7.8)

    ax = axes[2]
    _scan_shade(ax, run)
    ax.plot(t, run.thermal_main.frame_temperature_C, color=FRAME_COLOR, lw=1.4, label=r"$T_{\mathrm{frame}}$")
    ax.plot(t, run.thermal_main.scanner_temperature_C, color=SCANNER_COLOR, lw=1.4, label=r"$T_{\mathrm{scanner}}$")
    ax.axhline(ambient, color="0.35", lw=0.7, ls=":", label=r"$T_{\mathrm{ambient}}$")
    ax.set_xlim(0, run.program.total_duration_s)
    ax.set_xlabel("Absolute experimental time (s)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("(c) Hidden frame and scanner states")
    ax.legend(loc="lower right", frameon=False, fontsize=7.4)
    fig.suptitle("Thermal mode evolution for the fast-heating protocol", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def fig_xyz_drift(
    run: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 6: absolute XYZ drift and velocity with hold/scan highlighting."""
    set_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True, constrained_layout=True)
    t = run.drift.time_s
    labels = ("X", "Y", "Z")
    for col, axis in enumerate(labels):
        ax = axes[0, col]
        _hold_shade(ax, run)
        _scan_shade(ax, run)
        ax.plot(t, run.drift.displacement_nm[:, col], color=HOLDER_COLORS[col], lw=1.5)
        ax.axhline(0.0, color="0.35", lw=0.6)
        ax.set_ylabel(f"Drift $d_{{{axis.lower()}}}$ (nm)")
        ax.set_title(f"Absolute displacement: {axis}")
        ax.set_xlim(0, run.program.total_duration_s)
        ax = axes[1, col]
        _hold_shade(ax, run)
        _scan_shade(ax, run)
        ax.plot(t, run.drift.velocity_nm_s[:, col], color=HOLDER_COLORS[col], lw=1.35)
        ax.axhline(0.0, color="0.35", lw=0.6)
        ax.set_xlabel("Absolute experimental time (s)")
        ax.set_ylabel(f"Velocity $v_{{{axis.lower()}}}$ (nm/s)")
        ax.set_title(f"Instantaneous velocity: {axis}")
    handles = [
        Patch(facecolor="#F0E442", alpha=0.25, label="isothermal hold"),
        Patch(facecolor="0.35", alpha=0.25, hatch="////", label="scan window"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False,
        fontsize=8.0,
    )
    fig.suptitle("Thermo-mechanical XYZ drift and instantaneous velocity", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def fig_drift_decomposition(
    run: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 7: thermal-mode contributions to each displacement axis."""
    set_publication_style()
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 9.1), sharex=True, constrained_layout=True)
    t = run.drift.time_s
    for axis_idx, (axis, ax) in enumerate(zip(("X", "Y", "Z"), axes)):
        _scan_shade(ax, run)
        for mode_idx, (mode, label, color) in enumerate(zip(MODE_NAMES, MODE_LABELS, MODE_COLORS)):
            ax.plot(
                t,
                run.drift.mode_contributions_nm[:, axis_idx, mode_idx],
                color=color,
                lw=1.05,
                label=label,
            )
        ax.plot(t, run.drift.displacement_nm[:, axis_idx], color="black", lw=1.3, label="total")
        ax.axhline(0.0, color="0.35", lw=0.6)
        ax.set_ylabel(f"Contribution to $d_{{{axis.lower()}}}$ (nm)")
        ax.set_title(f"Axis {axis}")
        ax.set_xlim(0, run.program.total_duration_s)
        ax.set_xlabel("Absolute experimental time (s)")
        if axis_idx == 2:
            ax.legend(loc="best", frameon=False, ncol=3, fontsize=7.5)
    fig.suptitle(
        "Thermo-mechanical decomposition: $d(t)=B\\,\\theta(t)$ (fast heating)",
        fontsize=13.0,
        fontweight="bold",
    )
    return save_figure(fig, path, save_svg=save_svg)


def _draw_trace_trajectories(
    ax: plt.Axes,
    run: ProtocolRun,
    *,
    max_lines: int | None = None,
    alpha_nominal: float = 0.28,
    alpha_actual: float = 0.75,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    scan = run.scan
    n_y, n_x = scan.acquisition_time_s.shape
    line_indices = np.arange(n_y)
    if max_lines is not None:
        stride = max(1, int(np.ceil(n_y / max_lines)))
        line_indices = line_indices[::stride]
    norm = plt.Normalize(0.0, run.scan.scan_end_time_s - run.scan.scan_start_time_s)
    cmap = plt.get_cmap("viridis")
    for row in line_indices:
        ax.plot(
            scan.x_nominal_nm[row],
            scan.y_nominal_nm[row],
            color="0.55",
            lw=0.45,
            ls="--",
            alpha=alpha_nominal,
            zorder=1,
        )
        row_times = scan.acquisition_time_s[row] - scan.scan_start_time_s
        t_mid = 0.5 * (float(np.min(row_times)) + float(np.max(row_times)))
        color = cmap(norm(t_mid))
        ax.plot(
            scan.x_actual_nm[row],
            scan.y_actual_nm[row],
            color=color,
            lw=0.65,
            alpha=alpha_actual,
            zorder=2,
        )
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Sample X (nm)")
    ax.set_ylabel("Sample Y (nm)")


def fig_raster_distortion(
    run: ProtocolRun,
    path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """Figure 8: nominal versus actual spatial sampling trajectories."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.0), constrained_layout=True)

    ax = axes[0]
    _draw_trace_trajectories(ax, run, max_lines=16)
    ax.set_title("(a) Nominal (gray dashed) and actual (colored) trace lines")
    sm = plt.cm.ScalarMappable(
        norm=plt.Normalize(0.0, run.scan.scan_end_time_s - run.scan.scan_start_time_s),
        cmap="viridis",
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Time since scan start (s)")
    ax.set_xlim(0, run.surface.fov_width_nm)
    ax.set_ylim(0, run.surface.fov_height_nm)
    legend_handles = [
        Line2D([0], [0], color="0.55", lw=0.8, ls="--", label="nominal sampling path"),
        Line2D([0], [0], color="#2b7bba", lw=1.1, label="actual sampling path"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=7.3)

    ax = axes[1]
    scan = run.scan
    # Zoom into a region where the drift vector field is well resolved and
    # show every fourth acquisition point; arrows are magnified 10x.
    x0, x1 = 0.0, 260.0
    y0, y1 = 0.0, 260.0
    sel_y = np.arange(0, scan.config.n_y, 12)
    sel_x = np.arange(0, scan.config.n_x, 12)
    X = scan.x_nominal_nm[np.ix_(sel_y, sel_x)]
    Y = scan.y_nominal_nm[np.ix_(sel_y, sel_x)]
    drift_subset = scan.drift_nm[np.ix_(sel_y, sel_x)]
    U = drift_subset[..., 0]
    V = drift_subset[..., 1]
    ax.quiver(
        X,
        Y,
        U,
        V,
        angles="xy",
        scale_units="xy",
        scale=0.5,
        width=0.0028,
        color="#D55E00",
        alpha=0.78,
        label="lateral drift (magnified 2×)",
    )
    ax.scatter(X, Y, s=2.0, color="0.35", alpha=0.45, label="nominal pixel positions")
    _draw_trace_trajectories(ax, run, max_lines=4, xlim=(x0, x1), ylim=(y0, y1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_title("(b) Zoomed sampling paths with lateral drift vectors")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0)
    fig.suptitle("Raster-scan distortion: per-pixel sampling versus global translation", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def common_height_limits(runs: Sequence[ProtocolRun]) -> tuple[float, float]:
    """Return one height color range shared by all compared images."""
    arrays: list[np.ndarray] = []
    for run in runs:
        arrays.extend(
            [
                run.scan.reference_height_nm,
                run.scan.image_xy_nm,
                run.scan.image_z_nm,
                run.scan.image_xyz_nm,
            ]
        )
    all_values = np.concatenate([array[np.isfinite(array)].ravel() for array in arrays])
    return float(np.min(all_values)), float(np.max(all_values))


def _plot_height_map(
    ax: plt.Axes,
    height_nm: np.ndarray,
    run: ProtocolRun,
    title: str,
    *,
    vmin: float,
    vmax: float,
) -> Any:
    image = ax.imshow(
        height_nm,
        origin="lower",
        extent=(0.0, run.surface.fov_width_nm, 0.0, run.surface.fov_height_nm),
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    return image


def fig_height_maps(
    run: ProtocolRun,
    path: str | Path,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    save_svg: bool = False,
) -> Path:
    """Figure 9: reference, XY-only, Z-only, and combined distorted images."""
    set_publication_style()
    if vmin is None or vmax is None:
        vmin, vmax = common_height_limits([run])
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.35), constrained_layout=True)
    _plot_height_map(axes[0], run.scan.reference_height_nm, run, "(a) Reference", vmin=vmin, vmax=vmax)
    _plot_height_map(axes[1], run.scan.image_xy_nm, run, "(b) XY drift only", vmin=vmin, vmax=vmax)
    _plot_height_map(axes[2], run.scan.image_z_nm, run, "(c) Z drift only", vmin=vmin, vmax=vmax)
    image = _plot_height_map(axes[3], run.scan.image_xyz_nm, run, "(d) Combined XYZ drift", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(image, ax=list(axes), pad=0.015, fraction=0.025)
    cbar.set_label("Height (nm)")
    fig.suptitle("AFM height maps: static reference and time-resolved drift distortions", fontsize=13.0, fontweight="bold")
    return save_figure(fig, path, save_svg=save_svg)


def _metrics_table_rows(fast: ProtocolRun, slow: ProtocolRun) -> tuple[list[str], list[list[str]]]:
    def fmt(value: Any, digits: int = 2) -> str:
        if value is None:
            return "—"
        return f"{float(value):.{digits}f}"

    row_labels = [
        "Max |X|, full (nm)",
        "Max |Y|, full (nm)",
        "Max |Z|, full (nm)",
        "Abs. lateral at scan start (nm)",
        "Max intra-scan lateral (nm)",
        "Intra-scan Z range (nm)",
        "Max scan speed (nm/s)",
        "RMSE, combined (nm)",
        "MAE, combined (nm)",
        "SSIM, combined",
        "Mean localization error (nm)",
    ]
    values: list[list[str]] = []
    for run in (fast, slow):
        m = run.metrics
        values.append(
            [
                fmt(m["max_abs_dx_nm_full"]),
                fmt(m["max_abs_dy_nm_full"]),
                fmt(m["max_abs_dz_nm_full"]),
                fmt(m["absolute_lateral_at_scan_start_nm"]),
                fmt(m["max_intra_scan_lateral_displacement_nm"]),
                fmt(m["intra_scan_vertical_range_nm"]),
                fmt(m["max_drift_speed_nm_s_scan"], 3),
                fmt(m["image_metrics"]["combined_xyz"]["rmse_nm"], 3),
                fmt(m["image_metrics"]["combined_xyz"]["mae_nm"], 3),
                fmt(m["image_metrics"]["combined_xyz"]["ssim"], 3),
                fmt(m["feature_localization"]["combined_xyz"]["mean_error_nm"]),
            ]
        )
    return row_labels, values


def fig_protocol_comparison(
    fast: ProtocolRun,
    slow: ProtocolRun,
    path: str | Path,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    save_svg: bool = False,
) -> Path:
    """Figure 10: fast versus slow protocols in absolute and relative time."""
    set_publication_style()
    if vmin is None or vmax is None:
        vmin, vmax = common_height_limits([fast, slow])
    fig = plt.figure(figsize=(15.0, 11.2), constrained_layout=True)
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=[1.0, 1.0, 1.15],
        hspace=0.24,
        wspace=0.22,
    )
    # Row 1: absolute experimental time.
    for col, axis in enumerate(AXIS_NAMES):
        ax = fig.add_subplot(grid[0, col])
        for run, color, style, label in (
            (fast, FAST_COLOR, "-", "Fast heating"),
            (slow, SLOW_COLOR, "--", "Slow heating"),
        ):
            _scan_shade(ax, run, color=color, alpha=0.12, hatch=None)
            ax.plot(
                run.thermal_main.time_s,
                run.drift.displacement_nm[:, col],
                color=color,
                lw=1.3,
                ls=style,
                label=label,
            )
        ax.axhline(0.0, color="0.4", lw=0.6)
        ax.set_title(f"(a{col + 1}) Absolute $d_{{{axis}}}$")
        ax.set_xlabel("Absolute experimental time (s)")
        ax.set_ylabel(f"$d_{{{axis}}}$ (nm)")
        ax.set_xlim(0, max(fast.program.total_duration_s, slow.program.total_duration_s))
        if col == 2:
            ax.legend(loc="best", frameon=False, fontsize=7.0)

    # Row 2: time relative to the beginning of the holding phase.
    hold_start_fast = fast.program.phase_start_time("holding")
    hold_start_slow = slow.program.phase_start_time("holding")
    for col, axis in enumerate(AXIS_NAMES):
        ax = fig.add_subplot(grid[1, col])
        for run, hold_start, color, style, label in (
            (fast, hold_start_fast, FAST_COLOR, "-", "Fast heating"),
            (slow, hold_start_slow, SLOW_COLOR, "--", "Slow heating"),
        ):
            hold_mask = (
                (run.drift.time_s >= hold_start - 1.0e-9)
                & (run.drift.time_s <= hold_start + run.program.holding_duration_s + 1.0e-9)
            )
            t_hold = run.drift.time_s[hold_mask] - hold_start
            relative = relative_drift(
                run.drift, hold_start, run.drift.time_s[hold_mask]
            )
            ax.plot(t_hold, relative[:, col], color=color, lw=1.3, ls=style, label=label)
        # The first half of the hold is the acquisition window for both
        # protocols; shade it so intra-scan and post-scan residual drift can be
        # compared on the same relative-time axis.
        ax.axvspan(
            0.0,
            fast.scan.config.frame_time_s,
            color="0.55",
            alpha=0.13,
            hatch="///",
            lw=0.0,
        )
        ax.axhline(0.0, color="0.4", lw=0.6)
        ax.set_title(f"(b{col + 1}) Holding-relative $\\delta d_{{{axis}}}$")
        ax.set_xlabel("Time since holding start (s)")
        ax.set_ylabel(f"$\\delta d_{{{axis}}}$ (nm)")
        ax.set_xlim(0, max(fast.program.holding_duration_s, slow.program.holding_duration_s))
        if col == 2:
            ax.legend(loc="best", frameon=False, fontsize=7.0)

    # Row 3: height maps and the metric table.
    ax_fast = fig.add_subplot(grid[2, 0])
    _plot_height_map(ax_fast, fast.scan.image_xyz_nm, fast, "(c1) Fast heating, combined XYZ", vmin=vmin, vmax=vmax)
    ax_slow = fig.add_subplot(grid[2, 1])
    image = _plot_height_map(ax_slow, slow.scan.image_xyz_nm, slow, "(c2) Slow heating, combined XYZ", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(image, ax=[ax_fast, ax_slow], pad=0.02, fraction=0.035)
    cbar.set_label("Height (nm)")

    ax_table = fig.add_subplot(grid[2, 2])
    ax_table.axis("off")
    row_labels, values = _metrics_table_rows(fast, slow)
    table_data = [[label, values[0][idx], values[1][idx]] for idx, label in enumerate(row_labels)]
    table = ax_table.table(
        cellText=table_data,
        colLabels=["Metric", "Fast", "Slow"],
        loc="center",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.58, 0.21, 0.21],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    table.scale(1.0, 1.30)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E8EEF5")
            cell.set_text_props(weight="bold")
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.4)
    ax_table.set_title("(c3) Quantitative comparison", loc="left")
    fig.suptitle(
        "Fast versus slow heating: absolute and intra-scan drift, images, and metrics",
        fontsize=13.0,
        fontweight="bold",
    )
    return save_figure(fig, path, save_svg=save_svg)


def _short_sensitivity_parameter(parameter: str) -> str:
    thermal = {
        "tau_holder_1_s": r"$\tau_{h1}$",
        "tau_holder_2_s": r"$\tau_{h2}$",
        "tau_holder_3_s": r"$\tau_{h3}$",
        "tau_holder_4_s": r"$\tau_{h4}$",
        "tau_frame_s": r"$\tau_{\mathrm{frame}}$",
        "tau_scanner_s": r"$\tau_{\mathrm{scanner}}$",
    }
    if parameter in thermal:
        return thermal[parameter]
    if parameter.startswith("B_"):
        parts = parameter.split("_", 2)
        axis = parts[1]
        mode = parts[2]
        mode_short = {
            "holder_mean_perturbation": "mean",
            "east_west_difference": "EW",
            "north_south_difference": "NS",
            "frame_perturbation": "frame",
            "scanner_perturbation": "scanner",
        }.get(mode, mode)
        return f"$B_{{{axis},{mode_short}}}$"
    return parameter


def fig_oat_sensitivity(
    frame,
    category: str,
    path: str | Path,
    *,
    category_label: str,
    save_svg: bool = False,
) -> Path:
    """Supplementary sensitivity figure: max |percent change| for OAT perturbations."""
    set_publication_style()
    metrics = [
        ("max_intra_scan_lateral_displacement_nm_change_percent", "Max intra-scan lateral"),
        ("intra_scan_vertical_range_nm_change_percent", "Intra-scan vertical range"),
        ("image_rmse_nm_change_percent", "Image RMSE, combined"),
    ]
    subset = frame[frame["category"] == category].copy()
    parameters = list(dict.fromkeys(subset["parameter"].tolist()))
    protocols = ["fast_heating", "slow_heating"]
    colors = {"fast_heating": FAST_COLOR, "slow_heating": SLOW_COLOR}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), sharey=False, constrained_layout=True)
    x = np.arange(len(parameters))
    width = 0.38
    for ax, (column, metric_label) in zip(axes, metrics):
        max_abs = (
            subset.groupby(["protocol", "parameter"], sort=False)[column]
            .apply(lambda values: float(np.max(np.abs(values))))
            .reset_index()
        )
        for offset, protocol in zip((-width / 2, width / 2), protocols):
            values = []
            for parameter in parameters:
                row = max_abs[
                    (max_abs["protocol"] == protocol)
                    & (max_abs["parameter"] == parameter)
                ]
                values.append(float(row[column].iloc[0]) if not row.empty else np.nan)
            ax.bar(
                x + offset,
                values,
                width=width,
                color=colors[protocol],
                alpha=0.88,
                label=protocol.replace("_", " "),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([_short_sensitivity_parameter(p) for p in parameters], rotation=55, ha="right", fontsize=7.5)
        ax.set_ylabel("Max |change from baseline| (%)")
        ax.set_title(metric_label)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        f"One-at-a-time sensitivity of {category_label} (±20 % perturbations)",
        fontsize=13.0,
        fontweight="bold",
    )
    return save_figure(fig, path, save_svg=save_svg)


def plot_sensitivity_figures(
    sensitivity_frame,
    output_dir: str | Path,
    *,
    save_svg: bool = False,
) -> dict[str, Path]:
    """Generate Figures S1 and S2 for the two sensitivity-parameter categories."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["figure_S1"] = fig_oat_sensitivity(
        sensitivity_frame,
        "thermal_time_constant",
        output_dir / "figS1_thermal_time_constant_sensitivity.png",
        category_label="thermal time constants",
        save_svg=save_svg,
    )
    paths["figure_S2"] = fig_oat_sensitivity(
        sensitivity_frame,
        "coupling_coefficient",
        output_dir / "figS2_coupling_coefficient_sensitivity.png",
        category_label="thermo-mechanical coupling coefficients",
        save_svg=save_svg,
    )
    return paths


def plot_all_main_figures(
    fast: ProtocolRun,
    slow: ProtocolRun,
    output_dir: str | Path,
    *,
    save_svg: bool = False,
) -> dict[str, Path]:
    """Generate Figures 1-10 and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vmin, vmax = common_height_limits([fast, slow])
    paths: dict[str, Path] = {}
    paths["figure_01"] = fig_architecture(
        output_dir / "fig01_digital_twin_architecture.png", save_svg=save_svg
    )
    paths["figure_02"] = fig_temperature_programs(
        fast,
        slow,
        output_dir / "fig02_temperature_programs.png",
        save_svg=save_svg,
    )
    paths["figure_03"] = fig_six_state_thermal(
        fast, slow, output_dir / "fig03_six_state_thermal_response.png", save_svg=save_svg
    )
    paths["figure_04"] = fig_virtual_sensors(
        fast, output_dir / "fig04_virtual_temperature_sensors.png", save_svg=save_svg
    )
    paths["figure_05"] = fig_thermal_modes(
        fast, output_dir / "fig05_thermal_modes.png", save_svg=save_svg
    )
    paths["figure_06"] = fig_xyz_drift(
        fast, output_dir / "fig06_xyz_drift.png", save_svg=save_svg
    )
    paths["figure_07"] = fig_drift_decomposition(
        fast, output_dir / "fig07_thermo_mechanical_decomposition.png", save_svg=save_svg
    )
    paths["figure_08"] = fig_raster_distortion(
        fast, output_dir / "fig08_raster_scan_distortion.png", save_svg=save_svg
    )
    paths["figure_09"] = fig_height_maps(
        fast,
        output_dir / "fig09_afm_height_maps.png",
        vmin=vmin,
        vmax=vmax,
        save_svg=save_svg,
    )
    paths["figure_10"] = fig_protocol_comparison(
        fast,
        slow,
        output_dir / "fig10_protocol_comparison.png",
        vmin=vmin,
        vmax=vmax,
        save_svg=save_svg,
    )
    return paths
