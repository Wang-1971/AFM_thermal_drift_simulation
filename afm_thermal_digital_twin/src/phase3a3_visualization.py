"""Publication-quality Phase 3A.3 figures (300 dpi PNG + SVG)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .phase3a3_analysis import benefit_summary
from .phase3a3_config import load_phase3a3_config


def _save(fig: plt.Figure, out: Path, name: str) -> dict[str, str]:
    png = out / f"{name}.png"
    svg = out / f"{name}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return {"file": png.name, "svg": svg.name}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def make_phase3a3_figures(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config = load_phase3a3_config(root)
    stats = root / "results" / "phase3a3" / "statistics"
    figure_dir = root / "results" / "phase3a3" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_json(stats / "statistics_summary.json")
    decision = _load_json(stats / "decision.json")
    risk = pd.read_csv(stats / "development_risk_coverage.csv")
    frozen = _load_json(stats / "evaluation_frozen_point.json")
    accepted = _load_json(stats / "accepted_window.json")
    sensitivity = _load_json(stats / "instrument_protocol_sensitivity.json")
    safety = pd.read_csv(stats / "safety_summary.csv")
    safety_detail = _load_json(stats / "safety_detailed.json")
    secondary = pd.read_csv(stats / "secondary_comparisons.csv")
    f1_default = _load_json(stats / "f1_default_evidence.json")
    primary = pd.read_csv(stats / "primary_group_improvements.csv")
    primary_f3 = pd.read_csv(stats / "primary_f3_group_improvements.csv")
    evaluation = pd.read_csv(
        root / "results" / "phase3a3" / "evaluation" / "evaluation_metrics.csv"
    )
    candidate = str(summary["selected_candidate"])
    outputs: list[dict[str, str]] = []

    # 1. Development risk-coverage and evaluation frozen point.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    diag_sets = [
        ("f1_innovation_p_value", "F1 innovation p", axes[0]),
        ("prior_z", "prior z", axes[1]),
        ("conditional_se_a", "conditional SE", axes[1]),
        ("latest_release_age_s", "release age", axes[1]),
    ]
    for diagnostic, label, ax in diag_sets:
        rows = risk[risk["diagnostic"] == diagnostic].sort_values("coverage")
        if rows.empty:
            continue
        ax.plot(
            rows["coverage"],
            rows["mean_error_nm"],
            marker="o",
            ms=3,
            label=label,
        )
    for ax in axes:
        if np.isfinite(frozen.get("coverage", float("nan"))):
            ax.scatter(
                [float(frozen["coverage"])],
                [float(frozen["accepted_error_nm"])],
                marker="*",
                s=110,
                color="black",
                zorder=5,
                label="frozen evaluation point",
            )
        ax.set_xlabel("Coverage (accepted fraction)")
        ax.set_ylabel("Mean pixel-time XY RMSE (nm)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    axes[0].set_title("(a) Acceptance risk versus coverage")
    axes[1].set_title("(b) Multi-diagnostic risk-coverage")
    fig.suptitle("Phase 3A.3 development risk-coverage; evaluation shown only at the frozen point", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_01_development_risk_coverage"))

    # 2. Group-level paired primary improvement.
    merged = primary.merge(
        primary_f3[["group_id", "improvement_nm"]],
        on="group_id",
        suffixes=("_candidate", "_f3"),
    ).sort_values("improvement_nm_candidate")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].bar(
        np.arange(len(merged)),
        merged["improvement_nm_candidate"],
        color="#1f77b4",
        label=f"{candidate} vs F1",
    )
    axes[0].plot(
        np.arange(len(merged)),
        merged["improvement_nm_f3"],
        "o",
        ms=3,
        color="#d62728",
        label="F3 vs F1",
    )
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Independent groups (sorted by candidate improvement)")
    axes[0].set_ylabel("Paired improvement (nm)")
    axes[0].set_title("(a) Primary run-to-run, frame")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)
    diff = merged["improvement_nm_candidate"] - merged["improvement_nm_f3"]
    axes[1].hist(diff, bins=15, color="#7f7f7f", alpha=0.8)
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Candidate minus F3 group improvement (nm)")
    axes[1].set_ylabel("Groups")
    axes[1].set_title("(b) New gate versus original F3")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.3 independent group-level paired benefit", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_02_group_paired_benefit"))

    # 3. Change type and measurement mode.
    scenario_rows = [
        ("primary", "primary", "primary"),
        ("run_to_run_aux_point", "auxiliary", "run_to_run"),
        ("slow_nominal_frame", "primary", "slow"),
        ("abrupt_pre_nominal_frame", "primary", "abrupt pre"),
        ("abrupt_post_nominal_frame", "primary", "abrupt post"),
    ]
    candidate_rows = []
    for name, measurement, label in scenario_rows:
        if name == "primary":
            row = summary["primary"]["summary"]
        else:
            candidate_rows.append(secondary[secondary["secondary_name"] == name].iloc[0].to_dict())
            continue
        candidate_rows.append({**row, "label": label})
    if "primary" not in [str(row.get("label", "")) for row in candidate_rows]:
        candidate_rows.insert(
            0,
            {
                **summary["primary"]["summary"],
                "label": "primary",
                "measurement": "primary",
                "category": "run_to_run",
            },
        )
    # Normalize to a consistent plotting frame.
    rows = []
    for item in candidate_rows:
        label = str(item.get("label", item.get("secondary_name", "")))
        label = {
            "primary": "primary frame",
            "run_to_run_aux_point": "auxiliary point",
            "slow_nominal_frame": "slow",
            "abrupt_pre_nominal_frame": "abrupt pre",
            "abrupt_post_nominal_frame": "abrupt post",
        }.get(label, label)
        rows.append(
            {
                "label": label,
                "mean": float(item.get("mean_improvement_nm", float("nan"))),
                "low": float(item.get("group_ci_low_nm", float("nan"))),
                "high": float(item.get("group_ci_high_nm", float("nan"))),
            }
        )
    frame = pd.DataFrame(rows).drop_duplicates("label", keep="first")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    y = np.arange(len(frame))
    ax.barh(y, frame["mean"], color="#1f77b4", label=f"{candidate} vs F1")
    ax.errorbar(
        frame["mean"],
        y,
        xerr=[
            frame["mean"] - frame["low"],
            frame["high"] - frame["mean"],
        ],
        fmt="none",
        ecolor="black",
        capsize=2,
    )
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(frame["label"])
    ax.set_xlabel("Mean paired improvement (nm)")
    ax.set_title("Phase 3A.3 change type and measurement mode")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A3_03_change_type_measurement_mode"))

    # 4. Safety controls and true-base gaps.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    labels = safety["safety_layer"].astype(str).tolist()
    means = safety["mean_degradation_nm"].to_numpy(dtype=float)
    y = np.arange(len(labels))
    ci_low = []
    ci_high = []
    for layer in labels:
        detail = safety_detail.get(layer, {})
        cvf = detail.get("candidate_vs_f1", {})
        ci_low.append(float(cvf.get("degradation_ci_low_nm", np.nan)))
        ci_high.append(float(cvf.get("degradation_ci_high_nm", np.nan)))
    axes[0].barh(y, means, color=["#1f77b4" if v <= 0.05 else "#d62728" for v in means])
    axes[0].errorbar(
        means,
        y,
        xerr=[
            means - np.asarray(ci_low),
            np.asarray(ci_high) - means,
        ],
        fmt="none",
        ecolor="black",
        capsize=2,
    )
    axes[0].axvline(0.05, color="#d62728", ls="--", lw=1.0, label="0.05 nm limit")
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Mean degradation vs F1 (nm)")
    axes[0].set_title("(a) Candidate safety layers")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="x", alpha=0.25)
    width = 0.36
    f1_gap = safety["f1_vs_base_gap_nm"].to_numpy(dtype=float)
    cand_gap = safety["candidate_vs_base_gap_nm"].to_numpy(dtype=float)
    axes[1].bar(y - width / 2, f1_gap, width=width, label="F1 vs true base")
    axes[1].bar(y + width / 2, cand_gap, width=width, label=f"{candidate} vs true base")
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(y)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Mean error gap (nm)")
    axes[1].set_title("(b) Reference gap to true matched base")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.3 matched, weak, and stable-nominal safety", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_04_safety_controls"))

    # 5. Instrument/protocol sensitivity.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    loo = sensitivity.get("leave_one_out", {})
    instruments = loo.get("instruments", {})
    protocols = loo.get("protocols", {})
    full_mean = float(sensitivity.get("primary_group_frame", {}).get("mean_improvement_nm", np.nan))
    names = [f"leave out {k}" for k in instruments]
    values = list(instruments.values())
    axes[0].bar(np.arange(len(names)), values, color="#1f77b4")
    axes[0].axhline(full_mean, color="black", ls="--", lw=1.0, label="full mean")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(np.arange(len(names)))
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    axes[0].set_ylabel("Mean improvement (nm)")
    axes[0].set_title("(a) Leave-one-instrument")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)
    pnames = [f"leave out {k}" for k in protocols]
    axes[1].bar(np.arange(len(pnames)), list(protocols.values()), color="#ff7f0e")
    axes[1].axhline(full_mean, color="black", ls="--", lw=1.0, label="full mean")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(np.arange(len(pnames)))
    axes[1].set_xticklabels(pnames, rotation=30, ha="right", fontsize=7)
    axes[1].set_ylabel("Mean improvement (nm)")
    axes[1].set_title("(b) Leave-one-program")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.3 instrument and program sensitivity (programs fixed)", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_05_instrument_protocol_sensitivity"))

    # 6. Accepted subset, fallback, and F3 comparison.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    if accepted.get("candidate_acceptance_rate", None) is not None and np.isfinite(accepted.get("candidate_acceptance_rate", np.nan)):
        rates = {
            "candidate": float(accepted["candidate_acceptance_rate"]),
            "F3": float(accepted["f3_acceptance_rate"]),
        }
        axes[0].bar(list(rates.keys()), list(rates.values()), color=["#1f77b4", "#7f7f7f"])
        axes[0].set_ylabel("Acceptance rate")
        axes[0].set_title("(a) Acceptance with denominator")
        axes[0].grid(axis="y", alpha=0.25)
        acc = accepted["accepted"]
        ax2 = axes[1]
        names = ["candidate", "F1", "F3"]
        vals = [
            float(acc.get("mean_candidate_rmse_nm", np.nan)),
            float(acc.get("mean_f1_rmse_nm", np.nan)),
            float(acc.get("mean_f3_rmse_nm", np.nan)),
        ]
        ax2.bar(names, vals, color=["#1f77b4", "#2ca02c", "#ff7f0e"])
        ax2.set_ylabel("Mean pixel-time XY RMSE (nm)")
        ax2.set_title("(b) Same accepted windows")
        ax2.grid(axis="y", alpha=0.25)
    else:
        axes[0].text(0.5, 0.5, "No candidate update window (F1 frozen)", ha="center", va="center")
        axes[1].text(0.5, 0.5, "Not applicable", ha="center", va="center")
    fig.suptitle("Phase 3A.3 accepted subset and fallback", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_06_accepted_subset"))

    # 7. Gate diagnostics.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    cand = evaluation[evaluation["strategy"] == "F3_prior_gate"]
    if candidate == "F1_prior":
        cand = evaluation[evaluation["strategy"] == "F3_online_prior"]
    for role, marker in (("primary", "o"), ("auxiliary", "^")):
        subset = cand[cand["measurement_role"] == role]
        if subset.empty:
            continue
        accepted_mask = ~subset["fallback"].astype(bool)
        axes[0].scatter(
            subset.loc[accepted_mask, "prior_z"],
            subset.loc[accepted_mask, "f1_innovation_p_value"],
            s=10,
            marker=marker,
            alpha=0.6,
            label=f"{role} accepted",
        )
        axes[0].scatter(
            subset.loc[~accepted_mask, "prior_z"],
            subset.loc[~accepted_mask, "f1_innovation_p_value"],
            s=10,
            marker=marker,
            facecolors="none",
            edgecolors="0.5",
            alpha=0.4,
            label=f"{role} rejected",
        )
    axes[0].set_yscale("log")
    axes[0].axhline(0.05, color="#d62728", ls="--", lw=1.0)
    axes[0].set_xlabel("Prior z")
    axes[0].set_ylabel("F1 innovation p-value")
    axes[0].set_title("(a) Gate consistency diagnostics")
    axes[0].legend(fontsize=5)
    axes[0].grid(alpha=0.25)
    for role, color in (("primary", "#1f77b4"), ("auxiliary", "#ff7f0e")):
        subset = cand[cand["measurement_role"] == role]
        if subset.empty:
            continue
        axes[1].hist(
            subset["f1_innovation_dof"].dropna(),
            bins=20,
            alpha=0.6,
            color=color,
            label=role,
        )
    axes[1].set_xlabel("F1 innovation dof")
    axes[1].set_ylabel("Count")
    axes[1].set_title("(b) Innovation degrees of freedom")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.3 prior-aware gate diagnostics (frame 1 contrast, point auxiliary)", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_07_gate_diagnostics"))

    # 8. Decision evidence categories.
    categories = decision.get("decision_categories", {})
    labels = [
        "F1 suitable default",
        "Update worthwhile",
        "Matched/weak protected",
        "Measurement sufficient",
        "Cross-instrument/program",
        "Further ML justified",
        "Ready for independent validation",
    ]
    keys = list(categories.keys())[:7]
    values = [str(categories[key]) for key in keys]
    colors = {
        "SUPPORTED": "#2ca02c",
        "CONDITIONAL": "#ff7f0e",
        "NOT SUPPORTED": "#d62728",
        "INSUFFICIENT EVIDENCE": "#7f7f7f",
    }
    fig, ax = plt.subplots(figsize=(11.5, 3.5))
    ax.axis("off")
    table = ax.table(
        cellText=[[label, value] for label, value in zip(labels, values)],
        colLabels=["Decision question", "Evidence category"],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)
    for row_index, value in enumerate(values, start=1):
        table[(row_index, 1)].set_facecolor(colors.get(value, "white"))
        table[(row_index, 1)].set_text_props(
            color="white" if value in {"SUPPORTED", "NOT SUPPORTED"} else "black"
        )
    ax.set_title("Phase 3A.3 evidence-based decision", fontsize=10)
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A3_08_decision_evidence"))

    # 9. F1 default evidence: prior calibration vs nominal fallback.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    f1_rows = f1_default.get("f1_vs_f0_stable_levels", {})
    levels = ["matched", "weak", "nominal", "stronger"]
    means = [float(f1_rows.get(level, {}).get("mean_improvement_nm", np.nan)) for level in levels]
    lows = [float(f1_rows.get(level, {}).get("group_ci_low_nm", np.nan)) for level in levels]
    highs = [float(f1_rows.get(level, {}).get("group_ci_high_nm", np.nan)) for level in levels]
    axes[0].bar(levels, means, color="#2ca02c")
    axes[0].errorbar(
        np.arange(len(levels)),
        means,
        yerr=[np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)],
        fmt="none",
        ecolor="black",
        capsize=2,
    )
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_ylabel("Mean improvement F1 vs F0 (nm)")
    axes[0].set_title("(a) F1 prior calibration across stable levels")
    axes[0].grid(axis="y", alpha=0.25)
    base = f1_default.get("f1_vs_true_matched_base", {})
    names = ["F1", "candidate"]
    values = [
        float(base.get("matched", {}).get("mean_gap_nm", np.nan)),
        float(
            safety.loc[safety["safety_layer"] == "stable_matched", "candidate_vs_base_gap_nm"].iloc[0]
            if not safety.empty
            else np.nan
        ),
    ]
    axes[1].bar(names, values, color=["#2ca02c", "#1f77b4"])
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("Mean gap to true matched base (nm)")
    axes[1].set_title("(b) Matched reference gap")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 3A.3 F1 default evidence and reference upper bound", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    outputs.append(_save(fig, figure_dir, "figP3A3_09_f1_default_evidence"))

    # 10. Pixel-equivalent conversion.
    primary_summary = summary["primary"]["summary"]
    mean_nm = float(primary_summary.get("mean_improvement_nm", np.nan))
    fovs = [100.0, 250.0, 500.0, 1000.0]
    pixels = 192.0
    pitch = [fov / pixels for fov in fovs]
    px_improvement = [mean_nm / value for value in pitch]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(fovs, px_improvement, marker="o", color="#1f77b4")
    ax.set_xlabel("Field of view (nm)")
    ax.set_ylabel("Mean pixel-equivalent improvement (px)")
    ax.set_title("Phase 3A.3 pixel-equivalent primary improvement")
    ax.grid(alpha=0.25)
    ax.text(
        0.02,
        0.95,
        "Conversion FOV / n_x; not a registration-accuracy claim.",
        transform=ax.transAxes,
        fontsize=7,
        va="top",
    )
    fig.tight_layout()
    outputs.append(_save(fig, figure_dir, "figP3A3_10_pixel_equivalent"))

    manifest = {
        "phase": "3A.3",
        "synthetic_only": True,
        "sealed_protocols_accessed": False,
        "figures": outputs,
        "note": (
            "Development risk-coverage curves use the pilot; the independent "
            "evaluation is shown only at the frozen operating point. Pixel-equivalent "
            "conversion is not an image-registration accuracy claim."
        ),
    }
    (figure_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
