"""Generate the Markdown report for the predictive drift benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def _row(data: pd.DataFrame, **filters: Any) -> pd.Series:
    mask = pd.Series(True, index=data.index)
    for key, value in filters.items():
        mask = mask & (data[key] == value)
    selected = data[mask]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(selected)}")
    return selected.iloc[0]


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = list(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _change_pct(reference: float, candidate: float) -> float:
    return 100.0 * (reference - candidate) / reference


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def write_report(output_dir: str | Path = "outputs") -> Path:
    output_dir = Path(output_dir)
    trajectory = pd.read_csv(output_dir / "trajectory_results.csv")
    prediction = pd.read_csv(output_dir / "prediction_results.csv")
    pairwise = pd.read_csv(output_dir / "pairwise_results.csv")
    reference = pd.read_csv(output_dir / "reference_convention_results.csv")
    z_channel = pd.read_csv(output_dir / "z_channel_results.csv")

    a30_rigid_adj = _row(trajectory, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="adjacent")
    a30_rigid_glob = _row(trajectory, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all")
    a60_rigid_adj = _row(trajectory, label="A", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="adjacent")
    a60_rigid_glob = _row(trajectory, label="A", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="global_all")
    b30_rigid_adj = _row(trajectory, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="adjacent")
    b30_rigid_glob = _row(trajectory, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all")
    b60_rigid_adj = _row(trajectory, label="B", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="adjacent")
    b60_rigid_glob = _row(trajectory, label="B", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="global_all")

    a30_raster_adj = _row(trajectory, label="A", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.0, method="adjacent")
    a30_raster_glob = _row(trajectory, label="A", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.0, method="global_all")
    a60_raster_adj = _row(trajectory, label="A", mode="raster", frame_time_s=60.0, noise_sigma_nm=0.0, method="adjacent")
    a60_raster_glob = _row(trajectory, label="A", mode="raster", frame_time_s=60.0, noise_sigma_nm=0.0, method="global_all")
    a120_raster_adj = _row(trajectory, label="A", mode="raster", frame_time_s=120.0, noise_sigma_nm=0.0, method="adjacent")
    a120_raster_glob = _row(trajectory, label="A", mode="raster", frame_time_s=120.0, noise_sigma_nm=0.0, method="global_all")
    b30_raster_adj = _row(trajectory, label="B", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.0, method="adjacent")
    b30_raster_glob = _row(trajectory, label="B", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.0, method="global_all")
    b60_raster_adj = _row(trajectory, label="B", mode="raster", frame_time_s=60.0, noise_sigma_nm=0.0, method="adjacent")
    b60_raster_glob = _row(trajectory, label="B", mode="raster", frame_time_s=60.0, noise_sigma_nm=0.0, method="global_all")
    b120_raster_adj = _row(trajectory, label="B", mode="raster", frame_time_s=120.0, noise_sigma_nm=0.0, method="adjacent")
    b120_raster_glob = _row(trajectory, label="B", mode="raster", frame_time_s=120.0, noise_sigma_nm=0.0, method="global_all")

    pred_a30_rigid_adj = _row(prediction, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="adjacent", window="sliding_3", degree=2)
    pred_a30_rigid_glob = _row(prediction, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_a30_rigid_oracle = _row(prediction, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
    pred_b30_rigid_glob = _row(prediction, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_b30_rigid_oracle = _row(prediction, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
    pred_a30_raster_glob = _row(prediction, label="A", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_b30_raster_glob = _row(prediction, label="B", mode="raster", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_a30_grow_glob = _row(prediction, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="growing", degree=2)
    pred_a30_grow_oracle = _row(prediction, label="A", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="oracle", window="growing", degree=2)
    pred_b30_grow_glob = _row(prediction, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window="growing", degree=2)
    pred_b30_grow_oracle = _row(prediction, label="B", mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="oracle", window="growing", degree=2)
    pred_a60_rigid_glob = _row(prediction, label="A", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_b60_rigid_glob = _row(prediction, label="B", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_a60_rigid_oracle = _row(prediction, label="A", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
    pred_b60_rigid_oracle = _row(prediction, label="B", mode="rigid", frame_time_s=60.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
    pred_a120_rigid_glob = _row(prediction, label="A", mode="rigid", frame_time_s=120.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_b120_rigid_glob = _row(prediction, label="B", mode="rigid", frame_time_s=120.0, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
    pred_a120_rigid_oracle = _row(prediction, label="A", mode="rigid", frame_time_s=120.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
    pred_b120_rigid_oracle = _row(prediction, label="B", mode="rigid", frame_time_s=120.0, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)

    ref_a30_scan = _row(reference, label="A", frame_time_s=30.0, reference="scan_start", method="global_all")
    ref_a60_scan = _row(reference, label="A", frame_time_s=60.0, reference="scan_start", method="global_all")
    ref_b30_scan = _row(reference, label="B", frame_time_s=30.0, reference="scan_start", method="global_all")
    ref_b60_scan = _row(reference, label="B", frame_time_s=60.0, reference="scan_start", method="global_all")

    z_a_xy = _row(z_channel, label="A", channel="xy", method="global_all")
    z_a_xyz = _row(z_channel, label="A", channel="xyz", method="global_all")
    z_b_xy = _row(z_channel, label="B", channel="xy", method="global_all")
    z_b_xyz = _row(z_channel, label="B", channel="xyz", method="global_all")

    pairwise_rows = []
    for label in ("A", "B"):
        for mode in ("rigid", "raster"):
            for frame_time in (30.0, 60.0):
                for noise in (0.0, 0.5):
                    row = _row(pairwise, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=noise)
                    pairwise_rows.append(
                        [
                            label,
                            mode,
                            f"{frame_time:.0f}",
                            f"{noise:.2f}",
                            _fmt(row["pairwise_mean_nm"]),
                            _fmt(row["pairwise_p95_nm"]),
                            _fmt(row["pairwise_max_nm"]),
                            _fmt(row["peak_mean"]),
                        ]
                    )

    clean_bias_rows = []
    for label in ("A", "B"):
        for mode in ("rigid", "raster"):
            for frame_time in (30.0, 60.0, 120.0):
                adjacent = _row(trajectory, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=0.0, method="adjacent")
                global_all = _row(trajectory, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=0.0, method="global_all")
                clean_bias_rows.append(
                    [
                        label,
                        mode,
                        f"{frame_time:.0f}",
                        _fmt(adjacent["trajectory_rmse_nm"]),
                        _fmt(global_all["trajectory_rmse_nm"]),
                        f"{_change_pct(adjacent['trajectory_rmse_nm'], global_all['trajectory_rmse_nm']):.1f}",
                    ]
                )

    rigid_noise_rows = []
    for label in ("A", "B"):
        for frame_time in (30.0, 60.0, 120.0):
            adjacent = _row(trajectory, label=label, mode="rigid", frame_time_s=frame_time, noise_sigma_nm=0.5, method="adjacent")
            global_all = _row(trajectory, label=label, mode="rigid", frame_time_s=frame_time, noise_sigma_nm=0.5, method="global_all")
            rigid_noise_rows.append(
                [
                    label,
                    f"{frame_time:.0f}",
                    _fmt(adjacent["trajectory_rmse_nm"]),
                    _fmt(global_all["trajectory_rmse_nm"]),
                    f"{_change_pct(adjacent['trajectory_rmse_nm'], global_all['trajectory_rmse_nm']):.1f}",
                ]
            )

    predictor_rows = []
    for label in ("A", "B"):
        for window, degree in (("growing", 1), ("growing", 2), ("sliding_3", 1), ("sliding_3", 2)):
            adjacent = _row(prediction, label=label, mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="adjacent", window=window, degree=degree)
            global_all = _row(prediction, label=label, mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="global_all", window=window, degree=degree)
            oracle = _row(prediction, label=label, mode="rigid", frame_time_s=30.0, noise_sigma_nm=0.5, method="oracle", window=window, degree=degree)
            predictor_rows.append(
                [
                    label,
                    window,
                    str(degree),
                    _fmt(adjacent["prediction_rmse_nm"]),
                    _fmt(global_all["prediction_rmse_nm"]),
                    _fmt(oracle["prediction_rmse_nm"]),
                ]
            )

    prediction_modes_rows = []
    for label in ("A", "B"):
        for mode in ("rigid", "raster"):
            for frame_time in (30.0, 60.0):
                adjacent = _row(prediction, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=0.5, method="adjacent", window="sliding_3", degree=2)
                global_all = _row(prediction, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=0.5, method="global_all", window="sliding_3", degree=2)
                oracle = _row(prediction, label=label, mode=mode, frame_time_s=frame_time, noise_sigma_nm=0.5, method="oracle", window="sliding_3", degree=2)
                prediction_modes_rows.append(
                    [
                        label,
                        mode,
                        f"{frame_time:.0f}",
                        _fmt(adjacent["prediction_rmse_nm"]),
                        _fmt(global_all["prediction_rmse_nm"]),
                        _fmt(oracle["prediction_rmse_nm"]),
                    ]
                )

    reference_rows = []
    for label in ("A", "B"):
        for frame_time in (30.0, 60.0):
            for reference_name in ("zero", "scan_start"):
                row = _row(reference, label=label, frame_time_s=frame_time, reference=reference_name, method="global_all")
                reference_rows.append(
                    [
                        label,
                        f"{frame_time:.0f}",
                        reference_name,
                        _fmt(row["visible_truth_max_nm"]),
                        _fmt(row["absolute_truth_max_nm"]),
                        _fmt(row["rmse_vs_visible_truth_nm"]),
                        _fmt(row["rmse_vs_absolute_truth_nm"]),
                    ]
                )

    z_rows = []
    for label in ("A", "B"):
        for method in ("adjacent", "global_all"):
            xy = _row(z_channel, label=label, channel="xy", method=method)
            xyz = _row(z_channel, label=label, channel="xyz", method=method)
            z_rows.append(
                [
                    label,
                    method,
                    _fmt(xy["trajectory_rmse_nm"]),
                    _fmt(xyz["trajectory_rmse_nm"]),
                    _fmt(xyz["trajectory_rmse_nm"] - xy["trajectory_rmse_nm"]),
                ]
            )

    report = f"""# Predictive Multi-Frame Drift Estimation for AFM: An Offline Benchmark

**Question.** Can the STEM-style N x N relative-displacement matrix, global least-squares trajectory reconstruction, and polynomial next-frame prediction be used on an AFM thermal-drift simulation?

**Short answer.** The estimator is implementable and works on rigid frames, but this benchmark exposes three limitations. First, global least squares is not uniformly better than adjacent accumulation because pairwise errors share the same noisy frames. Second, finite AFM frame time creates a systematic displacement bias that dominates height noise; the bias grows from about 1.3-1.9 nm at 30 s frames to 7.0-7.7 nm at 120 s frames. Third, the polynomial predictor, not the matrix solver, is the limiting step for this multi-exponential thermal transient: a 3-frame sliding quadratic predicts the next 30 s frame to about 0.6-1.0 nm on rigid frames, while a growing-window quadratic is 5-7 nm. The final demo's per-frame `scan_start` baseline also removes the inter-frame absolute drift, so a multi-frame acquisition must use a fixed scan origin or estimate that offset. This is an offline XY-only study; no scan correction or live scan modification was implemented, and the verified final release package was not modified.

## Scope

- Reuses the final release's fixed six-state thermal model, A/B heating programs, reference surface and 192 x 192 scan grid.
- Generates frames at 30, 60 and 120 s starting at the 480 s hold onset. Each frame is assigned the drift at its acquisition midpoint.
- Main multi-frame benchmark uses `drift_reference='zero'` (fixed scan origin), so the inter-frame X/Y translation is visible.
- Tests Gaussian height noise of 0, 0.1, 0.25 and 0.5 nm.
- Compares adjacent accumulation, global least squares over all pairs, global least squares over a radius-2 local graph, a Huber-robust global fit, and an oracle that uses the known synthetic frame positions.
- Prediction is strictly causal: target frame k is predicted from frames 0...k-1 only. Both growing and sliding windows, and linear/quadratic polynomials, are evaluated.
- No real AFM data, hardware, Z correction, surface evolution, tip change, line noise, uncertainty interval or live scan modification is included. The final release package is unchanged; its manifest is verified by the test suite.

## 1. Pairwise displacement measurement quality

Normalized cross-correlation (zero-mean, Gaussian pre-smoothed with sigma = 1 pixel, sub-pixel parabolic peak, search limited to +/-25% of the image) is used for all pairs. The sign convention is defined so that the returned two-vector is the drift difference r_j - r_i, not the visual shift of image features. A preliminary check with phase correlation was much less stable under the same height noise, so normalized cross-correlation was used for the reported results. No pair reached the search boundary.

{_table(["Label", "Mode", "Frame time (s)", "Noise (nm)", "Pair mean (nm)", "Pair p95 (nm)", "Pair max (nm)", "Peak mean"], pairwise_rows)}

On rigid frames the clean pairwise error is about 0.02-0.03 nm; 0.5 nm height noise raises it to about 0.08-0.14 nm. On raster frames the pairwise error is much larger already at zero noise (about 0.6-0.9 nm at 30 s and 1.4-1.9 nm at 60 s), while the correlation peak remains high (about 0.94-0.99). This is a systematic finite-frame distortion, not a failed correlation. Confidence weighting or robust least squares therefore cannot detect it as an outlier.

![Trajectory reconstruction versus height noise](figures/01_trajectory_noise.png)

*Figure 1. Trajectory vector RMSE versus Gaussian height noise for rigid and raster frames at 30 and 60 s. A: blue; B: orange. Dashed: adjacent accumulation; solid: global least squares over all pairs. Logarithmic vertical axis.*

## 2. Trajectory reconstruction: global least squares versus adjacent accumulation

At 0.5 nm noise, global least squares reduces rigid-frame error by {_change_pct(a30_rigid_adj["trajectory_rmse_nm"], a30_rigid_glob["trajectory_rmse_nm"]):.1f}% for A at 30 s ({_fmt(a30_rigid_adj['trajectory_rmse_nm'])} to {_fmt(a30_rigid_glob['trajectory_rmse_nm'])} nm) and {_change_pct(a60_rigid_adj['trajectory_rmse_nm'], a60_rigid_glob['trajectory_rmse_nm']):.1f}% for A at 60 s ({_fmt(a60_rigid_adj['trajectory_rmse_nm'])} to {_fmt(a60_rigid_glob['trajectory_rmse_nm'])} nm). For B the corresponding changes are {_change_pct(b30_rigid_adj['trajectory_rmse_nm'], b30_rigid_glob['trajectory_rmse_nm']):.1f}% at 30 s and {_change_pct(b60_rigid_adj['trajectory_rmse_nm'], b60_rigid_glob['trajectory_rmse_nm']):.1f}% at 60 s. The B 60 s case is a genuine regression, not a rounding artifact. The pairwise measurements from a shared set of noisy frames are correlated; the usual independent-noise argument for global least squares is not guaranteed.

{_table(["Label", "Frame time (s)", "Adjacent (nm)", "Global all (nm)", "Change vs adjacent (%)"], rigid_noise_rows)}

On raster frames the clean bias is the dominant error and grows with frame time. For A the clean trajectory RMSE (adjacent, then global all) is {_fmt(a30_raster_adj['trajectory_rmse_nm'])}/{_fmt(a30_raster_glob['trajectory_rmse_nm'])} nm at 30 s, {_fmt(a60_raster_adj['trajectory_rmse_nm'])}/{_fmt(a60_raster_glob['trajectory_rmse_nm'])} nm at 60 s and {_fmt(a120_raster_adj['trajectory_rmse_nm'])}/{_fmt(a120_raster_glob['trajectory_rmse_nm'])} nm at 120 s. For B it is {_fmt(b30_raster_adj['trajectory_rmse_nm'])}/{_fmt(b30_raster_glob['trajectory_rmse_nm'])} nm, {_fmt(b60_raster_adj['trajectory_rmse_nm'])}/{_fmt(b60_raster_glob['trajectory_rmse_nm'])} nm and {_fmt(b120_raster_adj['trajectory_rmse_nm'])}/{_fmt(b120_raster_glob['trajectory_rmse_nm'])} nm. Global least squares removes roughly 4-12% of this bias but cannot remove the rest. The added noise-induced component at 0.5 nm is small compared with the bias.

{_table(["Label", "Mode", "Frame time (s)", "Adjacent (nm)", "Global all (nm)", "Change vs adjacent (%)"], clean_bias_rows)}

![Clean-frame bias versus frame duration](figures/02_frame_duration_bias.png)

*Figure 2. Clean-frame trajectory RMSE versus frame acquisition time for rigid (left) and raster (right) frames. The rigid-frame error stays near the cross-correlation floor; the raster-frame error grows strongly with frame time.*

The radius-2 local graph and the Huber-robust global fit did not change these conclusions. They are included in `trajectory_results.csv`. The local graph often sits between adjacent accumulation and the complete graph; the robust fit is nearly identical to ordinary global least squares because the dominant raster error is systematic and shared by all pairs, not a sparse outlier.

## 3. Causal next-frame prediction

The polynomial predictor is the bottleneck. On rigid 30 s frames with 0.5 nm noise, a growing-window quadratic predicts the next frame with an RMSE of {_fmt(pred_a30_grow_glob['prediction_rmse_nm'])} nm for A and {_fmt(pred_b30_grow_glob['prediction_rmse_nm'])} nm for B when fitted to estimated positions; the oracle fitted to the true past positions gives {_fmt(pred_a30_grow_oracle['prediction_rmse_nm'])} and {_fmt(pred_b30_grow_oracle['prediction_rmse_nm'])} nm. A 3-frame sliding quadratic gives {_fmt(pred_a30_rigid_glob['prediction_rmse_nm'])} nm for A and {_fmt(pred_b30_rigid_glob['prediction_rmse_nm'])} nm for B, close to the oracle values {_fmt(pred_a30_rigid_oracle['prediction_rmse_nm'])} and {_fmt(pred_b30_rigid_oracle['prediction_rmse_nm'])} nm. The method choice (adjacent versus global) is secondary to the predictor window and order.

{_table(["Label", "Window", "Degree", "Adjacent (nm)", "Global all (nm)", "Oracle frames (nm)"], predictor_rows)}

Prediction from raster frames is worse because the frame-position bias propagates into the predictor: the global-all sliding-quadratic RMSE at 30 s is {_fmt(pred_a30_raster_glob['prediction_rmse_nm'])} nm for A and {_fmt(pred_b30_raster_glob['prediction_rmse_nm'])} nm for B, versus {_fmt(pred_a30_rigid_glob['prediction_rmse_nm'])} and {_fmt(pred_b30_rigid_glob['prediction_rmse_nm'])} nm on rigid frames. At 60 s the sliding-quadratic global-fit RMSE is {_fmt(pred_a60_rigid_glob['prediction_rmse_nm'])} nm for A and {_fmt(pred_b60_rigid_glob['prediction_rmse_nm'])} nm for B; the corresponding oracle values are {_fmt(pred_a60_rigid_oracle['prediction_rmse_nm'])} and {_fmt(pred_b60_rigid_oracle['prediction_rmse_nm'])} nm. At 120 s the error reaches {_fmt(pred_a120_rigid_glob['prediction_rmse_nm'])} nm for A and {_fmt(pred_b120_rigid_glob['prediction_rmse_nm'])} nm for B (oracle {_fmt(pred_a120_rigid_oracle['prediction_rmse_nm'])} and {_fmt(pred_b120_rigid_oracle['prediction_rmse_nm'])} nm). The 240 s frame of the final demo is longer than any tested here; the observed trend suggests the rigid frame-to-frame approximation would be worse at that frame time.

{_table(["Label", "Mode", "Frame time (s)", "Adjacent (nm)", "Global all (nm)", "Oracle frames (nm)"], prediction_modes_rows)}

![Prediction window comparison](figures/03_prediction_windows.png)

*Figure 3. One-step prediction at 30 s frames and 0.5 nm noise for rigid frames, comparing growing and sliding windows and linear/quadratic polynomials. The 3-frame sliding quadratic is the only configuration near the polynomial oracle. Oracle bars use the true past frame positions.*

The oracle is not a strict upper bound for total prediction error: an estimator bias can partially cancel the predictor's extrapolation error (visible in some raster rows). It is the predictor error obtained with true past positions, which is the appropriate reference for evaluating the predictor model itself.

## 4. The scan-start baseline convention

The final demo uses `drift_reference='scan_start'` for its single-frame images. That choice removes each frame's starting drift and is appropriate for isolating intra-scan distortion. In a multi-frame acquisition it hides the absolute inter-frame translation. For A with 60 s frames, the visible within-frame offset has a maximum of {_fmt(ref_a60_scan['visible_truth_max_nm'])} nm while the absolute frame drift reaches {_fmt(ref_a60_scan['absolute_truth_max_nm'])} nm. The global fit recovers the visible quantity with {_fmt(ref_a60_scan['rmse_vs_visible_truth_nm'])} nm RMSE but is {_fmt(ref_a60_scan['rmse_vs_absolute_truth_nm'])} nm away from the absolute frame positions. For B at 60 s, the values are {_fmt(ref_b60_scan['visible_truth_max_nm'])} nm visible versus {_fmt(ref_b60_scan['absolute_truth_max_nm'])} nm absolute, and the absolute-position RMSE is {_fmt(ref_b60_scan['rmse_vs_absolute_truth_nm'])} nm.

{_table(["Label", "Frame time (s)", "Reference", "Visible max (nm)", "Absolute max (nm)", "RMSE vs visible (nm)", "RMSE vs absolute (nm)"], reference_rows)}

![Reference convention diagnostic](figures/04_reference_convention.png)

*Figure 4. Absolute drift (fixed scan origin) versus the within-frame offset visible after per-frame scan-start subtraction, for 60 s frames. The per-frame baseline removes most of the inter-frame translation.*

For multi-frame drift estimation or any future feed-forward scan modification, use a fixed scan origin (`drift_reference='zero'`) or explicitly estimate the frame-start offset. The single-frame final demo convention should not be carried into the multi-frame estimator.

## 5. Z drift and image-height correction

Using the full height image for the XY estimate adds only a small bias in this setup: for global least squares at 30 s and 0.5 nm noise, A is {_fmt(z_a_xyz['trajectory_rmse_nm'])} nm with the full height image versus {_fmt(z_a_xy['trajectory_rmse_nm'])} nm with the XY-only image; B is {_fmt(z_b_xyz['trajectory_rmse_nm'])} versus {_fmt(z_b_xy['trajectory_rmse_nm'])} nm. The adjacent-accumulation differences are larger. The dominant Z term is a per-frame offset in this setup; mean subtraction removes most of its effect on the XY correlation, but it does not correct image height.

{_table(["Label", "Method", "XY-only RMSE (nm)", "Full-height RMSE (nm)", "Full minus XY (nm)"], z_rows)}

This benchmark is XY-only. The final demo's B image-height RMSE is dominated by vertical drift: the detection companion reports vertical-only RMSE 1.2589 nm versus lateral-only 0.9205 nm for B ([report](../../heat_bends_detection/outputs/run_20261217_heat_bends_detection/REPORT.md)). A separate Z estimator or a 3D displacement matrix is required before claiming image-height correction.

## 6. Limitations

- Synthetic forward model, two heating programs, one surface, 8 or 16 frames per condition. No real AFM data or hardware.
- No surface evolution, tip change, line noise, scanner nonlinearity or Z correction. Results are not a universal heating-rate or instrument claim.
- Frame position is assigned to the acquisition midpoint. For a distorted raster frame the "true" frame position is a modelling choice; the raster bias includes this ambiguity as well as finite-frame distortion.
- Pairwise errors reuse the same noisy frames, so global least squares is not guaranteed to beat adjacent accumulation; the measured regressions are reported rather than hidden.
- The polynomial predictor is a low-order approximation to a multi-exponential transient; a growing window is especially poor. The true past-position oracle still carries this predictor error.
- No uncertainty interval, formal statistical test, or live-scan latency model. The offline predictions are not evidence of real-time feasibility.

## 7. Conclusion and recommended next steps

The displacement graph plus global least squares is worth using, but the AFM problem is not only a matrix problem. For this synthetic thermal drift, the first-order issues are: (i) the fixed scan-origin convention, (ii) finite frame time, (iii) Z drift, and (iv) the predictor model. The matrix method can reduce noise-driven frame-position error, but it is not uniformly better and it cannot remove a systematic frame-integration bias.

Before any live scan modification, a separate offline study should:

1. Keep a fixed scan origin or explicitly estimate the frame-start offset.
2. Use shorter frames, sub-frames, or a row-wise/time-resolved model; the 120 s results already show large bias, and the final demo uses 240 s frames.
3. Add a Z/3D estimator; XY-only cannot fix the final demo's height error.
4. Replace the polynomial predictor with a physics-informed or adaptive predictor and validate short causal windows.
5. Test local/robust graphs only when surface or tip changes are simulated; do not assume all-pairs global least squares always helps.
6. Only then simulate a causal feed-forward scan modification with latency and a fixed origin, and keep the verified final release package untouched.

## Reproduction

From this project directory:

```powershell
..\\.venv\\Scripts\\python.exe -m predictive_drift_bench
..\\.venv\\Scripts\\python.exe -m pytest -q
```

The default run regenerates `trajectory_results.csv`, `prediction_results.csv`, `pairwise_results.csv`, `reference_convention_results.csv`, `reference_truth.csv`, `z_channel_results.csv`, the four figures, and this report. The test suite also verifies the final release manifest hashes.
"""
    path = output_dir / "REPORT.md"
    path.write_text(report, encoding="utf-8")
    return path
