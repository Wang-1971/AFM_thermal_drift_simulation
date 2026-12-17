# Predictive Multi-Frame Drift Estimation for AFM: An Offline Benchmark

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

| Label | Mode | Frame time (s) | Noise (nm) | Pair mean (nm) | Pair p95 (nm) | Pair max (nm) | Peak mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | rigid | 30 | 0.00 | 0.023 | 0.045 | 0.060 | 0.997 |
| A | rigid | 30 | 0.50 | 0.081 | 0.147 | 0.185 | 0.980 |
| A | rigid | 60 | 0.00 | 0.025 | 0.040 | 0.052 | 0.997 |
| A | rigid | 60 | 0.50 | 0.106 | 0.190 | 0.215 | 0.980 |
| A | raster | 30 | 0.00 | 0.836 | 2.043 | 2.136 | 0.986 |
| A | raster | 30 | 0.50 | 0.885 | 2.131 | 2.421 | 0.970 |
| A | raster | 60 | 0.00 | 1.920 | 4.536 | 4.648 | 0.957 |
| A | raster | 60 | 0.50 | 1.943 | 4.498 | 4.658 | 0.941 |
| B | rigid | 30 | 0.00 | 0.026 | 0.054 | 0.069 | 0.997 |
| B | rigid | 30 | 0.50 | 0.131 | 0.279 | 0.373 | 0.980 |
| B | rigid | 60 | 0.00 | 0.028 | 0.064 | 0.067 | 0.997 |
| B | rigid | 60 | 0.50 | 0.136 | 0.263 | 0.327 | 0.980 |
| B | raster | 30 | 0.00 | 0.633 | 1.573 | 1.613 | 0.992 |
| B | raster | 30 | 0.50 | 0.647 | 1.545 | 1.597 | 0.975 |
| B | raster | 60 | 0.00 | 1.445 | 3.464 | 3.578 | 0.976 |
| B | raster | 60 | 0.50 | 1.516 | 3.632 | 3.697 | 0.960 |

On rigid frames the clean pairwise error is about 0.02-0.03 nm; 0.5 nm height noise raises it to about 0.08-0.14 nm. On raster frames the pairwise error is much larger already at zero noise (about 0.6-0.9 nm at 30 s and 1.4-1.9 nm at 60 s), while the correlation peak remains high (about 0.94-0.99). This is a systematic finite-frame distortion, not a failed correlation. Confidence weighting or robust least squares therefore cannot detect it as an outlier.

![Trajectory reconstruction versus height noise](figures/01_trajectory_noise.png)

*Figure 1. Trajectory vector RMSE versus Gaussian height noise for rigid and raster frames at 30 and 60 s. A: blue; B: orange. Dashed: adjacent accumulation; solid: global least squares over all pairs. Logarithmic vertical axis.*

## 2. Trajectory reconstruction: global least squares versus adjacent accumulation

At 0.5 nm noise, global least squares reduces rigid-frame error by 65.0% for A at 30 s (0.182 to 0.064 nm) and 44.3% for A at 60 s (0.192 to 0.107 nm). For B the corresponding changes are 11.1% at 30 s and -13.1% at 60 s. The B 60 s case is a genuine regression, not a rounding artifact. The pairwise measurements from a shared set of noisy frames are correlated; the usual independent-noise argument for global least squares is not guaranteed.

| Label | Frame time (s) | Adjacent (nm) | Global all (nm) | Change vs adjacent (%) |
| --- | --- | --- | --- | --- |
| A | 30 | 0.182 | 0.064 | 65.0 |
| A | 60 | 0.192 | 0.107 | 44.3 |
| A | 120 | 0.127 | 0.103 | 18.7 |
| B | 30 | 0.123 | 0.110 | 11.1 |
| B | 60 | 0.137 | 0.154 | -13.1 |
| B | 120 | 0.129 | 0.111 | 13.4 |

On raster frames the clean bias is the dominant error and grows with frame time. For A the clean trajectory RMSE (adjacent, then global all) is 1.927/1.734 nm at 30 s, 4.189/3.757 nm at 60 s and 7.678/7.026 nm at 120 s. For B it is 1.492/1.315 nm, 3.225/2.900 nm and 5.635/5.416 nm. Global least squares removes roughly 4-12% of this bias but cannot remove the rest. The added noise-induced component at 0.5 nm is small compared with the bias.

| Label | Mode | Frame time (s) | Adjacent (nm) | Global all (nm) | Change vs adjacent (%) |
| --- | --- | --- | --- | --- | --- |
| A | rigid | 30 | 0.052 | 0.022 | 57.1 |
| A | rigid | 60 | 0.053 | 0.014 | 73.0 |
| A | rigid | 120 | 0.018 | 0.019 | -1.0 |
| A | raster | 30 | 1.927 | 1.734 | 10.0 |
| A | raster | 60 | 4.189 | 3.757 | 10.3 |
| A | raster | 120 | 7.678 | 7.026 | 8.5 |
| B | rigid | 30 | 0.068 | 0.020 | 71.0 |
| B | rigid | 60 | 0.037 | 0.019 | 49.0 |
| B | rigid | 120 | 0.022 | 0.021 | 2.6 |
| B | raster | 30 | 1.492 | 1.315 | 11.9 |
| B | raster | 60 | 3.225 | 2.900 | 10.1 |
| B | raster | 120 | 5.635 | 5.416 | 3.9 |

![Clean-frame bias versus frame duration](figures/02_frame_duration_bias.png)

*Figure 2. Clean-frame trajectory RMSE versus frame acquisition time for rigid (left) and raster (right) frames. The rigid-frame error stays near the cross-correlation floor; the raster-frame error grows strongly with frame time.*

The radius-2 local graph and the Huber-robust global fit did not change these conclusions. They are included in `trajectory_results.csv`. The local graph often sits between adjacent accumulation and the complete graph; the robust fit is nearly identical to ordinary global least squares because the dominant raster error is systematic and shared by all pairs, not a sparse outlier.

## 3. Causal next-frame prediction

The polynomial predictor is the bottleneck. On rigid 30 s frames with 0.5 nm noise, a growing-window quadratic predicts the next frame with an RMSE of 6.590 nm for A and 5.205 nm for B when fitted to estimated positions; the oracle fitted to the true past positions gives 6.584 and 5.129 nm. A 3-frame sliding quadratic gives 0.996 nm for A and 0.698 nm for B, close to the oracle values 0.844 and 0.586 nm. The method choice (adjacent versus global) is secondary to the predictor window and order.

| Label | Window | Degree | Adjacent (nm) | Global all (nm) | Oracle frames (nm) |
| --- | --- | --- | --- | --- | --- |
| A | growing | 1 | 15.179 | 15.260 | 15.227 |
| A | growing | 2 | 6.754 | 6.590 | 6.584 |
| A | sliding_3 | 1 | 2.919 | 2.934 | 2.919 |
| A | sliding_3 | 2 | 1.034 | 0.996 | 0.844 |
| B | growing | 1 | 11.654 | 11.629 | 11.583 |
| B | growing | 2 | 5.151 | 5.205 | 5.129 |
| B | sliding_3 | 1 | 2.322 | 2.317 | 2.238 |
| B | sliding_3 | 2 | 0.667 | 0.698 | 0.586 |

Prediction from raster frames is worse because the frame-position bias propagates into the predictor: the global-all sliding-quadratic RMSE at 30 s is 2.073 nm for A and 1.426 nm for B, versus 0.996 and 0.698 nm on rigid frames. At 60 s the sliding-quadratic global-fit RMSE is 3.354 nm for A and 2.625 nm for B; the corresponding oracle values are 3.451 and 2.630 nm. At 120 s the error reaches 20.823 nm for A and 16.386 nm for B (oracle 20.979 and 16.402 nm). The 240 s frame of the final demo is longer than any tested here; the observed trend suggests the rigid frame-to-frame approximation would be worse at that frame time.

| Label | Mode | Frame time (s) | Adjacent (nm) | Global all (nm) | Oracle frames (nm) |
| --- | --- | --- | --- | --- | --- |
| A | rigid | 30 | 1.034 | 0.996 | 0.844 |
| A | rigid | 60 | 3.322 | 3.354 | 3.451 |
| A | raster | 30 | 2.264 | 2.073 | 0.844 |
| A | raster | 60 | 5.363 | 4.698 | 3.451 |
| B | rigid | 30 | 0.667 | 0.698 | 0.586 |
| B | rigid | 60 | 2.630 | 2.625 | 2.630 |
| B | raster | 30 | 1.667 | 1.426 | 0.586 |
| B | raster | 60 | 4.511 | 4.089 | 2.630 |

![Prediction window comparison](figures/03_prediction_windows.png)

*Figure 3. One-step prediction at 30 s frames and 0.5 nm noise for rigid frames, comparing growing and sliding windows and linear/quadratic polynomials. The 3-frame sliding quadratic is the only configuration near the polynomial oracle. Oracle bars use the true past frame positions.*

The oracle is not a strict upper bound for total prediction error: an estimator bias can partially cancel the predictor's extrapolation error (visible in some raster rows). It is the predictor error obtained with true past positions, which is the appropriate reference for evaluating the predictor model itself.

## 4. The scan-start baseline convention

The final demo uses `drift_reference='scan_start'` for its single-frame images. That choice removes each frame's starting drift and is appropriate for isolating intra-scan distortion. In a multi-frame acquisition it hides the absolute inter-frame translation. For A with 60 s frames, the visible within-frame offset has a maximum of 16.448 nm while the absolute frame drift reaches 39.186 nm. The global fit recovers the visible quantity with 4.008 nm RMSE but is 41.324 nm away from the absolute frame positions. For B at 60 s, the values are 12.740 nm visible versus 29.585 nm absolute, and the absolute-position RMSE is 29.795 nm.

| Label | Frame time (s) | Reference | Visible max (nm) | Absolute max (nm) | RMSE vs visible (nm) | RMSE vs absolute (nm) |
| --- | --- | --- | --- | --- | --- | --- |
| A | 30 | zero | 44.433 | 44.433 | 1.734 | 1.734 |
| A | 30 | scan_start | 8.227 | 44.433 | 1.671 | 40.418 |
| A | 60 | zero | 39.186 | 39.186 | 3.757 | 3.757 |
| A | 60 | scan_start | 16.448 | 39.186 | 4.008 | 41.324 |
| B | 30 | zero | 30.905 | 30.905 | 1.315 | 1.315 |
| B | 30 | scan_start | 6.365 | 30.905 | 1.338 | 28.991 |
| B | 60 | zero | 29.585 | 29.585 | 2.900 | 2.900 |
| B | 60 | scan_start | 12.740 | 29.585 | 3.008 | 29.795 |

![Reference convention diagnostic](figures/04_reference_convention.png)

*Figure 4. Absolute drift (fixed scan origin) versus the within-frame offset visible after per-frame scan-start subtraction, for 60 s frames. The per-frame baseline removes most of the inter-frame translation.*

For multi-frame drift estimation or any future feed-forward scan modification, use a fixed scan origin (`drift_reference='zero'`) or explicitly estimate the frame-start offset. The single-frame final demo convention should not be carried into the multi-frame estimator.

## 5. Z drift and image-height correction

Using the full height image for the XY estimate adds only a small bias in this setup: for global least squares at 30 s and 0.5 nm noise, A is 1.764 nm with the full height image versus 1.660 nm with the XY-only image; B is 1.473 versus 1.392 nm. The adjacent-accumulation differences are larger. The dominant Z term is a per-frame offset in this setup; mean subtraction removes most of its effect on the XY correlation, but it does not correct image height.

| Label | Method | XY-only RMSE (nm) | Full-height RMSE (nm) | Full minus XY (nm) |
| --- | --- | --- | --- | --- |
| A | adjacent | 1.446 | 1.881 | 0.435 |
| A | global_all | 1.660 | 1.764 | 0.104 |
| B | adjacent | 1.365 | 1.628 | 0.263 |
| B | global_all | 1.392 | 1.473 | 0.081 |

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
..\.venv\Scripts\python.exe -m predictive_drift_bench
..\.venv\Scripts\python.exe -m pytest -q
```

The default run regenerates `trajectory_results.csv`, `prediction_results.csv`, `pairwise_results.csv`, `reference_convention_results.csv`, `reference_truth.csv`, `z_channel_results.csv`, the four figures, and this report. The test suite also verifies the final release manifest hashes.
