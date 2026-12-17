# Predictive Multi-Frame Drift Estimation for AFM — Offline Estimator Benchmark

This project tests the image-domain part of the STEM-style multi-frame drift method on the existing AFM thermal digital twin. The question is deliberately narrow: **can relative-displacement measurements between many frames, global least-squares trajectory reconstruction, and causal polynomial prediction help estimate XY thermal drift in the AFM simulation?**

It is an **offline benchmark**, not a scan-correction implementation. It does not modify the verified presentation package, does not connect to hardware, does not correct Z drift, and does not implement live scan modification.

## Quick start

From this directory (`predictive_drift_bench/`):

```powershell
..\.venv\Scripts\python.exe -m predictive_drift_bench
..\.venv\Scripts\python.exe -m pytest -q
```

On Linux/macOS use `python` instead of the Windows `.venv` executable. The default run takes about 50 s and regenerates every CSV, figure and `outputs/REPORT.md`. The benchmark reads the final presentation package at `../final_release/AFM_Digital_Twin_Demo_Final`; its `MANIFEST.json` hashes are checked by the test suite.

See [outputs/REPORT.md](outputs/REPORT.md) for the detailed tables and interpretation from the current run.

## Scope and simulation

- Uses the final package's fixed six-state thermal model, A/B heating programs, synthetic reference surface, and 192 x 192 scan grid.
- Generates frames starting at the 480 s hold onset with acquisition times 30, 60 and 120 s. The frame position is the drift at the acquisition midpoint.
- The main multi-frame benchmark uses `drift_reference='zero'` (fixed scan origin), so the inter-frame XY translation is visible.
- Four Gaussian height-noise levels are used: 0, 0.1, 0.25 and 0.5 nm, with deterministic per-condition seeds.
- A second diagnostic uses `drift_reference='scan_start'` (the presentation package's per-frame baseline) to show what information that convention removes.
- A third diagnostic compares full-height frames against XY-only frames at 30 s and 0.5 nm noise.

## Method

1. Every pair of frames is registered with zero-mean normalized cross-correlation. Images are Gaussian pre-smoothed by 1 pixel; the correlation peak is refined with a parabolic sub-pixel fit. The search is limited to +/-25% of the image. The returned displacement is the drift difference `r_j - r_i`, not the visual feature shift.
2. Four frame-position estimators are compared:
   - `adjacent`: cumulative sum of consecutive relative shifts;
   - `global_all`: global least squares over all pairs, frame 0 fixed at the origin;
   - `global_local`: global least squares over pairs with `|i-j| <= 2`;
   - `global_all_robust`: Huber-weighted global least squares.
   An `oracle` uses the known synthetic frame positions as a reference.
3. Prediction is causal. For target frame `k`, only frames `0...k-1` are used. `growing` and `sliding_3` windows and polynomial degrees 1 and 2 are evaluated.
4. Errors are split into a clean-frame bias (noise-free positions versus the known drift) and a noise-induced component (noisy minus clean positions).

## Key findings

- **Global least squares is useful but not uniformly better.** At 0.5 nm noise, the rigid-frame trajectory RMSE improves by about 65% (A, 30 s) and 44% (A, 60 s), but B at 60 s is about 13% worse than adjacent accumulation. The same noisy frames are reused across all pairs, so the pairwise errors are correlated and the usual independent-noise gain is not guaranteed.
- **Finite AFM frame time is a larger error than height noise.** On noise-free raster frames, the trajectory bias is about 1.3-1.9 nm at 30 s, 2.9-4.2 nm at 60 s and 5.4-7.7 nm at 120 s. Global least squares reduces this bias by roughly 4-12% but cannot remove the frame-integration distortion. The presentation package's 240 s frame is longer than any tested here.
- **The polynomial predictor is the limiting step.** On rigid 30 s frames with 0.5 nm noise, a 3-frame sliding quadratic predicts the next frame to about 0.6-1.0 nm; a growing-window quadratic is about 5-7 nm. The matrix/least-squares method choice is secondary to the predictor window and order.
- **The per-frame scan-start baseline hides the absolute multi-frame drift.** At 60 s, the absolute frame-drift maximum is about 39 nm for A and 30 nm for B, but the within-frame offset visible after per-frame scan-start subtraction is only about 16 nm and 13 nm. The estimator recovers the visible quantity and is roughly 40 nm (A) or 30 nm (B) away from the absolute frame positions. A multi-frame acquisition needs a fixed scan origin or an explicit frame-start offset estimate.
- **XY estimation is not Z correction.** Using the full height image instead of the XY-only surface adds only a small bias to the XY estimate at this drift magnitude, but the benchmark does not estimate Z. The final demo's B image-height error is dominated by the vertical term (vertical-only 1.2589 nm versus lateral-only 0.9205 nm in the detection companion). A separate Z estimator or a 3D displacement matrix is required for height correction.

## Outputs

- [outputs/trajectory_results.csv](outputs/trajectory_results.csv) — one row per protocol, mode, frame time, noise level and method, with total, clean-bias and noise-induced trajectory errors.
- [outputs/prediction_results.csv](outputs/prediction_results.csv) — the same for causal next-frame prediction, per window and polynomial degree.
- [outputs/pairwise_results.csv](outputs/pairwise_results.csv) — pairwise-shift accuracy, correlation peak and search-boundary counts.
- [outputs/reference_convention_results.csv](outputs/reference_convention_results.csv) and [outputs/reference_truth.csv](outputs/reference_truth.csv) — the scan-start baseline diagnostic.
- [outputs/z_channel_results.csv](outputs/z_channel_results.csv) — XY-only versus full-height comparison.
- [outputs/figures/01_trajectory_noise.png](outputs/figures/01_trajectory_noise.png), [outputs/figures/02_frame_duration_bias.png](outputs/figures/02_frame_duration_bias.png), [outputs/figures/03_prediction_windows.png](outputs/figures/03_prediction_windows.png), [outputs/figures/04_reference_convention.png](outputs/figures/04_reference_convention.png).
- [outputs/REPORT.md](outputs/REPORT.md) — detailed report with tables, figure captions and interpretation.
- [outputs/summary.json](outputs/summary.json) — configuration, environment, seed conventions and row counts.

## Limitations

This is a synthetic, two-protocol, one-surface study. It omits real AFM data, hardware latency, scan-axis nonlinearity, tip changes, surface evolution, line noise, Z correction, uncertainty intervals and statistical testing. The raster-frame "true" frame position is a modelling choice because a finite frame is not a point sample. The results do not establish that the method works on a real instrument or that live scan modification is feasible.

The verified presentation package remains untouched. This benchmark should stay offline until the scan-origin convention, frame duration, Z handling and predictor model are addressed.

## Files

- `configs/benchmark.yaml` — protocols, frame times, noise levels, correlation and prediction settings.
- `predictive_drift_bench/` — simulation, correlation, estimators, metrics, experiment, plotting, report and CLI.
- `tests/` — unit tests for the correlation sign and sub-pixel recovery, estimator gauge/connectivity/robustness, metrics, causal prediction, frame generation and presentation-manifest preservation.
- `outputs/` — generated results; safe to delete and regenerate.
