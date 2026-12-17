# When Heat Bends the Image — A Digital Twin of Thermal Drift in AFM

**Run from this directory**

```bash
python -m pip install -r requirements.txt
jupyter lab When_Heat_Bends_the_Image.ipynb
```

or execute the notebook non-interactively:

```bash
jupyter nbconvert --to notebook --execute --inplace When_Heat_Bends_the_Image.ipynb
```

**Main figure:** `outputs/00_hero.png`

**One-sentence conclusion:** The stage set-point is not the sample: finite holder, frame and scanner time constants keep the relative XYZ drift and raster distortion evolving through the holding period; in this synthetic A/B, the slower heating program lowers the hold-period lateral drift (36.06 → 28.59 nm) but raises the common-valid image-height RMSE (1.397 → 1.539 nm).

This is a non-sealed synthetic **forward** demonstration. It was run from a clean kernel; all results in the notebook are computed in that run. No sealed protocol, Phase 3B/3C, Phase 4 correction, neural network, tuning, or hardware control was executed. Historical results are not read or overwritten.

## Programs and controlled change

- **A:** `configs/fast_heating.yaml` (180 s heating, 480 s hold, 300 s cooling, 900 s recovery; 25 → 45 °C).
- **B:** `configs/program_b_heating_rate_0p7.yaml` (257 s heating; hold, cooling, recovery, start/target unchanged). The requested 0.7× heating rate is **0.7004×** on the 1 s grid. The only active change is heating duration; the holding/scan start shifts from 180 s to 257 s and the total from 1860 s to 1937 s.
- Both runs use the same `configs/instrument.yaml`, `configs/scan.yaml`, reference surface, raster pixels, sensor-noise settings and seed (2025), and the same scan offset relative to the hold start. Both 240 s scans finish inside the simulated time range.

**Program B independence:** B is a new public synthetic control created for this demonstration. It was not used in model setup, fitting or parameter selection; it changes only the heating duration. P5 was source-verified as a Phase 2 test-only program, but it changes both heating and hold duration, so it is not used for this controlled A/B and is not included in the run.

## Model and limits

The Phase 1 forward model is a fixed illustrative six-state lumped thermal network with four holder states (35, 70, 100, 150 s), a frame state (420 s, gain 0.45) and a scanner state (210 s, gain 0.75). Four virtual sensors at the holder corners (NW, NE, SW, SE) observe the holder states with 0.035 °C Gaussian noise at 1 Hz; the noise is observation-only. The XYZ coupling is the Phase 1 illustrative matrix, not the Phase 2 calibrated M3. The Phase 2 0.75/0.75/0.20 nm observation noise is not a Phase 1 setting and is not used here. The 36.06/27.92 nm fast/slow values in the historical report are **not** used for B; the new B values are computed here.

F1 is the prior-calibrated forecasting strategy and is not used by this forward demonstration. F1 has no standalone frozen manifest; the Phase 3A.3 frozen manifest is a gate freeze, not an F1 freeze. The corrected Phase 3A.3 statement is included in the notebook:

> In the primary synthetic frame-based evaluation, the online gate increased mean pixel-time XY RMSE by 0.0462 nm relative to F1. Defined as RMSE(F1) − RMSE(gate), mean improvement was −0.0462 nm (95% group bootstrap CI −0.1689 to 0.0529 nm). Across six instruments and five fixed programs, 6 of 30 combinations worsened by more than 0.05 nm. The gate missed the benefit and safety criteria. We retained F1 as the forecasting reference. Phase 3C remains paused.

All results are synthetic; real AFM behavior is unknown. Phase 4 scan correction is intentionally skipped. The package is self-contained: `src/` contains only the non-sealed Phase 1 modules needed by the notebook; `configs/` contains the forward inputs; `outputs/` contains the figures and A/B table produced by the executed notebook.
