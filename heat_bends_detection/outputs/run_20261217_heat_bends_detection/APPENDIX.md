# Appendix: diagnostics and full severity benchmark

**Run:** `run_20261217_heat_bends_detection`

This appendix is backup material. The controlled A/B conditions are not the severity benchmark; the full severity table is reported here separately.

## Full randomized severity benchmark

| Condition | M Base | G Base | M Clean FT | G Clean FT | M Drift FT | G Drift FT | U | R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | 0.7508 | +0.0000 | 0.8532 | +0.0000 | 0.8582 | +0.0000 | +0.0051 | +0.0000 |
| Mild | 0.7681 | +0.0174 | 0.8687 | +0.0155 | 0.8657 | +0.0074 | -0.0030 | -0.0081 |
| Medium | 0.7433 | -0.0075 | 0.8352 | -0.0180 | 0.8194 | -0.0389 | -0.0158 | -0.0209 |
| Severe | 0.7468 | -0.0040 | 0.8295 | -0.0236 | 0.8285 | -0.0297 | -0.0010 | -0.0061 |

The historical severity benchmark was copied from the existing `simuscan_drift` randomized drift bank test subsets. It was re-evaluated with the same fixed evaluator settings. The clean and severity results reproduce the imported historical full-precision values for Base and Drift FT; the user-reported rounded values are retained as a separate cross-check in `tables/historical_crosscheck.csv`.

## Residual decomposition

| Program | XY-only RMSE (nm) | Z-only RMSE (nm) | Cross-term MSE (nm²) | Combined RMSE (nm) | Decomposition residual (nm²) |
| --- | --- | --- | --- | --- | --- |
| A | 1.065309 | 0.934420 | -0.056825 | 1.396853 | 8.33e-17 |
| B | 0.920518 | 1.258871 | -0.062062 | 1.539496 | -3.61e-16 |

## Within-line approximation and trajectory checks

| Program | Max within-line XY (nm) | Max within-line XY (px) | Median within-line XY (px) |
| --- | --- | --- | --- |
| A | 0.221025 | 0.113165 | 0.023799 |
| B | 0.160864 | 0.082362 | 0.019311 |

Trajectory tables are written at the native 1 s temperature-program output grid. The trajectory metadata records time origin, absolute and scan-relative displacement references, units, scan geometry, source hashes, and environment. The physical scan row-midpoint times are reproduced from the actual acquisition schedule.

## Sensor and temperature summary

| Program | Stage at hold start (°C) | Stage at hold end (°C) | Holder mean at hold start (°C) | Holder mean at hold end (°C) | Frame at hold end (°C) | Scanner at hold end (°C) | Sensor noise RMS (°C) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 45.0000 | 45.0000 | 37.0073 | 44.8603 | 31.0218 | 38.1593 | 0.03455 |
| B | 45.0000 | 45.0000 | 38.8034 | 44.8863 | 31.2578 | 38.4096 | 0.03450 |

## Clean control training

Initialization: `../../SimuScan-AFMtools/AppAutomatitation/models/geometric.pt` (SHA-256 `d8a40f7f42857cf1bd005ba88f3c615f699256b2169894d370fee5dea9f3f5cd`). Training data: `outputs/run_20261217_heat_bends_detection/clean_control/dataset/dataset.yaml`. Train images 168, validation images 16, clean exposures per source per epoch 3, epochs 3, batch 8, freeze 10, seed 2025, device cpu, AMP False, workers 0, mosaic 0.0. Best weights: `outputs/run_20261217_heat_bends_detection/clean_control/train/quick/weights/best.pt` (SHA-256 `b9a37f546996c516dc35536819ebb2bab77eb0d9cde6a29f34447c713ade02d4`). Selection: Ultralytics best.pt on the same validation set used by the drift arm.

The raw Ultralytics training plots and `args.yaml` are pruned to keep this extension small and to avoid retaining resolved trainer paths. The checkpoint's internal metadata may still contain the trainer's resolved save path; the integration's own configuration, training record, assets, trajectories, report, and manifest use relative paths. The `results.csv` table and the best/last weights are retained.

## Figure 5 zoom and segmentation-label masks

The main Figure 5 uses the crop `[0, 40, 240, 340]` of source image `000040`, with 5 fully contained clean objects. Rule: Candidate crops on a fixed grid; require fully contained clean reference objects with the configured margin; maximize object count and mean XY drift magnitude; break ties by top-left position. Model predictions are not used. Candidate grid: 8 px; object margin: 4.0 px; minimum objects: 3. Mean XY drift over the crop rows is 16.229 px for A and 11.640 px for B. The filled masks are the transformed SimuScan hybrid-label polygons; the dotted outlines are the clean reference positions. The full-frame backup is `Figure5_full`.

Segmentation-format labels are additional copies of the transformed hybrid polygons; the evaluator uses the detection labels under `labels/test`. The model predictions in Figure 5 remain detection boxes, not segmentation metrics.

## Public SimuScan segmentation checkpoint check

Checkpoint: `../../SimuScan-AFMtools/AppAutomatitation/models/geometric_bacillus_cocos_DNA.pt` (task `segment`). This is a visualization-only check at confidence 0.25; it is not one of the detection arms and is not used for any mAP value. Training overlap with the local geometric test split is unknown. The combined checkpoint misses `rectangle`, adds duplicates, and emits `circularDNA` false positives; the main Figure 5 therefore uses ground-truth hybrid-label polygons.

| Condition | Predictions | Geometry-class predictions | Non-geometry | Class counts |
| --- | --- | --- | --- | --- |
| clean | 10 | 10 | 0 | {'hexagon': 4, 'circle': 2, 'triangle': 4} |
| program_A | 9 | 8 | 1 | {'hexagon': 4, 'circle': 2, 'triangle': 2, 'circularDNA': 1} |
| program_B | 9 | 8 | 1 | {'circle': 2, 'hexagon': 2, 'triangle': 4, 'circularDNA': 1} |

Diagnostic figure: `outputs/run_20261217_heat_bends_detection/figures/Segmentation_model_check.png`. The second local public checkpoint `../../SimuScan-AFMtools/AppAutomatitation/models/Bacillus_cocos.pt` is a bacillus/cocos segmentation model and is not applicable to the geometric dataset.

The local SimuScan-AFMtools repository contains only the 20250922 geometric dataset; the real Bacillus/cocci/DNA public images are not present locally and Zenodo requests failed in this environment. The local repository has no module named `sys`; the public checkpoints use `seg`.

## Condition diagnostics

| Condition | Images | Total objects | Kept | Dropped | Clipped | Out-of-domain sampling | Valid sampling | Max \|dx\| (px) | Max \|dy\| (px) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 16 | 128 | 128 | 0 | 0 | 0.00000 | 1.00000 | 0.0000 | 0.0000 |
| program_A | 16 | 128 | 120 | 8 | 8 | 0.02475 | 0.97525 | 15.4525 | 21.3868 |
| program_B | 16 | 128 | 128 | 0 | 8 | 0.01680 | 0.98320 | 9.3236 | 16.2907 |

## Original-artifact preservation

Presentation package manifest check: 25 files checked, 0 mismatches. Upstream SimuScan commit `dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3` with clean working tree: True.

Ultralytics label cache files under historical benchmark directories are tool-generated caches and are excluded from the original-artifact preservation claim. The original notebook, package outputs, checkpoints, source splits, and the upstream repository were not written by the integration.

## Source configuration

- Instrument: `../final_release/AFM_Digital_Twin_Demo_Final/configs/instrument.yaml` (SHA-256 `486e51127ede98ece63762e2e99f6e7ae0f00b68325023e60efe00401dcf7a4c`).
- Base checkpoint: `../../SimuScan-AFMtools/AppAutomatitation/models/geometric.pt` (SHA-256 `d8a40f7f42857cf1bd005ba88f3c615f699256b2169894d370fee5dea9f3f5cd`).
- Scan: `../final_release/AFM_Digital_Twin_Demo_Final/configs/scan.yaml`.
- Program A: `../final_release/AFM_Digital_Twin_Demo_Final/configs/fast_heating.yaml`.
- Program B: `../final_release/AFM_Digital_Twin_Demo_Final/configs/program_b_heating_rate_0p7.yaml`.
- The actual Phase 1 XYZ coupling matrix and six-state time constants are copied into `physics/model_configuration_summary.json`; they were read from the presentation configs, not inferred from headline results.
