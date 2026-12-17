# When Heat Bends the Image: From Thermal Drift to Object Detection in Atomic Force Microscopy

**Run:** `run_20261217_heat_bends_detection`  
**Generated:** 2026-12-17T13:56:24.955915+00:00  
**Integration:** `heat_bends_detection`  

## Central and downstream questions

- **Physics and imaging:** Why can a fixed surface appear distorted after the stage reaches its temperature plateau?
- **Downstream measurement:** Does a detector retain its accuracy when the same thermal model deforms labeled AFM images?

The contribution is framed at three levels: Physics (the six-state thermal network and thermo-mechanical drift), Imaging (raster sampling converts drift into a time-smeared image), and Machine Learning (the detector is evaluated on labeled images replayed through the same model). The physics result is the primary result. The detector is a downstream measurement of an XY-only, row-wise approximation of the physically simulated deformation; it does not replace the height experiment.

## Controlled physical comparison

| Quantity | Program A | Program B | B vs A |
| --- | --- | --- | --- |
| Heating duration (s) | 180.0000 | 257.0000 | +42.8% |
| Hold lateral drift (nm) | 36.0597 | 28.5936 | -20.7% |
| Hold-end 3D speed (nm/s) | 0.1064 | 0.0999 | -6.1% |
| Scan-window endpoint XY (nm) | 48.2541 | 33.4140 | -30.8% |
| Scan-window maximum XY (nm) | 48.5093 | 33.7855 | -30.4% |
| Image-height RMSE (nm) | 1.3969 | 1.5395 | +10.2% |

The A/B physical comparison was recomputed through the presentation package's public forward API from the existing instrument, scan, and temperature-program inputs. Both programs ramp from 25 °C to 45 °C, hold for 480 s, cool for 300 s, and recover for 900 s; each scan starts at hold onset and lasts 240 s. The heating-rate ratio is 0.700389105058366, matching the 0.700389105058366 target. Program A and Program B differ only in `heating_duration_s`; `name` is metadata. The common-mask residuals decompose into lateral-only RMSE A 1.065309 nm / B 0.920518 nm, vertical-only RMSE A 0.934420 nm / B 1.258871 nm, and cross-term MSE A -0.056825 nm² / B -0.062062 nm². The decomposition is descriptive; it does not establish a causal mechanism.

All 12 shared fields match the imported `a_b_metrics.csv` with maximum absolute difference 0.

## Detector replay

- Source split: 16 test images, 128 clean objects; source split counts were verified as train 56, validation 8, and test 16.
- The paired replay uses the same 240 s scan window for both programs. Detector rows receive one timestamp each from the midpoint of the active trace line. The maximum within-line XY deviation from that row-wise approximation was 0.113165 px for A and 0.082362 px for B at the declared 1000 nm / 512 px detector sampling.
- Pixel pitch: 1000.0 nm over 512 px in x and 1000.0 nm over 512 px in y. The constant scan-start displacement is removed for the image replay; the absolute displacement is retained in the trajectory export.
- Labels were parsed from the hybrid `class cx cy w h x1 y1 x2 y2 ...` format, the polygons were used after the bounding box, edges were densified with the existing 2 px rule, transformed, clipped, and detection boxes were derived with the same procedure for clean and drifted images. The class mapping was verified against the source dataset and the base checkpoint: ellipse -> circle, hexagon -> hexagon, square -> rectangle, triangle -> triangle.
- Program A retained 120 of 128 labels after clipping; Program B retained 128 of 128. The A label loss is part of the controlled replay and affects the evaluated object set.
- The display source is `000040`, selected by the predeclared rule described in the caption. The fixed display confidence is 0.5.
- Segmentation-format copies of the hybrid-label polygons are under the paired replay `labels_seg` directories for visualization; the evaluator still uses the detection labels. The main Figure 5 is a deterministic zoom crop of the selected image: the crop rule maximizes fully contained clean reference objects and mean XY drift, independent of model performance. Filled masks are transformed polygons; dotted clean reference outlines expose the displacement. The full-frame version is `Figure5_full`, and the crop metadata is `outputs/run_20261217_heat_bends_detection/figures/Figure5_zoom_metadata.json`.

## Detection result

Evaluator settings: imgsz 256, batch 8, device cpu, workers 0, conf 0.001, iou 0.7, max_det 300, rect True, half False, split test. The historical evaluator used the Ultralytics `val` method default `rect=True`; this is passed explicitly here. No test-set threshold tuning was performed.

Primary metric M(c) is dataset-level box mAP@0.50:0.95. G(c) = M(m, c) - M(m, clean), U(c) = M(Drift FT, c) - M(Clean FT, c), and R(c) = G(Drift FT, c) - G(Clean FT, c). Positive U means the drift arm is higher than the matched clean control on condition c; positive R means a smaller relative degradation (or larger relative gain) than the clean control. Without the Clean FT arm, U and R would be unidentified and a higher drifted score than Base alone would not establish improved retention.

| Condition | M Base | G Base | M Clean FT | G Clean FT | M Drift FT | G Drift FT | U | R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | 0.7508 | +0.0000 | 0.8532 | +0.0000 | 0.8582 | +0.0000 | +0.0051 | +0.0000 |
| A | 0.8144 | +0.0637 | 0.8682 | +0.0151 | 0.8827 | +0.0245 | +0.0145 | +0.0094 |
| B | 0.7446 | -0.0062 | 0.8304 | -0.0228 | 0.8147 | -0.0435 | -0.0157 | -0.0207 |

The same paired conditions for the secondary metric (box AP@IoU 0.50 averaged over classes) are:

| Condition | Base | Clean FT | Drift FT |
| --- | --- | --- | --- |
| Clean | 1.0000 | 1.0000 | 1.0000 |
| A | 1.0000 | 1.0000 | 1.0000 |
| B | 0.9381 | 0.9381 | 0.9381 |

The matched Clean FT control is available. On the clean replay it scores 0.8532 versus 0.8582 for Drift FT (U = +0.0051). On Program B, U = -0.0157 and R = -0.0207; on Program A, U = +0.0145 and R = +0.0094. These are descriptive contrasts on 16 images, not an uncertainty-qualified estimate of retention. The relative effect of drift augmentation is condition-dependent: it is positive on A and negative on B in this run. The detector replay is XY-only, and image-height RMSE (which includes Z) is not a detection predictor: A has higher image-height RMSE than clean but higher detection mAP, while B has the highest image-height RMSE and lower detection mAP than A. Program A also retains 120 of 128 labels, so the A-condition object set is not identical to clean or B.

## Training arms

- **Base:** original `geometric.pt`, imported unchanged.
- **Drift FT:** pre-existing quick fine-tuned checkpoint, imported unchanged.
- **Clean FT:** newly trained in this run.

Clean FT used the same initialization, 168-image training exposure per epoch (3 clean exposures per each of 56 source train images), 16-image validation set, 3 epochs, imgsz 256, batch 8, freeze 10, seed 2025, device cpu, AMP False, workers 0, mosaic 0.0, and best.pt selection on the shared validation set. The training record is `outputs/run_20261217_heat_bends_detection/clean_control/training_record.json`.

The historical Drift FT and the new Clean FT share source train IDs, validation set, optimizer-update count, seed, preprocessing, and checkpoint-selection rule. The A/B paired replay images were not used for training or model selection. The base checkpoint records training data at `./synthetic/dataset.yaml`; that training set is not present locally, so its overlap with this test split is unknown.

## Limitations and scope

- The detector regime is synthetic: 16 test images, one training seed for the new control, and a deterministic replay. It is exploratory, not a validated instrument benchmark.
- The detector receives 8-bit SimuScan-like images deformed only in XY. No nanometre-to-intensity conversion was applied, and the physical Z residual is not part of the detector input.
- Program A loses labels at the image boundary because its XY displacement is larger; the evaluated object set differs from clean and from Program B.
- The base checkpoint's source training data are not included locally. Its overlap with the evaluation test split is unknown.
- No formal paired uncertainty interval is reported. Resampling source IDs jointly and preserving repeated draws would be the appropriate next step; per-image AP averaging or treating drift variants as independent would be incorrect.
- The historical severity benchmark is preserved separately. The controlled A/B conditions (program A and program B) are not mild/medium/severe and must not be described as such.
- The local SimuScan-AFMtools repository has no `sys` module; the other local public checkpoints are segmentation (`seg`) models. The public combined segmentation checkpoint was run only as a diagnostic on source 000040 (see `SEGMENTATION_MODEL_CHECK.md`). It is not one of the detection arms and is not used for any detection metric. The local repository contains only the 20250922 geometric dataset; the real Bacillus/cocci/DNA public images are not present and Zenodo requests failed in this environment.

## Provenance and reproducibility

- Physical verification against the imported `a_b_metrics.csv`: matched True.
- Class mapping verified: True.
- Historical severity re-evaluation comparison: available.
- Original presentation manifest all-listed-files match: True; upstream SimuScan clean at commit dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3. The original temperature, sensor, XYZ, and matched reference/distorted-height figures are covered by this manifest check and were not modified. The original package's diagnostic Figure 5 (signed image error) is preserved without renumbering in the companion notebook's backup section; the new main-talk Figure 5 is the detector figure.
- Regenerate this report from validated outputs without retraining: `python -m heat_bends_detection report --run-id run_20261217_heat_bends_detection`.

The extended main-talk companion notebook is at the integration root; it keeps original Figures 1-4 in the main sequence, adds the new Figure 5, and places the original diagnostic Figure 5 and the full severity table in backup. The run directory contains the machine-readable CSV/JSON outputs, `APPENDIX.md`, `FIGURE5_CAPTION.md`, `Figure5.png`/`.pdf`, the trajectory tables, and the run manifest.
