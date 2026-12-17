# Speaker notes: When Heat Bends the Image

**Run:** `run_20261217_heat_bends_detection`  
**Companion talk:** `TALK.md` (four cues, 181 spoken words, about 90 seconds)  
**New figure:** `figures/Figure5.png` and `figures/Figure5.pdf`  
**Main report:** `REPORT.md`; **backup:** `APPENDIX.md`

## Framing

The central question is retained from the original presentation: *Why can a fixed surface appear distorted after the stage reaches its temperature plateau?* The new downstream question is: *Does a detector retain its accuracy when the same thermal model deforms labeled AFM images?* Keep those two questions distinct. The physics and imaging result is primary. The detector is a downstream measurement of an XY-only replay; it is not a new physical measurement and not a validation of a real instrument.

The title and three levels are:

1. **Physics:** a six-state thermal network and thermo-mechanical drift, driven by the stage temperature program.
2. **Imaging:** raster sampling converts continuous drift into a time-smeared image; the fixed reference surface is sampled at moving coordinates.
3. **Machine learning:** labeled SimuScan images are replayed through the same model, and detectors are evaluated on paired conditions.

Earlier forecasting work is out of scope for this short demonstration and is not part of the spoken script or the new claims.

## Cue 1 -- Thermal lag (about 20 s)

Spoken cue: *When the stage reaches its temperature plateau, the sample is not at rest. Plateau does not mean stationary. The holder, frame, and scanner relax at different rates. Why can a fixed surface still appear distorted after the stage reaches its plateau?*

Talking points:

- The stage setpoint reaches 45 °C at the end of heating (Program A: 180 s; Program B: 257 s). The stage then holds for 480 s, cools for 300 s, and recovers for 900 s.
- The public Phase 1 forward model has six internal thermal states: four holder states with time constants 35, 70, 100, and 150 s, a frame state with time constant 420 s and gain 0.45, and a scanner state with time constant 210 s and gain 0.75. The model reuses the actual configuration from the presentation package.
- The four holder sensors are virtual observation channels at 1 Hz. Their noise has standard deviation 0.035 °C and is observation-only; it is not a hidden input to the drift.
- The actual Phase 1 XYZ coupling matrix is reused from `configs/instrument.yaml`; it is not inferred from the headline results. The matrix and time constants are copied into `physics/model_configuration_summary.json`.
- The answer to the central question is not that the stage is still ramping. It is that the stage setpoint is not the sample state. Holder, frame, and scanner continue to relax after the stage plateau, and the raster samples those changing coordinates over 240 s.

Relevant original figures (left unchanged and covered by the presentation-package manifest check): `00_hero.png`, `01_programs_thermal_sensors.png`, and `02_pixel_timing_decomposition.png` in the original presentation package.

## Cue 2 -- Raster sampling (about 20 s)

Spoken cue: *A 240-second raster samples row by row while drift continues, so each row sees different displacement. The image is a time sequence. Controlled comparison changes only heating duration: 180 seconds for A, 257 for B. The ratio is 0.7004.*

Talking points:

- The physical scan is 192 × 192, with a 240 s frame, trace fraction 0.8, and retrace fraction 0.2. Each scan begins at hold onset and samples the first 240 s of the 480 s hold.
- Program B uses a 257 s heating duration, so its realized heating-rate ratio is 180 / 257 = 0.7003891050583658. The programs differ in `heating_duration_s`; the program name is metadata.
- Each detector row receives a time from the actual raster schedule. The physical row-midpoint times are consistent with the acquisition times; the detector row correspondence is derived from the actual scan geometry rather than from a uniform guess.
- The row-wise approximation is not the full physical image. The maximum within-line XY deviation from the row-midpoint approximation is 0.1131645654451646 px for Program A and 0.0823622761540309 px for Program B at the declared 1000 nm / 512 px detector sampling. This is small but nonzero; it is a limitation of the replay, not a property of the physical scan.
- The image-height RMSE includes Z. The detector replay applies only XY and does not add nanometres to 8-bit SimuScan intensity. The constant scan-start displacement is removed for the image replay; the absolute displacement is retained in the trajectory export. The trajectory tables are at the native 1 s output grid, with units, time origin, displacement reference, hashes, and scan geometry in the metadata.

## Cue 3 -- Controlled physical result (about 25 s)

Spoken cue: *A has 36.06 nanometres of hold drift; B has 28.59, 20.7 percent less. But B's height RMSE is 1.539 nanometres versus A's 1.397, 10.2 percent more. B's extra error is mostly vertical; the detector sees only lateral drift. The difference is the heating program, not the surface.*

Exact recomputed values (use the CSV/JSON for full precision):

- Hold lateral drift: A = 36.059706004040166 nm; B = 28.593610272366927 nm. B is 20.71% lower.
- Scan-window endpoint XY displacement: A = 48.254082513139274 nm; B = 33.41395735796528 nm. B is 30.75% lower.
- Scan-window maximum XY displacement: A = 48.509253272997434 nm; B = 33.785457291961094 nm. B is 30.35% lower.
- Image-height RMSE over the common valid mask: A = 1.3968532356930765 nm; B = 1.539495980254263 nm. B is 10.21% higher.
- Residual decomposition on the common valid mask: lateral-only RMSE A = 1.0653089715894104 nm / B = 0.9205179288009269 nm; vertical-only RMSE A = 0.9344201545950476 nm / B = 1.2588712683235104 nm. In squared-error terms, B's larger combined residual is dominated by its vertical term; A has the larger lateral term. B's vertical residual is larger, while B's lateral residual is smaller.
- The combined squared-error decomposition closes to about 1e-16 nm²; the small numerical residual is recorded in `physics/residual_decomposition.csv`.
- Every shared field matches the imported `a_b_metrics.csv` with maximum absolute difference 0. The user-reported rounded values (36.06 / 28.59 nm and 1.397 / 1.539 nm) are a cross-check, not inputs to the computation.

Do not turn the decomposition into a causal claim. It shows the algebraic composition of the image-height residual. The phase interaction and the coupling matrix produce the trajectories; a decomposition of the residual does not establish which microscopic parameter caused which part.

Relevant original figures: `03_reference_A_B_images.png` and `04_difference_maps.png`. The height-RMSE ordering does not by itself determine detection accuracy: Program A has higher image-height RMSE than clean but higher detection mAP; Program B has the highest image-height RMSE and lower detection mAP than A. The detector input is an XY-only replay.

## Cue 4 -- Detection result and limitations (about 25 s)

Spoken cue: *Detection is a downstream measurement: the same sixteen images were replayed in XY over 240 seconds. A matched clean control reaches 0.853 box mAP; the drift arm reaches 0.858 but loses 0.021 more on B. Retention is not uniform. Synthetic, one seed, sixteen images; base overlap unknown. A detector must be tested, not assumed.*

Experiment:

- Source dataset: 56 train, 8 validation, and 16 test images, with 128 test objects. Split counts and the 128-object clean count were verified. Test IDs are preserved by source filename. The paired replay uses the same 16 test images in three conditions: clean, Program A, and Program B.
- Labels: the SimuScan YOLO labels are hybrid `class cx cy w h x1 y1 x2 y2 ...`. The parser uses the bounding box fields and the polygon after it. Polygons are densified with the existing 2 px rule, transformed, clipped, and then reduced to detection boxes. The clean condition uses the same box derivation.
- Class mapping: source names `ellipse, hexagon, square, triangle` map to target names `rectangle, circle, triangle, hexagon` as 0→1, 1→3, 2→0, 3→2. The mapping was verified against the source dataset YAML and the base checkpoint names.
- Replay transforms: row-wise XY displacements from the exported trajectory, 512 × 512 detector images, 1000 nm field of view, pixel pitch 1000/512 nm. No random window, rotation, or severity multiplier. The scan-start offset is removed. The maximum within-line approximation error is about 0.11 px for A and 0.08 px for B.
- Clipping: Program A retains 120 of 128 labels after boundary clipping; Program B retains 128 of 128. The A-condition evaluation is therefore on a different, smaller object set. This is a confound for A vs clean and for A vs B.
- Display source: test image `000040`, selected by a rule fixed before looking at model performance: first test ID with eight objects, two per class, and a 5% border margin. Figure 5 uses a fixed display confidence of 0.50. The ground truth is the transformed hybrid-label box; the model predictions are overlaid only if legible.
- Arms:
  - **Base:** original SimuScan-AFMtools `geometric.pt`; detection model, class names `rectangle, circle, triangle, hexagon`.
  - **Drift FT:** pre-existing quick fine-tuned checkpoint from `simuscan_drift`.
  - **Clean FT:** newly trained here from `geometric.pt` with the matched quick budget.
- Clean FT training details (not in the spoken script): 3 epochs, imgsz 256, batch 8, freeze 10, seed 2025, CPU, AMP disabled, workers 0, no mosaic, no mixup, deterministic, cache off, 168 training exposures per epoch (3 clean exposures for each of the 56 source train images), 16-image validation set copied from the same historical training dataset, and best.pt selection on the shared validation set. Optimizer updates per epoch: 168 / 8 = 21; three epochs = 63 updates, matching the drift arm.
- The drift arm was trained on 168 total exposures (one clean plus two drift variants per source image) with the same train source IDs and the same 16-image validation set. The historical severity re-evaluation reproduces the imported full-precision values for Base and Drift FT.

Primary metric results (box mAP@0.50:0.95, clean/Program A/Program B):

| Arm | Clean | A | B |
| --- | --- | --- | --- |
| Base | 0.7508 | 0.8144 | 0.7446 |
| Clean FT | 0.8532 | 0.8682 | 0.8304 |
| Drift FT | 0.8582 | 0.8827 | 0.8147 |

The matched-control comparison (M, G, U, R):

- On clean, U = +0.0051. On A, U = +0.0145 and R = +0.0094. On B, U = -0.0157 and R = -0.0207.
- The absolute gain of the drift arm over Base is real for this run, but most of it is also present in the matched Clean FT control. The drift augmentation does not uniformly improve retention; relative to Clean FT it is better on A and worse on B.
- The historical severity table is in `APPENDIX.md`: Base 0.7508 / 0.7681 / 0.7433 / 0.7468 and Drift FT 0.8582 / 0.8657 / 0.8194 / 0.8285 for clean / mild / medium / severe. Clean FT scores 0.8532 / 0.8687 / 0.8352 / 0.8295. The severity benchmark is separate from the controlled A/B replay and is not a substitute for it.
- Secondary metric (box AP@IoU 0.50 averaged over classes): Base/Clean FT/Drift FT are all 1.0000 on clean and A; on B all three are 0.9381. The primary metric is the main detection result.
- The single-seed, 16-image design does not support a formal retention claim. No paired uncertainty interval was computed. If that analysis is added, resample source IDs jointly, preserve unique IDs within each draw, and do not average per-image AP or treat drift variants as independent.

## Evaluator notes

- Ultralytics 8.4.244. The historical evaluator omitted `rect`; `YOLO.val` has method default `rect=True`. The new evaluator sets `rect=True` explicitly, along with validation defaults `conf=0.001`, `iou=0.7`, and `max_det=300`; imgsz 256, batch 8, CPU, workers 0, `plots=False`, `verbose=False`, `half=False`.
- Setting `rect=False` would lower the Base clean mAP from 0.7508 to 0.6775. This was diagnosed as an evaluator-setting difference, not a data or checkpoint difference. The final comparison uses the historical effective setting for continuity and applies it to every arm. It is an evaluator setting, not a test-set-tuned confidence threshold.
- No test image was used for training, checkpoint selection, confidence-threshold selection, or severity-bank adjustment. The clean FT used only source train images; all arms used the same test split.

## Limitations and likely questions

- **Why is Program A's detection mAP higher than clean?** Program A has a smaller retained label set (120 of 128) after boundary clipping, and the dropped objects are boundary objects. The evaluated object set differs. Do not present A's higher score as evidence that drift helps detection.
- **Does the image-height RMSE predict detection mAP?** No claim is made. The detector sees only approximately XY; Z remains in the physical height experiment. A has higher image-height RMSE than clean but higher detection mAP; B has the highest image-height RMSE and lower detection mAP than A.
- **Is the base checkpoint overlap with the test split known?** Unknown. `geometric.pt` records its training data as `./synthetic/dataset.yaml`; that training data is not present locally and no itemized image list is available. This is a limitation of the upstream asset, not something the demonstration can resolve.
- **Why is Base clean 0.7508 but Drift FT clean 0.8582?** The Drift FT is a fine-tuned checkpoint on the SimuScan train split; the Clean FT control separates that fine-tuning effect from the drift augmentation. The absolute Base-to-Drift gap is about 0.107; the Clean FT control captures about 0.102 of it. The remaining clean difference is about 0.005.
- **Is the clean control matched?** Yes: same initialization, same 56 source train IDs, same 168 images per epoch (three clean exposures each), same 16-image validation set, same optimizer-update count, 3 epochs, imgsz 256, batch 8, freeze 10, seed 2025, CPU, AMP off, workers 0, no mosaic or mixup, and best.pt selection.
- **Why not report the historical severity advantage as retention?** The historical Base and Drift FT severity values match exactly, but the historical comparison lacked a clean fine-tuned control. The new Clean FT shows that most of the absolute fine-tuning gain is not specific to drift augmentation. The controlled A/B result is condition-dependent.
- **What are the errors/limitations?** Synthetic AFM-style images; 16 test images; one training seed for the new control; deterministic replay; no real AFM or instrument validation; no formal paired uncertainty; A label clipping; XY-only row-wise replay; base training overlap unknown; the upstream dataset and base/drift weights are not redistributed by this integration. The new Clean FT checkpoint is a local derived artifact and is subject to upstream and Ultralytics terms.
- **What about the original severity figures and historical values?** They remain unchanged and are covered by the preservation manifest. The severity table is in `APPENDIX.md`; the controlled A/B conditions must not be described as mild/medium/severe.
- **What about the original talk?** The original three-cue talk and the original Figures 1-4 are preserved. This integration adds Figure 5 and the four-cue talk here. The central question and the A/B physical result remain consistent.
- **What reproduces what?** `python -m heat_bends_detection report --run-id run_20261217_heat_bends_detection` regenerates figures, tables, report, and manifest from validated outputs without retraining. `physics` redoes the forward physics and trajectory export without torch. The clean-control training is the separate opt-in `train-clean-control` command. The README records the exact tested PowerShell sequence.

## Revision: zoom, segmentation masks, and the public-data check

The spoken script remains 181 words. The visual main Figure 5 now uses a
240 x 300 detector-pixel zoom crop of source `000040`, selected by the
deterministic rule in `figures/Figure5_zoom_metadata.json` (five fully visible
clean objects, mean XY drift 16.23 px for A and 11.64 px for B). Filled masks are
the transformed SimuScan hybrid-label polygons; dotted outlines are clean
reference positions. The full-frame version is retained as `Figure5_full`, and
the original diagnostic Figure 5 remains in the original package's backup
section. The detection mAP values are unchanged because the evaluator still uses
the detection labels; the additional segmentation-format labels are under
`labels_seg/test` for visualization only.

The local SimuScan-AFMtools repository has no module named `sys`. The available
public checkpoints beyond `geometric.pt` are segmentation (`seg`) models:
`Bacillus_cocos.pt` (bacillus/cocos) and `geometric_bacillus_cocos_DNA.pt`
(combined geometric + biological). The combined new checkpoint was tested only as
a diagnostic on source `000040` at confidence 0.25: it returned 10 / 9 / 9
predictions for clean / A / B, missed `rectangle`, added duplicate masks, and
emitted `circularDNA` false positives. It is not part of the detection arms or
main Figure 5, and its training overlap with the local geometric test split is
unknown. The real Bacillus/cocci/DNA public images are not present locally;
Zenodo requests failed in this environment. If those public images are supplied,
the same paired replay can be extended. If `sys` meant the SimuScan
system/generator settings rather than `seg`, identify the specific config or
panel for the next pass.
