# When Heat Bends the Image: From Thermal Drift to Object Detection in Atomic Force Microscopy

This directory is a small, reproducible integration that extends the original
*When Heat Bends the Image* AFM presentation from thermal drift to a downstream
detector experiment. It asks two linked questions:

- **Physics and imaging:** Why can a fixed surface appear distorted after the stage reaches its temperature plateau?
- **Downstream measurement:** Does a detector retain its accuracy when the same thermal model deforms labeled AFM images?

The extension runs on a CPU. It preserves the original presentation package, its
notebook, outputs, configs, source, checkpoints, and splits. The new material is
a controlled A/B forward-physics reproduction, an XY-only paired detector replay,
a matched clean-control fine-tune, a detector evaluation, and one new Figure 5.

The contribution is framed at three levels: **Physics** (the six-state thermal
network and thermo-mechanical drift), **Imaging** (raster sampling converts drift
into a time-smeared image), and **Machine Learning** (the detector is evaluated on
labeled images replayed through the same model). The detector is a downstream
measurement, not a new physical claim.

**Delivered run:** `run_20261217_heat_bends_detection`  
**Run manifest:** [manifest.json](outputs/run_20261217_heat_bends_detection/manifest.json)  
**Report:** [REPORT.md](outputs/run_20261217_heat_bends_detection/REPORT.md)  
**Backup appendix:** [APPENDIX.md](outputs/run_20261217_heat_bends_detection/APPENDIX.md)  
**Figure 5 (main, zoom + segmentation masks):** [PNG](outputs/run_20261217_heat_bends_detection/figures/Figure5.png), [PDF](outputs/run_20261217_heat_bends_detection/figures/Figure5.pdf)  
**Figure 5 full-frame backup:** [PNG](outputs/run_20261217_heat_bends_detection/figures/Figure5_full.png), [PDF](outputs/run_20261217_heat_bends_detection/figures/Figure5_full.pdf)  
**Figure 5 zoom metadata:** [Figure5_zoom_metadata.json](outputs/run_20261217_heat_bends_detection/figures/Figure5_zoom_metadata.json)  
**Caption:** [FIGURE5_CAPTION.md](outputs/run_20261217_heat_bends_detection/FIGURE5_CAPTION.md) and [full-frame backup caption](outputs/run_20261217_heat_bends_detection/FIGURE5_FULL_CAPTION.md)  
**Four-cue talk:** [TALK.md](outputs/run_20261217_heat_bends_detection/TALK.md)  
**Speaker notes:** [SPEAKER_NOTES.md](outputs/run_20261217_heat_bends_detection/SPEAKER_NOTES.md)  
**Extended main-talk companion notebook:** [When_Heat_Bends_the_Image_Detection_Companion.ipynb](When_Heat_Bends_the_Image_Detection_Companion.ipynb)  
**Public segmentation checkpoint check:** [SEGMENTATION_MODEL_CHECK.md](outputs/run_20261217_heat_bends_detection/SEGMENTATION_MODEL_CHECK.md)

The talk is 181 spoken words (182 if hyphenated compounds are split), inside the
requested 165-185-word range. It uses four cues: thermal lag, raster sampling,
the controlled physical result, and the detector result with limitations. The
main Figure 5 is a six-panel **zoom** view with SimuScan segmentation-label masks
and clean reference outlines; its full-frame predecessor is retained as
`Figure5_full`. Original Figures 1-4 remain in the original presentation package.
The original package's diagnostic Figure 5 (signed image error,
`04_difference_maps.png`) is preserved without renumbering in the companion
notebook's backup section; the new main-talk Figure 5 is the detector figure.
The companion notebook displays original Figures 1-4 unchanged, the zoomed Figure
5, the controlled results, and the backup links. It has one executable cell that
reads the validated retention table.

## Results

### Controlled A/B forward physics

Both programs ramp from 25 °C to 45 °C, hold for 480 s, cool for 300 s, and
recover for 900 s. Each scan starts at hold onset and lasts 240 s. Program A uses
180 s heating; Program B uses 257 s. The realized heating-rate ratio is
`180 / 257 = 0.7003891050583658`, matching the target `0.7003891050583658`.
Program A and Program B differ only in `heating_duration_s`; `name` is metadata.

| Quantity | Program A | Program B | B vs A |
| --- | ---: | ---: | ---: |
| Hold lateral drift (nm) | 36.0597 | 28.5936 | -20.7% |
| Scan-window endpoint XY (nm) | 48.2541 | 33.4140 | -30.8% |
| Scan-window maximum XY (nm) | 48.5093 | 33.7855 | -30.4% |
| Image-height RMSE (nm) | 1.3969 | 1.5395 | +10.2% |

The combined image-height RMSE decomposes on the common valid mask into
lateral-only RMSE A 1.065309 nm / B 0.920518 nm, vertical-only RMSE A 0.934420 nm
/ B 1.258871 nm, and cross-term MSE A -0.056825 nm² / B -0.062062 nm². B's
larger height residual is dominated by the vertical term; A has the larger
lateral term. The decomposition is descriptive, not a causal claim. All 12 shared
fields match the imported original `a_b_metrics.csv` with maximum absolute
difference 0.

The original temperature, sensor, XYZ, and matched reference/A/B-height figures
(original file names `00_hero.png` through `04_difference_maps.png`) are covered
by the presentation-package `MANIFEST.json` hash check and were not modified.
Original Figures 1-4 remain in the main sequence; the original diagnostic Figure
5 (signed image error) is preserved without renumbering in the companion
notebook's backup section. The original notebook hash is
`557dfa50f1bf4101c1c742c117035af4bbb4f87f6004477e47f86c376cb56d16`.

### Detector replay and matched fine-tuning

The detector receives only the XY deformation. The physical Z residual stays in
the height experiment; no nanometres were added to 8-bit SimuScan intensity. The
paired replay uses the same 16 test images and the same 240 s acquisition window
for clean, Program A, and Program B. Detector rows receive one timestamp each
from the active-line midpoint mapping; the maximum within-line XY deviation from
this row-wise approximation is 0.113165 px for A and 0.082362 px for B at the
declared 1000 nm / 512 px detector sampling. The constant scan-start displacement
is removed for the image replay; the absolute displacement remains in the
trajectory tables.

Label provenance: the source SimuScan YOLO labels are hybrid
`class cx cy w h x1 y1 x2 y2 ...`. The parser uses the bounding box fields and
then the polygon. Polygons are densified with the existing 2 px rule, transformed,
clipped, and reduced to detection boxes. The same box derivation is used for
clean images. The class mapping was verified against the source dataset YAML and
the base checkpoint: ellipse -> circle, hexagon -> hexagon, square -> rectangle,
triangle -> triangle (source indices 0->1, 1->3, 2->0, 3->2). Program A retained
120 of 128 labels after boundary clipping; Program B retained 128 of 128. The A
object set is therefore not identical to clean or B.

Primary metric: dataset-level box mAP@0.50:0.95. The same test images were used
for all arms. The base checkpoint's training-data overlap with this test split is
unknown; it remains a limitation.

| Arm | Clean | Program A | Program B |
| --- | ---: | ---: | ---: |
| Base (`geometric.pt`) | 0.7508 | 0.8144 | 0.7446 |
| Clean FT (new matched control) | 0.8532 | 0.8682 | 0.8304 |
| Drift FT (historical quick checkpoint) | 0.8582 | 0.8827 | 0.8147 |

M(c) is the primary metric; G(c) = M(m, c) - M(m, clean);
U(c) = M(Drift FT, c) - M(Clean FT, c); and
R(c) = G(Drift FT, c) - G(Clean FT, c).

| Condition | M Base | G Base | M Clean FT | G Clean FT | M Drift FT | G Drift FT | U | R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.7508 | 0.0000 | 0.8532 | 0.0000 | 0.8582 | 0.0000 | +0.0051 | 0.0000 |
| Program A | 0.8144 | +0.0637 | 0.8682 | +0.0151 | 0.8827 | +0.0245 | +0.0145 | +0.0094 |
| Program B | 0.7446 | -0.0062 | 0.8304 | -0.0228 | 0.8147 | -0.0435 | -0.0157 | -0.0207 |

The matched Clean FT control accounts for most of the absolute gain over Base.
Drift augmentation is not uniformly beneficial relative to that control: on
Program B, U = -0.0157 and R = -0.0207. The absolute Base-to-Drift clean gap is
about 0.107; the Clean FT control captures about 0.102 of it. The secondary
metric (box AP@IoU 0.50 averaged over classes) is 1.0000 for all three arms on
clean and A and 0.9381 for all three on B. The historical randomized severity
benchmark is reported in the [appendix](outputs/run_20261217_heat_bends_detection/APPENDIX.md);
it is separate from the controlled A/B replay and is not a substitute for it.

The clean FT training record is
[training_record.json](outputs/run_20261217_heat_bends_detection/clean_control/training_record.json).
The retained per-epoch table is
[results.csv](outputs/run_20261217_heat_bends_detection/clean_control/train/quick/results.csv).
The training used 168 training images per epoch (three clean exposures for each of the 56
source train images), the same 16-image validation set as the historical drift
arm, 3 epochs, 256 px input, batch 8, freeze 10, seed 2025, CPU, AMP disabled,
workers 0, no mosaic, no mixup, deterministic mode, no cache, and `best.pt`
selection on the shared validation set. The historical drift arm used the same
train source IDs, validation set, optimizer-update count, seed, preprocessing,
and selection rule. The paired replay images were not used for training or model
selection; no test image was used for checkpoint or threshold selection.

Evaluator settings: Ultralytics 8.4.244, imgsz 256, batch 8, CPU, workers 0,
`conf=0.001`, `iou=0.7`, `max_det=300`, `rect=True`, `half=False`,
split `test`. The historical evaluator omitted `rect`; in this Ultralytics
version `YOLO.val` uses the method default `rect=True`. It is passed explicitly
here for reproducibility. Setting `rect=False` lowers Base clean mAP from 0.7508
to 0.6775; that difference is an evaluator setting, not a data or checkpoint
difference. The display confidence for Figure 5 is fixed at 0.50.

### Zoom and segmentation-mask revision

The main Figure 5 was revised because the earlier full-frame box-only view made
the thermal drift hard to see. It now uses:

- a **240 × 300 detector-pixel zoom crop** of source `000040`. The crop is
  selected by a rule independent of model predictions: it must contain fully
  visible clean reference objects with a 4 px margin, and it maximizes object
  count plus mean XY drift magnitude, with ties broken by top-left position. The
  selected crop is `[0:240, 40:340]`; it contains five fully visible objects.
  See [Figure5_zoom_metadata.json](outputs/run_20261217_heat_bends_detection/figures/Figure5_zoom_metadata.json).
- **SimuScan segmentation-label masks**: additional segmentation-format copies of
  the transformed hybrid polygons are stored under each condition's
  `labels_seg/test` directory and shown as filled masks in the top row. The clean
  reference positions are drawn as dotted outlines on A and B, so the drift is
  visible as the displacement between outline and mask. The evaluator still uses
  the detection labels under `labels/test`; the mAP values are unchanged.
- a **full-frame backup** at
  [Figure5_full.png](outputs/run_20261217_heat_bends_detection/figures/Figure5_full.png)
  and [Figure5_full.pdf](outputs/run_20261217_heat_bends_detection/figures/Figure5_full.pdf)
  with [FIGURE5_FULL_CAPTION.md](outputs/run_20261217_heat_bends_detection/FIGURE5_FULL_CAPTION.md).
  Original Figures 1-4 and the original diagnostic Figure 5 remain preserved.

**Public-data / `sys` note.** The local SimuScan-AFMtools repository contains
only the `20250922_174657` geometric dataset. It has no module named `sys`; the
additional local public checkpoints are segmentation (`seg`) models:
`Bacillus_cocos.pt` and `geometric_bacillus_cocos_DNA.pt`. The real
Bacillus/cocci/DNA images are not present locally, and Zenodo API/page requests
failed in this environment. The combined segmentation checkpoint was therefore
run only as a visualization diagnostic on `000040` (confidence 0.25): it emitted
10 / 9 / 9 predictions for clean / A / B, missed `rectangle`, added duplicates,
and emitted `circularDNA` false positives. It is **not** used for the main
Figure 5 or for any detection metric; its training overlap with the local
geometric test split is unknown. Details are in
[SEGMENTATION_MODEL_CHECK.md](outputs/run_20261217_heat_bends_detection/SEGMENTATION_MODEL_CHECK.md).
If you provide the paths to the other public Bacillus/cocci/DNA images, the same
paired replay and evaluation can be extended to them.

## Reproduce

Tested with Windows PowerShell, from this directory. The detection environment
is the `afm_drift` conda environment (Python 3.9.25, torch 2.8.0+cu126,
ultralytics 8.4.244). The reporting-only commands were also tested with the
workspace `.venv` (Python 3.14, no torch, no ultralytics).

```powershell
$env:SIMUSCAN_DRIFT_SERIAL_ULTRALYTICS = "1"  # Windows harness: use the existing serial label-cache shim
conda activate afm_drift
cd heat_bends_detection
```

Regenerate the integrated figures, tables, report, and manifest from validated
outputs without retraining (no torch required):

```powershell
python -m heat_bends_detection report --run-id run_20261217_heat_bends_detection
```

The full detection pipeline from existing weights (no training; requires torch):

```powershell
python -m heat_bends_detection run --run-id run_20261217_heat_bends_detection --overwrite
```

The separate opt-in CPU training control, followed by evaluation and reporting:

```powershell
python -m heat_bends_detection train-clean-control --run-id run_20261217_heat_bends_detection --overwrite
python -m heat_bends_detection run --run-id run_20261217_heat_bends_detection --overwrite
python -m heat_bends_detection report --run-id run_20261217_heat_bends_detection
```

Individual stages, if a fresh run ID is used:

```powershell
python -m heat_bends_detection assets --run-id <run-id>
python -m heat_bends_detection physics --run-id <run-id>
python -m heat_bends_detection replay --run-id <run-id>
python -m heat_bends_detection evaluate --run-id <run-id>
python -m heat_bends_detection report --run-id <run-id>
```

The physics and report paths are torch-free. In this environment the
`heat_bends_detection physics` and `heat_bends_detection report` commands were
run with the workspace `.venv` and both succeeded without torch or ultralytics
installed. `assets`, `evaluate`, and `train-clean-control` require the detection
environment. The optional `SIMUSCAN_DRIFT_SERIAL_ULTRALYTICS` value is a
workstation compatibility setting for the existing serial label-cache shim; omit
it on a normal local terminal unless Ultralytics label caching reports a
Windows pipe/access error.

## Layout

```text
heat_bends_detection/
  heat_bends_detection/          package: config, forward, rows, assets, replay,
                                 evaluation, training, metrics, plotting, report, CLI
  configs/bridge.yaml            relative input/output roots and run settings
  configs/historical_reference.yaml  rounded user-reported reference values only
  requirements.txt               physics/report dependencies
  requirements-detection.txt     ultralytics
  requirements-dev.txt           pytest
  tests/                         unit/integration checks
  README.md
  ATTRIBUTION.md
  When_Heat_Bends_the_Image_Detection_Companion.ipynb
  outputs/run_20261217_heat_bends_detection/
    physics/                     A/B metrics, verification, decomposition, sensor summary
    trajectories/                native 1 s trajectories and metadata
    assets.json                  checkpoints, hashes, class mapping, split metadata
    paired_ab/                   clean/A/B test images, labels, labels_seg, row schedule, manifest
    severity/                    copied historical randomized severity benchmark
    evaluation/                  detection metrics, historical cross-check, predictions
    clean_control/               matched dataset, training record, results.csv, best/last weights
    figures/                     Figure5.png/PDF (zoom+masks), Figure5_full.png/PDF (backup),
                                 Figure5_zoom_metadata.json, Segmentation_model_check.png
    tables/                      report CSV tables
    REPORT.md, APPENDIX.md, FIGURE5_CAPTION.md, FIGURE5_FULL_CAPTION.md,
    TALK.md, SPEAKER_NOTES.md, SEGMENTATION_MODEL_CHECK.md
    manifest.json, preservation.json, segmentation_model_check.json
```

The original presentation package is at
`../final_release/AFM_Digital_Twin_Demo_Final`. The upstream SimuScan repository
is at `../../SimuScan-AFMtools`; the historical SimuScan-Drift outputs are at
`../simuscan_drift`. These are referenced, not modified.

## Requirements and data prerequisites

- The three relative roots in `configs/bridge.yaml`: the presentation package,
  `simuscan_drift`, and `SimuScan-AFMtools`. Override them with
  `--presentation-root`, `--simuscan-drift-root`, `--simuscan-root`, and
  `--outputs-root`.
- Presentation inputs: `src/`, `configs/instrument.yaml`,
  `configs/scan.yaml`, the two heating programs, `outputs/a_b_metrics.csv`, the
  notebook, and the original figures. The package's `MANIFEST.json` is the
  preservation reference.
- SimuScan inputs: `AppAutomatitation/models/geometric.pt` and
  `datasets/20250922_174657_YOLO` with 56 train / 8 validation / 16 test images
  and 128 clean test objects. The source labels are hybrid YOLO labels.
- Historical SimuScan-Drift inputs: the quick fine-tuned checkpoint
  `runs/simuscan_geometric/finetune/quick/weights/best.pt`, the built severity
  dataset at `runs/simuscan_geometric/dataset`, the historical evaluation JSON,
  and the historical training manifest.
- The clean-control training uses the historical `train_dataset` validation set
  (16 images) and its clean train images. It does not use the test split.
- The training/asset/evaluation commands need `ultralytics` and `torch`. The
  physics and report paths need numpy, scipy, matplotlib, pandas, Pillow, and
  PyYAML. See the three requirements files.

## Model assumptions

- **A/B forward physics.** The actual public Phase 1 API is reused unchanged.
  The six internal thermal states are four holder states (time constants 35, 70,
  100, and 150 s), a frame state (420 s, gain 0.45), and a scanner state (210 s,
  gain 0.75). Four holder sensors are read at 1 Hz with 0.035 °C observation
  noise; noise is observation-only. The seed is 2025. The scan is 192 × 192,
  frame time 240 s, trace fraction 0.8, retrace fraction 0.2; scans start at hold
  onset. The actual Phase 1 XYZ coupling matrix and six-state time constants are
  read from the presentation config and copied to
  `physics/model_configuration_summary.json`; they are not inferred from the
  headline results. The stage program is 25 -> 45 °C, hold 480 s, cool 300 s,
  recover 900 s. A/B use 180 s and 257 s heating. Percent changes are computed
  from unrounded outputs.
- **Imaging.** The physical image-height RMSE uses the combined XYZ residual on
  the common valid mask. The detector replay is XY-only and row-wise, on a
  512 × 512 detector image with a declared 1000 nm × 1000 nm field of view
  (pixel pitch 1000/512 nm). Array row 0 is the first slow-axis line; no vertical
  flip was applied. The constant scan-start displacement is removed; the
  absolute displacement is retained in the trajectory tables. No random window,
  rotation, or severity multiplier is used. The replay does not add nanometres
  to 8-bit intensity.
- **Labels.** Hybrid source labels are parsed as bounding box plus polygon; the
  polygon is used after the box. Edge densification is 2 px. Clean and drifted
  labels use the same clipping and detection-box derivation. Class mapping is
  verified. The detection evaluator uses the detection labels; segmentation-format
  copies of the transformed polygons are retained under `labels_seg/test` and are
  used only for the visualization masks. The selected display source (`000040`)
  follows a fixed rule independent of model performance: first test ID with eight
  objects, two per class, and a 5% border margin. Figure 5 uses display confidence
  0.50 and a deterministic zoom crop; its full-frame version is backup.
- **Detector arms.** Base is the upstream `geometric.pt` detection model with
  class names rectangle, circle, triangle, hexagon. Drift FT is the existing
  quick fine-tuned checkpoint. Clean FT is newly trained here with the matched
  budget. The base checkpoint records training data `./synthetic/dataset.yaml`,
  which is not present locally; its overlap with the evaluation test split is
  unknown.
- **Evaluation.** Detection-only box metrics. Primary: dataset-level box
  mAP@0.50:0.95. Secondary: box AP@IoU 0.50 averaged over classes. The test set
  was not used for selection, confidence-threshold tuning, or severity-bank
  adjustment. The controlled A/B conditions are not mild/medium/severe.

## Limitations

- Synthetic AFM-style data, 16 test images, one training seed for the new
  control, and a deterministic replay. This is exploratory, not a validated
  instrument benchmark.
- The detector receives only the XY replay; the physical Z residual is not part
  of the detector input. Image-height RMSE is not a detection predictor.
- Program A loses 8 of 128 labels at the image boundary; the evaluated A object
  set differs from clean and B.
- The base checkpoint's training overlap with the evaluation test split is
  unknown.
- No formal paired uncertainty interval was computed. The optional next step is
  to resample source IDs jointly, preserve unique IDs within each draw, and not
  average per-image AP or treat drift variants as independent.
- The historical randomized severity benchmark is separate from the controlled
  A/B replay. The full severity table is in the backup appendix.
- The local SimuScan-AFMtools repository has no module named `sys`; the other
  local public checkpoints are segmentation (`seg`) models. The real
  Bacillus/cocci/DNA public images are not present locally and Zenodo requests
  failed in this environment. The combined segmentation checkpoint is a
  visualization-only check, not a detection arm; its training overlap is unknown.
- Upstream datasets and weights are not redistributed by default; see
  [ATTRIBUTION.md](ATTRIBUTION.md).
- Raw Ultralytics training plots and `args.yaml` are pruned to keep the extension
  small and avoid retaining resolved trainer paths. The training record,
  `results.csv`, and the best/last weights are retained. The checkpoint's
  internal training metadata may still contain the trainer's resolved save path;
  the integration's own records and reports use relative paths.

## Attribution and data policy

The upstream SimuScan-AFMtools repository is CC BY 4.0; its base checkpoint
metadata internally reports AGPL-3.0 and Ultralytics version 8.3.93. Ultralytics
8.4.244 is used for evaluation. The presentation package is preserved at its
known notebook hash and manifest. The new clean-control checkpoint is a local
derived artifact and is subject to the upstream and Ultralytics terms. See
[ATTRIBUTION.md](ATTRIBUTION.md) for the component table, revision, and
preservation policy.

## Verification

The new tests cover:

- physical reproduction and exact shared-field agreement with the imported A/B
  metrics, including residual decomposition and row-time coverage;
- A/B input differences (only heating duration), class mapping, source split
  isolation (56/8/16, 128 test objects), and shared validation set;
- zero drift, constant shifts in both signs, smooth row displacement,
  non-invertible row maps, clipping/padding diagnostics, hybrid label parsing,
  and class remapping;
- metric arithmetic (M, G, U, R), matched clean-control training details, Figure
  5 and caption existence, segmentation-label copies, the deterministic zoom crop,
  the public segmentation checkpoint diagnostic, talk word count, historical
  cross-checks, preservation hashes, relative-path reporting, and torch-free
  physics/report imports.

Run them with:

```powershell
pytest -q
```

Existing SimuScan-Drift tests remain separate under `../simuscan_drift/tests`.
The original presentation package and upstream repository were not overwritten.
