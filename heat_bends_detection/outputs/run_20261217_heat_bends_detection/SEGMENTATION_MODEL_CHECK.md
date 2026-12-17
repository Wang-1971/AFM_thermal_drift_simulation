# Public SimuScan segmentation checkpoint check

Source image: `000040`. Settings: confidence 0.25, IoU 0.7, imgsz 256, CPU.

This is a visualization-only check of the public combined segmentation checkpoint `../../SimuScan-AFMtools/AppAutomatitation/models/geometric_bacillus_cocos_DNA.pt`. It is not one of the detection arms and is not used for any mAP value. Training overlap with the local geometric test split is unknown.

| Condition | Predictions | Geometry-class predictions | Non-geometry | Class counts |
| --- | ---: | ---: | ---: | --- |
| clean | 10 | 10 | 0 | {'hexagon': 4, 'circle': 2, 'triangle': 4} |
| program_A | 9 | 8 | 1 | {'hexagon': 4, 'circle': 2, 'triangle': 2, 'circularDNA': 1} |
| program_B | 9 | 8 | 1 | {'circle': 2, 'hexagon': 2, 'triangle': 4, 'circularDNA': 1} |

The checkpoint misses the `rectangle` class, adds duplicates, and emits a `circularDNA` false positive on the geometric images. The main Figure 5 therefore uses the ground-truth SimuScan segmentation polygons. The local repository contains only the 20250922 geometric dataset; the real Bacillus/cocci/DNA public images are not present locally and Zenodo requests failed in this environment. No module named `sys` exists in the local repository; the public checkpoints use `seg`.

Diagnostic figure: [outputs/run_20261217_heat_bends_detection/figures/Segmentation_model_check.png](outputs/run_20261217_heat_bends_detection/figures/Segmentation_model_check.png)
