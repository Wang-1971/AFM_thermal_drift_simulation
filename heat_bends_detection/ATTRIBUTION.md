# Attribution, licenses, and data policy

This integration uses existing local assets. It does not redistribute the upstream
dataset or the base or historical drift checkpoints. It writes derived evaluation
images, labels, figures, tables, and a new clean-control checkpoint under its own
run directory.

## Upstream components

| Component | Local location | Revision | Terms |
| --- | --- | --- | --- |
| SimuScan-AFMtools | `../../SimuScan-AFMtools` | Git `dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3` (clean) | Repository `LICENSE` and `README`; the repository is distributed under CC BY 4.0. The YOLO base checkpoint `AppAutomatitation/models/geometric.pt` internally reports `license: AGPL-3.0` and Ultralytics version 8.3.93. |
| SimuScan-AFMtools dataset | `../../SimuScan-AFMtools/datasets/20250922_174657_YOLO` | Local split used unchanged | Attribution to the SimuScan-AFMtools authors; source images are not copied as a complete dataset. |
| SimuScan-Drift | `../simuscan_drift` | Local project; no Git revision available | Local add-on and historical quick fine-tuned checkpoint `runs/simuscan_geometric/finetune/quick/weights/best.pt`; the historical randomized severity benchmark. |
| When Heat Bends the Image | `../final_release/AFM_Digital_Twin_Demo_Final` | Notebook SHA-256 `557dfa50f1bf4101c1c742c117035af4bbb4f87f6004477e47f86c376cb56d16`; package manifest SHA-256 `c8aeff76b72427b29c3d4af12f87bb6ffe4894d27e5dbe6bba61ad36ab130b1e` | Original presentation package, notebook, figures, configs, and Phase 1 public forward API; preserved unchanged. |
| Ultralytics YOLO | Active `afm_drift` environment | 8.4.244; PyTorch 2.8.0+cu126 | Ultralytics license applies; the base checkpoint metadata reports AGPL-3.0. |
| SimuScan public segmentation checkpoints | `../../SimuScan-AFMtools/AppAutomatitation/models/Bacillus_cocos.pt` and `geometric_bacillus_cocos_DNA.pt` | Local upstream files | Public segmentation checkpoints. They are used only for a visualization-only diagnostic (`SEGMENTATION_MODEL_CHECK.md`); they are not detection arms and do not supply the main Figure 5 masks. The combined checkpoint's training overlap with the local geometric test split is unknown. |

The other public SimuScan images referenced in the paper (real Bacillus/cocci/DNA AFM data) are not present in the local repository. Zenodo requests failed in this environment. The main Figure 5 uses the ground-truth SimuScan hybrid-label polygons, not the public segmentation checkpoint.

The upstream repository URLs and license files are the authority. The local paths
above are the files used by this integration. If this material is distributed,
review the upstream `LICENSE` and `README`, the Ultralytics license, and the
checkpoint metadata first. The new clean-control checkpoint is derived from
`geometric.pt`; it is a local audit artifact and should be treated under the
upstream and Ultralytics terms rather than as a new independent license grant.

## What this integration creates

- **Newly computed:** the A/B forward-physics reproduction, trajectory export,
  paired clean/A/B detector replay, detection evaluation, clean-control training,
  Figure 5, tables, report, and manifest.
- **New clean-control checkpoint:** trained from `geometric.pt` on the 56-image
  SimuScan train split (three clean exposures per source image) with the matched
  quick budget. It is not an upstream release.
- **Derived evaluation images and labels:** the 16 test images are copied and
  replay-deformed in the paired dataset; their labels are derived from the
  upstream hybrid labels. These are local audit artifacts, not a replacement
  dataset release.
- **New figure and text:** Figure 5, the caption, the four-cue talk, the speaker
  notes, and the report use the upstream image identifiers and derived replay.

## Data policy

- Do not redistribute the full upstream SimuScan dataset, the base
  `geometric.pt`, the historical Drift FT checkpoint, or the derived
  clean-control checkpoint without checking the applicable upstream and
  Ultralytics terms.
- The upstream presentation notebook, outputs, checkpoints, splits, and
  `SimuScan-AFMtools` repository are preserved in place. `preservation.json` in
  the run directory records the manifest check and the known notebook hash and
  upstream commit. Ultralytics label cache files are tool-generated caches and
  are excluded from the preservation claim.
- Historical severity results are separate from the controlled A/B replay.
  They must not be described as mild/medium/severe A/B conditions.

## Original-preservation details

The presentation package `MANIFEST.json` lists the original notebook, configs,
source files, and figures with SHA-256 values. The run's preservation check
recomputes those hashes. The upstream SimuScan repository is checked with
`git rev-parse` and `git status --porcelain`; the expected clean commit is
`dc74a54a29060b03a125b9b0a1ce9e93a5dd6af3`.

The original package's Figures 1-4 keep their numbering in the main sequence.
The original diagnostic Figure 5 (signed image error) is preserved without
renumbering in the companion notebook's backup section. The new main-talk Figure
5 is the detector figure. The full randomized severity table is backup material.
