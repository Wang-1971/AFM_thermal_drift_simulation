# AFM Thermal Digital Twin — simulation, benchmarks and detection

[![Website preview](docs/assets/img/social-card.png)](https://wang-1971.github.io/AFM_thermal_drift_simulation/)

A compact research repository for thermal drift in atomic force microscopy: a
six-state forward digital twin, a verified single-frame A/B demonstration, and
three follow-on studies that use the same synthetic drift model. The public
landing page is in [`docs/`](docs/) and is ready for GitHub Pages.

**Website:** <https://wang-1971.github.io/AFM_thermal_drift_simulation/>  
**Local preview:** `.\.venv\Scripts\python.exe -m http.server 4173 --bind 127.0.0.1 --directory docs`

## Research components

| Component | Question | Entry point |
| --- | --- | --- |
| **Thermal digital twin** | Why does an AFM image keep changing after the stage reaches its set-point? | [`afm_thermal_digital_twin/README.md`](afm_thermal_digital_twin/README.md) |
| **Predictive multi-frame benchmark** | Can an N×N displacement matrix, global least squares and causal polynomial prediction recover AFM thermal drift? | [`predictive_drift_bench/README.md`](predictive_drift_bench/README.md) |
| **SimuScan-Drift** | Does a SimuScan detector retain accuracy under thermal-drift warping, and does a light CPU fine-tune help? | [`simuscan_drift/README.md`](simuscan_drift/README.md) |
| **Detection companion** | How does the controlled A/B thermal drift affect a detector under one timestamp per scan line? | [`heat_bends_detection/README.md`](heat_bends_detection/README.md) |

### Main website

- **Home / When Heat Bends the Image** — the A/B thermal-twin story and an
  interactive reference-vs-distorted AFM map comparison:
  [`docs/index.html`](docs/index.html)
- **Predictive multi-frame drift estimation** — offline estimator benchmark with
  pairwise registration, trajectory reconstruction, causal prediction and the
  scan-origin convention: [`docs/multiframe.html`](docs/multiframe.html)
- **SimuScan under thermal drift** — drift augmentation, CPU fine-tuning and
  box-mAP results on SimuScan-style AFM images:
  [`docs/simuscan.html`](docs/simuscan.html)

## Repository layout

```text
.
├── afm_thermal_digital_twin/        # core forward model, phase studies, final demo
│   └── references/ThermalDrift.pdf # background reference (original workspace file)
├── final_release/                  # canonical frozen final demonstration package
│   ├── AFM_Digital_Twin_Demo_Final/
│   └── AFM_Digital_Twin_Demo_Final.zip
├── predictive_drift_bench/         # offline multi-frame XY drift benchmark
├── simuscan_drift/                 # drift augmentation + SimuScan detection fine-tune
├── heat_bends_detection/           # controlled A/B detection companion
├── docs/                           # static GitHub Pages website
├── GITHUB_PAGES_DEPLOYMENT.md      # preview, upload and Pages settings
└── README.md
```

`final_release/` is retained as the single canonical frozen package because the
multi-frame benchmark and the detection companion verify its `MANIFEST.json`.
The older duplicate `final_demo_verify/` and root-level scratch scripts were
removed. The website download under `docs/assets/downloads/` is a byte-identical
copy of the final release archive.

## Website and visual evidence

The site is static HTML, CSS and JavaScript with no framework, package build,
external font, CDN, analytics or runtime network requirement. It includes:

- interactive AFM height-map and difference-map comparison;
- figure lightboxes and accessible controls;
- the five final A/B plates;
- two follow-on study pages with their recorded figures and downloadable data,
  including a frame-time / estimator explorer and a SimuScan metric switch;
- reproducibility details and links to the frozen package.

Local preview:

```powershell
.\.venv\Scripts\python.exe -m http.server 4173 --bind 127.0.0.1 --directory docs
```

Open <http://127.0.0.1:4173/>.

## Reproducing the studies

Each study has its own README, dependencies and test suite. From the repository
root:

```powershell
# 1. Core thermal-twin tests (Python 3.14 .venv)
Push-Location afm_thermal_digital_twin
..\.venv\Scripts\python.exe -m pytest -q
Pop-Location

# 2. Offline multi-frame benchmark (default run regenerates its outputs)
Push-Location predictive_drift_bench
..\.venv\Scripts\python.exe -m predictive_drift_bench
..\.venv\Scripts\python.exe -m pytest -q
Pop-Location

# 3. SimuScan-Drift: commands and the required external SimuScan-AFMtools
#    clone are documented in simuscan_drift/README.md.
```

The SimuScan study expects a local clone of
[SimuScan-AFMtools](https://github.com/Rmillansol/SimuScan-AFMtools) for its
source images and base weights, plus a Python environment with torch and
ultralytics (the current runs used a separate Python 3.9 conda environment).
The original upstream dataset and base weights are not copied into this
repository. The recorded run folder under `simuscan_drift/runs/` contains
drift-derived images and the fine-tuned checkpoint; see
[`simuscan_drift/ATTRIBUTION.md`](simuscan_drift/ATTRIBUTION.md) for the upstream
citation, DOI links and CC BY 4.0 attribution. The detection companion has its
own scan-line replay and matched fine-tune protocol in
[`heat_bends_detection/`](heat_bends_detection/).

## Scientific scope

- The thermal twin and all derived studies are **synthetic** unless a file is
  explicitly identified as real data. No real-instrument validation is claimed.
- **Synthetic A/B** means two simulated heating programs compared in the same
  fixed illustrative six-state thermal network: A is the 180 s ramp
  (0.1111 °C/s); B is the 257 s ramp (0.07782 °C/s). Hold, cooling, recovery,
  raster, reference surface, observation-noise model and seed are shared. It is
  not measured AFM data and not a randomized A/B test.
- The multi-frame benchmark is **offline, XY-only** and does not implement scan
  correction or live modification.
- SimuScan and the detector companion evaluate a downstream model on labeled
  synthetic-style images; they do not establish real-time compensation or
  instrument-level robustness.
- The frozen final demonstration package is verified against its manifest. The
  public website is a presentation of recorded outputs, not a rerun platform.

## Publishing

See [`GITHUB_PAGES_DEPLOYMENT.md`](GITHUB_PAGES_DEPLOYMENT.md) for exact PowerShell
commands to copy the clean repository into your clone, push it and enable
GitHub Pages from `main` / `docs`.
