# GitHub Pages deployment — AFM Thermal Digital Twin

The website is a complete static site in [`docs/`](docs/). It is plain HTML, CSS and JavaScript: no framework, build step, CDN, analytics, server code or runtime external font is required. The site now has three entry pages:

| Page | File | Content |
| --- | --- | --- |
| Main study | [`docs/index.html`](docs/index.html) | When Heat Bends the Image: A/B thermal twin and the interactive AFM map |
| Multi-frame benchmark | [`docs/multiframe.html`](docs/multiframe.html) | Predictive multi-frame drift estimation: pairwise registration, trajectory reconstruction and causal prediction |
| SimuScan-Drift | [`docs/simuscan.html`](docs/simuscan.html) | Drift-warped SimuScan detection and CPU fine-tune results |

> **Status:** the site is built and tested locally. Nothing has been committed, pushed, published or submitted from this session. This workspace has no `.git` directory, so the cleaned tree must be copied into a Git clone before you push it.

## 1. Preview locally

From the folder that contains `docs\`:

```powershell
.\.venv\Scripts\python.exe -m http.server 4173 --bind 127.0.0.1 --directory docs
```

Open these addresses:

- <http://127.0.0.1:4173/> — main study
- <http://127.0.0.1:4173/multiframe.html> — multi-frame benchmark
- <http://127.0.0.1:4173/simuscan.html> — SimuScan-Drift

If the virtual environment is not available, use `python -m http.server 4173 --bind 127.0.0.1 --directory docs`.

The pages need JavaScript for the interactive map comparison, the multi-frame explorer, the SimuScan mAP switch, figure lightboxes, the mobile menu and copy buttons. The images, tables and downloads remain in the HTML without JavaScript.

## 2. What is in the cleaned repository

The top-level layout is:

```text
.
├── afm_thermal_digital_twin/        # core thermal model, studies and earlier in-folder demo artifacts
├── predictive_drift_bench/         # offline multi-frame XY benchmark
├── simuscan_drift/                 # drift augmentation + SimuScan detection fine-tune
├── heat_bends_detection/           # controlled A/B detection companion
├── final_release/                  # canonical frozen final demonstration package
├── docs/                           # static GitHub Pages website (self-contained)
├── GITHUB_PAGES_DEPLOYMENT.md      # this guide
├── README.md                       # research overview and entry points
└── .gitignore                      # local environments, caches and temporary test folders
```

Changes made while tidying:

- `final_demo_verify/`, root-level scratch files, test temp folders and cache directories were removed.
- `final_release/` is intentionally **kept** at the top level. The multi-frame benchmark and the detection companion verify its `MANIFEST.json`; the companion notebook also resolves figure paths relative to it. Moving or renaming it would break those checks unless those projects and their recorded manifests were refactored first.
- The older `afm_thermal_digital_twin/final_demo/` and `afm_thermal_digital_twin/AFM_Digital_Twin_Demo.zip` artifacts remain inside the core project for provenance. They are not used by the website or the new follow-on pages. The top-level `final_release/` is the canonical package.
- `ThermalDrift.pdf` was moved to `afm_thermal_digital_twin/references/ThermalDrift.pdf` as a background reference.
- The website download under `docs/assets/downloads/` is a byte-identical copy of the final release archive. The site CSV is a byte-identical copy of `outputs/a_b_metrics.csv`.

Approximate candidate size, excluding `.venv` and `.test_tmp`: about 406 MB over roughly 2,250 files. No file is above 50 MB. The `docs/` site itself is about 7.4 MB. If you push the full tree, the first clone/push will take longer; do not commit `.venv`.

## 3. Push the cleaned tree to the existing private repository

The remote is expected to be `Wang-1971/AFM_thermal_drift_simulation`. Because this workspace is not a Git checkout, the safe procedure is to clone the remote separately and mirror this cleaned tree into that clone.

### 3.1 Clone the repository

```powershell
# Run from the workspace folder that contains docs\
$source = (Get-Location).Path
$repo = Join-Path (Split-Path $source -Parent) "AFM_thermal_drift_simulation_push"

git clone https://github.com/Wang-1971/AFM_thermal_drift_simulation.git $repo
Set-Location $repo
git switch main
```

Use `git branch --show-current` if the repository uses another default branch. If you already have a clone, skip the clone step and use that folder.

### 3.2 Mirror the cleaned workspace

```powershell
robocopy $source . /MIR `
  /XD .venv .test_tmp .git __pycache__ .pytest_cache .ipynb_checkpoints _local_archive `
  /NFL /NDL /NJH /NJS /NP
```

`/MIR` makes the clone match the cleaned workspace and will therefore delete remote files that are not present locally, including old duplicates such as `final_demo_verify/`. Robocopy exit codes 1–7 mean that files were copied; they are not errors.

Before committing, inspect what changed — especially any deletions:

```powershell
git status --short
```

If an unexpected file was deleted, restore it from the current commit before committing:

```powershell
git restore --source=HEAD -- <path-to-file-or-folder>
```

If you prefer a merge without deleting anything in the clone, use `/E` instead of `/MIR`; then remove known stale top-level duplicates manually. Review `git status` either way.

### 3.3 Commit and push

```powershell
git add -A
git status --short
git commit -m "Tidy repository and add multi-frame and SimuScan website pages"
git push origin main
```

If Git asks for credentials, use your GitHub account. If `user.name` / `user.email` are not configured in this clone, set them once before committing:

```powershell
git config user.name "Your Name"
git config user.email "you@example.com"
```

Do not run `git init` inside the original workspace and force-push over the existing repository; that would discard the remote history and could overwrite unrelated files.

### 3.4 If you only want to update the website

If the research code is already current in the remote and you only need to publish the new pages:

```powershell
robocopy "$source\docs" ".\docs" /MIR
Copy-Item "$source\README.md" ".\README.md" -Force
Copy-Item "$source\.gitignore" ".\.gitignore" -Force
Copy-Item "$source\GITHUB_PAGES_DEPLOYMENT.md" ".\GITHUB_PAGES_DEPLOYMENT.md" -Force

git status --short
git add -A
git commit -m "Add multi-frame and SimuScan study pages"
git push origin main
```

This updates the site but does not perform the full repository cleanup (for example removing `final_demo_verify/` or syncing the new research folders).

## 4. Turn on GitHub Pages

In the GitHub repository:

**Settings → Pages → Build and deployment**

Choose:

- **Source:** `Deploy from a branch`
- **Branch:** `main`
- **Folder:** `/docs`

Save. GitHub Pages builds the site from `docs/`. No workflow file is needed.

The expected address is:

`https://wang-1971.github.io/AFM_thermal_drift_simulation/`

The canonical, Open Graph and Twitter URLs in all three HTML pages are hard-coded to that address. If your final address differs, update those URLs in:

- `docs/index.html`
- `docs/multiframe.html`
- `docs/simuscan.html`

Also update the website link in the top-level `README.md`. All asset, page, figure and download links are relative, so the site itself works at a different subpath or custom domain. The new social cards are `docs/assets/img/social-card-multiframe.png` and `docs/assets/img/social-card-simuscan.png`; their filenames are unchanged by the site address.

### Private repository caveat

GitHub Pages for a **private** repository requires a GitHub plan that supports it (for example Pro, Team or Enterprise). If your plan does not allow Pages for private repositories, use the public-site option below.

## Option B — keep the code private and publish only the website

1. Create a separate **public** repository, for example `AFM_thermal_digital_twin_site`.
2. Clone it.
3. Mirror only `docs/` into its root.
4. Push and enable Pages from the `main` branch root.

```powershell
$source = "C:\path\to\drift_simulation"   # folder containing docs\

git clone https://github.com/Wang-1971/AFM_thermal_digital_twin_site.git
Set-Location AFM_thermal_digital_twin_site

robocopy "$source\docs" "." /E
git add -A
git commit -m "Deploy AFM thermal digital twin website"
git push -u origin main
```

Then in the public repository:

**Settings → Pages → Source: Deploy from a branch → Branch: `main` → Folder: `/ (root)`**

The website address will be `https://wang-1971.github.io/<chosen-repo-name>/`. Only the contents of `docs/` are published; the private research repository stays private.

## 5. After the first deployment

Check the site in a private/incognito browser window:

- All three pages load from the header and footer links, and the active page/section is marked.
- The homepage shows the two follow-on study cards.
- **Multi-frame:** the interactive estimator view changes with protocol, frame set and noise; all four figures open in the lightbox; the CSV/report downloads work.
- **SimuScan:** the mAP switch changes the chart and readout; the severe-drift comparison opens in the lightbox with no next/previous arrows when it is the only plate; the metrics, report and attribution downloads work.
- On narrow screens (approximately 320–430 px wide), the hamburger menu opens, 7 navigation items are present, and there is no horizontal scrollbar.
- The package and CSV downloads on the main page work.
- The main A/B slider works with mouse, touch and keyboard; the existing section navigation and lightbox interactions still work.

GitHub Pages can take a few minutes to publish and may cache assets. If the first load looks stale after a redeploy, hard-refresh once.

## 6. What was tested in this pass

Local browser QA used an isolated headless Chrome instance (separate temporary profile):

- All three pages at widths 320, 360, 390, 768, 1024 and 1440 px: no horizontal overflow and no JavaScript exceptions.
- Desktop layouts at 1440 × 900 and mobile layouts at 390 × 844 reviewed visually; the 7-item header navigation was checked at 1024 px and fits without overlap.
- Multi-frame explorer state changes (protocol, rigid/raster, noise) and the SimuScan mAP50–95 / mAP50 switch.
- Figure lightboxes on both study pages; the single-plate SimuScan lightbox hides previous/next arrows.
- Mobile menu open/close and active-page marker.
- Existing homepage program switching (Program B still updates the view and caption), and the two new homepage cards.
- JavaScript syntax checks for `site.js`, `research.js` and `research-data.js`.
- A local link/anchor audit for all three pages: no missing local files, duplicate IDs or broken in-page anchors.
- All 25 files in `final_release/AFM_Digital_Twin_Demo_Final` match their SHA-256 entries in `MANIFEST.json`. The public copy of the package ZIP and CSV match the frozen release; the research CSV exports match their recorded sources.

The previous main-page QA (slider drag/touch/keyboard, difference mode, chart focus, copy button, 200 nm scale-bar geometry) was not invalidated by these changes, but the current-pass checks above are the ones run for this updated multi-page site.

## 7. Scientific and editorial guardrails

- The main A/B story is a reading of the frozen final demonstration package; no new simulations were run to build the site.
- "Synthetic A/B" denotes two simulated heating programs in the same fixed six-state forward model (A: 180 s ramp; B: 257 s ramp), not measured AFM data and not a randomized A/B test. The homepage states this explicitly in its definition band, and the multi-frame page refers to the same two simulated programs.
- The A/B demonstration itself remains a synthetic forward model. The homepage, multi-frame and SimuScan pages all state the relevant limits.
- The multi-frame study is offline and XY-only. The site reports the regressions, finite-frame bias, scan-start convention and lack of Z correction explicitly.
- SimuScan uses the upstream SimuScan-AFMtools data and base weights under CC BY 4.0. The site carries the attribution and does not host the original upstream dataset or base weights. The recorded run outputs are in the research repository; the upstream CC BY 4.0 attribution applies to data and weights.
- The verified final release package and its recorded results were not modified. Website files are copies or derivatives for presentation.
- Site copy remains in English.
- No external runtime requests are required; external links open the upstream repository and DOI records only on click.

## 8. Where the website files come from

- Main A/B figures: WebP derivatives of the final plates in the frozen package.
- Main A/B data: byte-identical `a_b_metrics.csv`.
- Multi-frame figures: `predictive_drift_bench/outputs/figures/01–04`.
- Multi-frame data and report: recorded `predictive_drift_bench/outputs/*.csv` and `REPORT.md`.
- SimuScan figures: `simuscan_drift/docs/images/simuscan_detection_comparison.png` and the built-in geometry demo.
- SimuScan data: `simuscan_drift/docs/results/simuscan_geometric_metrics.csv`; the web copy of the evaluation report is the recorded report with local filesystem paths normalised and a short note identifying it as a web copy.
- New site code: `docs/assets/css/research.css`, `docs/assets/js/research.js`, `docs/assets/js/research-data.js`, `docs/assets/img/research/`, and the two study HTML pages.
