# AFM Thermal-Drift Digital Twin — Phase 1, Phase 2, and Phase 3A

A reproducible, physics-based prototype for temperature-induced tip–sample drift
in atomic force microscopy (AFM). The repository now contains the original
Phase 1 forward simulator, the Phase 2 inverse-modeling, identifiability,
observability, uncertainty, validation, and experimental-design framework, and
the executed Phase 3A causal forecasting pilot.

> **Scientific status.** All results in this repository are synthetic unless a
> file is explicitly identified as a real measurement. The thermal and coupling
> parameters are illustrative effective values, not measured properties of a
> specific instrument. Phase 2 and Phase 3A do **not** claim experimental
> validation of a real AFM; real HS-AFM data are still required. Phase 1/2 do
> not implement neural networks, PINNs, recurrent predictors, Kalman filters,
> active compensation, or image-correction algorithms. Phase 3A adds a causal
> scalar Kalman filter for holder-state conditioning and a regularized local
> two-mode observer; it does not train a neural network, correct images, or
> perform active feedback control. The final Phase 3 confirmation protocols
> remain sealed.

Phase 3A results and the residual-learning decision are summarized in
[PHASE3_SCIENTIFIC_SUMMARY.md](PHASE3_SCIENTIFIC_SUMMARY.md) and
[PHASE3A_DECISION_REPORT.md](PHASE3A_DECISION_REPORT.md).

## Quick start

Requirements: Python 3.10+ (the supplied results were generated with Python
3.14, NumPy 2.4.6, SciPy 1.18.1, Matplotlib 3.11.2, pandas 3.1.2, PyYAML 6.0.4,
and pytest 9.2.0).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Reproduce the original Phase 1 forward study:

```bash
python main.py
```

Run the complete Phase 2 study:

```bash
python main_phase2.py --svg
```

The full run takes a few minutes and writes everything under
`results/phase2/`. A quick smoke configuration is available:

```bash
python main_phase2.py --lightweight --svg
```

Separate stages can be run independently, for example:

```bash
python main_phase2.py --stage audit
python main_phase2.py --stage calibration
python main_phase2.py --stage uncertainty
python main_phase2.py --stage figures
```

Stage prerequisites (for example `benchmark` and the calibration chain) are
executed as needed. Available stages are `all`, `audit`, `state_space`,
`benchmark`, `identifiability`, `calibration`, `validation`, `uncertainty`,
`design`, and `figures`.

Run the executed Phase 3A causal forecasting pilot:

```bash
python main_phase3.py --stage 3a --mode pilot
```

This writes to `results/phase3/3a/`, trains no neural network, and leaves the
final Phase 3 confirmation protocols sealed. The notebook can be re-executed
with:

```bash
python execute_phase3_notebook.py
```

Run all automated tests:

```bash
python -m pytest -q
```

Open the notebooks in JupyterLab, VS Code, or PyCharm:

```bash
jupyter lab notebooks/01_forward_simulation.ipynb
jupyter lab notebooks/02_parameter_identification.ipynb
jupyter lab notebooks/03_observability_and_uncertainty.ipynb
jupyter lab notebooks/04_phase3a_forecasting.ipynb
```

The notebooks import reusable functions from `src` and read the reproducible
artifacts; they do not duplicate the forward or inverse implementations. To
re-execute the Phase 1/2 notebooks against the current interpreter environment:

```bash
python execute_phase2_notebooks.py
```

The Phase 3A notebook is re-executed with:

```bash
python execute_phase3_notebook.py
```

## Phase 1 baseline (preserved)

The original forward chain is unchanged:

```text
temperature protocol -> six-state thermal dynamics -> virtual temperature sensors
                    -> thermo-mechanical XYZ drift -> time-resolved raster scan
                    -> distorted AFM height maps -> quantitative evaluation
```

The four holder states and the hidden frame/scanner states obey the Phase 1
reduced-order equations. The frame and scanner are driven by the holder mean
and do not feed back into the holder states. The baseline model, configurations,
notebook, and exported Phase 1 results were not overwritten by Phase 2.

Key Phase 1 synthetic results:

| Metric | Fast heating | Slow heating |
|---|---:|---:|
| Holder mean at hold onset (°C) | 37.01 | 42.07 |
| Holder mean at hold end (°C) | 44.86 | 44.94 |
| Absolute lateral drift at scan onset (nm) | 54.49 | 58.18 |
| Maximum intra-scan lateral drift (nm) | 48.51 | 12.36 |
| Maximum scan drift speed (nm/s) | 0.445 | 0.092 |
| Combined-image RMSE (nm) | 1.397 | 1.429 |
| Combined-image SSIM | 0.111 | 0.186 |
| Mean feature-localization error (nm) | 38.06 | 6.47 |

The original 60 Phase 1 tests pass. Phase 2 adds tests and the Phase 2 combined
suite passes 106 tests; with the Phase 3A additions the full suite passes 122.
The Phase 2 audit re-runs the two Phase 1 protocols and checks
the reported scalar metrics; all are reproduced within the documented numerical
tolerance. Details and final test logs are in
`results/phase2/audit/phase1_baseline_audit.json`,
`results/phase2/verification/verification_summary.md`, and
[SCIENTIFIC_SUMMARY.md](SCIENTIFIC_SUMMARY.md).

## Phase 2 additions

### Formal state-space model

With temperature excursion `x = T - T_ambient` and known input
`u(t) = T_stage(t) - T_ambient`:

```text
dx/dt = A(p) x + G(p) u(t)
y_T   = T_ambient + C_T x + b_T + eps_T
theta = M x
d     = B theta
y_d   = S_d d + b_d + eps_d
```

`M` maps the six states to the five Phase 1 thermal features (holder mean,
east–west difference, north–south difference, frame, scanner). The explicit
`T_ambient` term preserves the Phase 1 absolute-temperature sensor convention;
it can equivalently be absorbed into the sensor bias. The state-space
propagator is exact for piecewise-linear stage inputs and reproduces the
original ODE solver to about `8e-8 °C` in the verification protocol.

### Thermal identification

Four holder time constants are estimated with constrained nonlinear least
squares in log-time-constant coordinates, multiple starting points, uncertainty
weighting, and bounded positive values. This is the identifiable thermal subset
from holder temperature measurements. Frame and scanner time constants/gains do
not influence holder sensors in the one-way Phase 1 topology; this limitation is
demonstrated directly and hidden states are not reported as identified from
holder temperatures alone.

The joint model optionally estimates hidden frame/scanner time constants from
the combination of temperature and drift observations, while hidden gains are
fixed to nominal values. The gain–coupling scaling degeneracy and the
interchangeability of unlabeled hidden modes are demonstrated analytically and
numerically.

### Coupling identification

The five-feature thermo-mechanical coupling matrix `B` is estimated from drift
observations with OLS, weighted least squares, standardized ridge, and
constrained least squares. Relative observations use
`delta d = B[theta(t) - theta(t_ref)]`; only actually observed axes are fitted.
An X/Y-only fit leaves the Z row NaN and explicitly marks it unobserved. Rank,
singular values, condition numbers, feature correlations, regularization
dependence, parameter uncertainty, and held-out predictive accuracy are
reported separately.

### Synthetic benchmark and inverse crime

The benchmark contains 60 trajectories from the six defined protocols, three
alternative instruments, multiple noise levels, and five separately configured
model-mismatch mechanisms:

- weak neighbouring holder conduction;
- small ambient-temperature fluctuations;
- an additional slow thermal mode;
- temperature-dependent coupling;
- weak nonthermal drift.

Calibration uses complete runs from P1, P2, P3, and P6. P4 is reserved for
validation and P5 for testing; no neighbouring timestamps are randomly split.
Hidden truth is written only to separate evaluation files. Calibration routines
receive `ObservationDataset` objects, protocols, known ambient conditions, and
measurement standard deviations, never hidden ground-truth parameters or states.

### Data interface and HS-AFM modes

`src/experimental_data.py` supports CSV and NPZ ingestion with the recommended
schema, unit conversion, sign declarations, coordinate transforms, duplicate
timestamp detection, missing channels, missing-data masks, alignment to a
common grid, explicit reference alignment, uncertainty weights, and diagnostic
plots. The recommended file templates are under `data/experimental/`.

The three data-availability modes are kept separate:

- **Mode A — synthetic calibration:** completed here.
- **Mode B — experimental calibration:** interface implemented; pending real
  synchronized temperature and drift data.
- **Mode C — drift-only experimental analysis:** descriptive trajectory
  statistics implemented; pending real drift trajectories. It cannot uniquely
  identify thermal parameters and no such claim is made.

The interface distinguishes absolute displacement, cumulative displacement
relative to a reference frame, incremental displacement, drift velocity, and
apparent image-registration displacement. Frame-averaged drift observations use
frame-averaged thermal features. No automatic detrending, smoothing, or
low-frequency removal is performed on experimental trajectories.

### Validation, uncertainty, and design

Models M0–M4 are evaluated against held-out synthetic protocols:

- M0: original uncalibrated Phase 1 model;
- M1: holder-thermal calibrated model;
- M2: calibrated coupling model;
- M3: jointly calibrated identifiable model;
- M4: optional reciprocal six-node thermal network.

Uncertainty components are separated into measurement noise, parameter
uncertainty, initial-state uncertainty, and model-form spread. Parameter
uncertainty uses local Fisher/Gaussian sampling and a trajectory-level moving
block bootstrap that preserves temporal correlation; rank-deficient Fisher
matrices are not inverted. Profile likelihoods are computed for selected weak
and well-identified parameters. Predicted images are called predicted images,
never corrected images.

Experimental-design analysis compares P1–P6 by rank-aware Fisher information,
expected held-out drift uncertainty, sampling-rate sweeps, noise-scale sweeps,
and drift-axis availability. All temperature limits and durations are
illustrative simulation settings and must be checked against real instrument
and sample constraints before use.

## Phase 2 results at a glance

All numbers below are synthetic. Detailed results, including unsuccessful
calibration starts, are in `results/phase2/`,
[PHASE2_IDENTIFIABILITY_REPORT.md](PHASE2_IDENTIFIABILITY_REPORT.md), and
[PHASE2_SCIENTIFIC_SUMMARY.md](PHASE2_SCIENTIFIC_SUMMARY.md).

- Holder time constants for synthetic instrument I0 are recovered to far better
  than 0.1 s under the calibration protocols; the exact values and local
  confidence intervals are in
  `results/phase2/calibration/thermal_parameter_recovery.csv`.
- Structural identifiability of the full model is rank 25 of 27: the two
  missing directions are the exact frame/scanner gain–coupling scaling
  degeneracies. Holder-only structural identifiability is rank 8 of 12 because
  hidden time constants and gains are absent from holder outputs.
- With four holder temperature sensors, the hidden thermal states are
  structurally unobservable (rank 4); adding XYZ drift gives a full-rank
  observability matrix (rank 6), but practical conditioning remains poor.
- The practical identifiable-model Fisher matrix is full rank, but the
  east–west coupling directions are weakly identified; local condition numbers
  and profile likelihoods show the associated uncertainty explicitly.
- Calibration greatly improves held-out drift and image prediction relative to
  M0. However, the jointly calibrated hidden time constants do not necessarily
  beat the more parsimonious sequential model on every held-out metric, and
  low drift-fit error does not imply accurate recovery of unobserved thermal
  states. These negative and nuance findings are reported rather than hidden.
- The 15-subset sensor analysis shows that large unobserved holder time-constant
  errors can coexist with small held-out drift errors because effective
  coupling coefficients partially compensate. This is a predictive-accuracy
  versus parameter-accuracy distinction, not evidence of hidden-state
  observability.
- Predictive intervals and local parameter intervals are not universally
  calibrated: empirical coverage is reported in
  `results/phase2/uncertainty/uncertainty_report.json`. Under-coverage is a
  reported limitation, not something corrected by relabelling intervals.
- The experimental-design ranking places P4 (50 °C, 300 s heating, 900 s hold)
  first among P1–P6 for the tested identifiable-model expected drift
  uncertainty, using a calibration protocol (P1) as the fixed reference and
  never using the test protocol as the reference. P4 was deliberately held out
  from Phase 2 calibration and is a future experiment recommendation, not a used
  calibration protocol.

## Repository layout

```text
afm_thermal_digital_twin/
├── main.py                         # preserved Phase 1 entry point
├── main_phase2.py                  # Phase 2 entry point
├── execute_phase2_notebooks.py     # execute notebooks against the current interpreter
├── README.md
├── SCIENTIFIC_SUMMARY.md           # preserved Phase 1 scientific summary
├── PHASE2_SCIENTIFIC_SUMMARY.md
├── requirements.txt
├── configs/
│   ├── instrument.yaml
│   ├── fast_heating.yaml
│   ├── slow_heating.yaml
│   ├── scan.yaml
│   ├── phase2_protocols.yaml
│   ├── phase2_observations.yaml
│   ├── phase2_calibration.yaml
│   └── phase2_uncertainty.yaml
├── src/
│   ├── ...                         # preserved Phase 1 modules
│   ├── state_space.py
│   ├── experimental_data.py
│   ├── observation_model.py
│   ├── synthetic_benchmark.py
│   ├── thermal_identification.py
│   ├── coupling_identification.py
│   ├── joint_calibration.py
│   ├── identifiability.py
│   ├── observability.py
│   ├── uncertainty.py
│   ├── experimental_design.py
│   ├── phase2_evaluation.py
│   ├── phase2_visualization.py
│   ├── phase2_pipeline.py
│   └── thermal_network.py
├── data/experimental/
│   ├── README.md
│   ├── trajectory_template.csv
│   └── metadata_template.yaml
├── notebooks/
│   ├── 01_forward_simulation.ipynb
│   ├── 02_parameter_identification.ipynb
│   └── 03_observability_and_uncertainty.ipynb
├── tests/                          # Phase 1 + Phase 2 tests
└── results/
    ├── ...                         # preserved Phase 1 results
    └── phase2/
        ├── audit/
        ├── synthetic_benchmark/
        ├── calibration/
        ├── identifiability/
        ├── observability/
        ├── uncertainty/
        ├── validation/
        ├── experimental_design/
        ├── figures/
        └── config_snapshots/
```

## Phase 2 outputs and figures

`results/phase2/figures/` contains the 14 required figures (300 dpi PNG, and
optional SVG copies):

- `figP2_01_inverse_modeling_architecture.png`
- `figP2_02_synthetic_calibration_protocols.png`
- `figP2_03_thermal_parameter_recovery.png`
- `figP2_04_temperature_fitting.png`
- `figP2_05_thermomechanical_coupling_recovery.png`
- `figP2_06_xyz_drift_fitting.png`
- `figP2_07_parameter_identifiability.png`
- `figP2_08_hidden_state_observability.png`
- `figP2_09_sensor_subset_analysis.png`
- `figP2_10_uncertainty_propagation.png`
- `figP2_11_heldout_protocol_validation.png`
- `figP2_12_afm_image_prediction.png`
- `figP2_13_model_mismatch_robustness.png`
- `figP2_14_experimental_design.png`

Supplementary figures include a profile-likelihood diagnostic and a raw/aligned
experimental-interface diagnostic (the latter is a synthetic Mode A example,
not real measurement data). Machine-readable estimates, residuals, parameter
samples, uncertainty summaries, validation metrics, and configuration snapshots
are stored alongside the figures.

## Assumptions and limitations

- The thermal model is a linear, lumped, reduced-order network, not a
  finite-element heat-transfer simulation.
- The primary instrument parameters are effective and illustrative; they are
  not measured material properties of a specific AFM.
- Ambient temperature is constant in the baseline; the synthetic benchmark
  includes small ambient fluctuations only as a separate model-mismatch case.
- The baseline coupling is temperature-independent; temperature-dependent
  coupling is tested only as a benchmark mismatch mechanism.
- Hidden frame/scanner states are not measured by the holder sensors. Holder
  measurements alone do not resolve them.
- Hidden gains are not separately identifiable from coupling coefficients; the
  chosen calibration fixes gains and reports effective coupling coefficients.
- No real synchronized HS-AFM temperature/drift data were supplied. Mode B and
  Mode C remain pending, and no experimental validation is claimed.
- No machine learning, Kalman filtering, active drift correction, or image
  correction is implemented in Phase 2.
- The synthetic reference surface and all synthetic measurements are model
  outputs, not experimental observations.

## What real experimental data are needed next?

To identify and validate the twin on a real instrument, the minimum useful
dataset is:

1. Synchronized stage and all four holder sensor temperatures across several
   heating rates, peak temperatures, holds, cooling ramps, and repeated cycles.
2. Independent frame and scanner temperature measurements (or validated
   proxies) if hidden thermal states and gains are to be separated.
3. Relative XYZ tip–sample displacement from repeated HS-AFM frames with
   explicit sign convention, reference time, frame timing, pixel size, scan
   direction, and per-channel uncertainty.
4. A stable known sample or fiducial feature map for image-based validation.
5. Hold-out temperature programs not used for fitting, plus repeated thermal
   cycles for repeatability and hysteresis checks.
6. Metadata on sensor placement, contact, ambient stability, scanner
   creep/hysteresis, feedback bandwidth, probe, sample, and instrument
   compatibility.

All temperature limits and durations in the synthetic benchmark are illustrative
and must not be applied to a real AFM without instrument and sample checks.

## References

- T. Dickbreder et al., *unDrift: a versatile software for fast offline SPM
  image drift correction*, Beilstein J. Nanotechnol. 14 (2023),
  doi:10.3762/bjnano.14.101.
- C. Ophus et al., *Correcting nonlinear drift distortion of scanning probe and
  scanning transmission electron microscopies from image pairs with orthogonal
  scan directions*, Ultramicroscopy (2016), doi:10.1016/j.ultramic.2015.12.002.
- B. Salmons et al., *Correction of distortion due to thermal drift in scanning
  probe microscopy*, Ultramicroscopy (2010), doi:10.1016/j.ultramic.2010.01.006.
- A. Degenhardt et al., *Correction method for 3D non-linear drift distortions
  in atomic force microscopy raster measurements*, Meas. Sci. Technol. (2022),
  doi:10.1088/1361-6501/ac9992.
- Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, *Image quality
  assessment: from error visibility to structural similarity*, IEEE Trans.
  Image Process. 13 (2004), 600–612.
