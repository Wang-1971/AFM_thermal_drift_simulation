# Scientific Summary — Phase 3AFM Thermal-Drift Forecasting Pilot

**Status: Phase 3A only.** This checkpoint executed the causal synthetic
forecasting pilot on development runs. **Phase 3B and Phase 3C were not
executed**, no neural network was trained, and the final Phase 3 confirmation
protocols remain sealed. All quantitative results are synthetic.

## 1. Preserved Phase 1/2 starting point

The Phase 1 forward model, Phase 2 inverse-modeling code, configurations,
notebooks, tests, and results were left in place. Phase 3 additions live in
new modules, configs, notebooks, and `results/phase3/3a/`.

### Verification commands actually run

```powershell
..\.venv\Scripts\python.exe main_phase3.py --stage 3a --mode pilot
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\python.exe -m pytest -q --ignore=tests\test_phase3a.py
..\.venv\Scripts\python.exe execute_phase3_notebook.py
```

Environment: Python 3.14.0, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2,
Matplotlib 3.11.2, PyYAML 6.0.4, pytest 9.2.0.

- Legacy Phase 1/2 suite: **106 passed** (`results/phase3/3a/verification/legacy_pytest.txt`).
- Full suite with Phase 3A: **122 passed** (`results/phase3/3a/verification/phase3a_pytest.txt`).
- Phase 3A test file: 16 new tests covering the fixed-origin contract, release
  times, future-information invariance, paired analytical bound, holder-only
  indistinguishability, missing Z, group/seed disjointness, observer fallback,
  forward-propagation equivalence, and truth/feature separation.

### Baseline reproduction and audit

- Frozen Phase 2 M2 and M3 were re-simulated on P5 and compared with the stored
  predictions and stored ground-truth image.
- Drift difference vs stored predictions: **0.0 nm** for both.
- Image RMSE vs stored P5 truth:
  - M2: **0.0008333227462 nm**.
  - M3: **0.0008818686468 nm**.
  - M2 minus M3: **−4.854590×10⁻⁵ nm**, confirming the reported slight M2
    advantage on P5.
- The generator/exact state-space solver check on the preserved P1 verification
  gave maximum temperature difference **8.05×10⁻⁸ °C** (features 4.19×10⁻⁸ K).
- P5 prediction and truth time grids align exactly (0 s difference).
- Fit tolerances are recorded in `results/phase3/3a/audit/phase2_baseline_audit.json`.
  Phase 2 thermal identification used ftol/xtol/gtol 1e-10; joint calibration
  used 1e-9.

### The reported ~82% coverage

`results/phase3/3a/audit/phase2_coverage_audit.json` records the audit.

- Estimand: empirical **predictive-interval coverage for new independent
  Gaussian drift observations conditional on the fitted model**.
- Nominal level: **95%**.
- Denominator: **100 independent noise replicates × 2401 time points per axis**
  (240,100 point checks per axis). The reported percentage is the mean of the
  100 per-replicate coverage fractions, not a pooled binomial fraction over
  240,100 exchangeable points.
- Reproduced coverage: X **81.63%**, Y **81.87%**, Z **82.50%**; holder
  temperature **81.68%**.
- The parameter-interval coverage is a different estimand and is reported
  separately: drift X 100%, Y 95.75%, Z 87.01%; holder sensors 1,3,4 near
  100%, but sensor 2 only **0.000416**.
- Sensor 2 audit: mean signed midpoint-minus-truth was near zero
  (−5.16×10⁻¹⁰ °C), but the maximum local discrepancy was **0.002059 °C**
  against a mean interval width of **0.000646 °C**; the widest local bias was
  at 1503 s. The local covariance missed a small time-varying fit bias.
- This ~82% figure is an under-coverage warning for Phase 2 prediction
  intervals. It is not a Phase 3A forecast result and is not relabelled as a
  calibrated confidence interval.

## 2. Phase 3A design

### Forecast target and causality

One forecast was issued at scan start `t0 = 960 s`:

```
target(s) = d_true(t0 + s) - d_true(t0),   0 <= s <= 240 s.
```

The prediction is exactly zero at `s = 0`. Scored horizons: 10, 30, 60, 120,
240 s, plus all original 192×192 raster pixel acquisition timestamps. The
declared temperature setpoint schedule was a known input. No simulated future
realized temperature, sensor value, drift, hidden state, true parameter, or
scenario/strength identifier was an inference input.

Information sets:

- **U:** scheduled input and offline calibration only.
- **T:** U + four noisy holder temperatures, causally filtered.
- **T+XY:** T + past relative XY measurements.
- **D:** past XY only, no future program (trajectory baseline).

Temperature conditioning used a causal scalar Kalman filter with a declared
0.5 °C initial-state prior and no test-time parameter fitting. Frame and scanner
states were not inferred from holder temperatures; the preserved topology is
structurally blind to them.

A 120 s causal observer window was pre-specified. Dense history was a 1 s
synthetic diagnostic (not an HS-AFM cadence) with 0.5 s processing latency.
Sparse history used complete 240 s frame means relative to reference frame 0,
released at frame end + 5 s. A 240 s frame was never treated as a 1 s stream.
At `t0 = 960 s`, the frame ending at 960 s is not released until 965 s; the
120 s window [840, 960] contains no released sparse observation.

### Scenarios

1. **Matched-model control.** Independent runs from the Phase 2 primary
   instrument structure with no added mismatch. "Matched" here means
   structure-matched to the Phase 2 I0 generator and frozen M2/M3 calibrations,
   not parameter-identical to the Phase 1 nominal instrument.
2. **Temperature-dependent coupling.** The actual Phase 2 generator:
   `d = B θ + f B (T_holder_mean − T_ambient) θ`, `f` in 1/K. Prespecified
   strengths: low 0.0025, nominal 0.005, high 0.010 1/K. The competitor is
   `B0 θ + B1 (T_holder_mean − T_ambient) θ`, fitted once at the declared nominal
   calibration strength using independent calibration runs only. The strength
   label was not passed to any model, feature builder, or model-selection rule.
   At nominal strength the competitor's algebraic form matches the generator;
   at low/high strength its fixed `B1` differs from the generator's `f B0`, so
   it is deliberately misspecified there.
3. **Paired hidden-state perturbation.** Same stage history, holder states,
   scanner state, sensor biases, and sensor noise; opposite frame deviations
   ±0.1 K at `t0`, injected 120 s earlier. The nominal analytical control uses
   `B_xf = −13 nm/K`, `tau_f = 420 s`. The secondary I0 control recomputes the
   bound from the I0 parameters (`B_xf = −9.411442 nm/K`).
4. **Zero-shot transfer.** Two fresh instruments never used in training, with
   no calibration budget. Same-instrument and transfer estimands are separate.

### Models

- Zero-increment persistence.
- Causal constant-velocity fit to past relative XY.
- Frozen Phase 2 M2 (holder thermal + coupling).
- Frozen Phase 2 M3 (joint identifiable model; hidden gains fixed, hidden
  time constants estimated).
- Phase 3 temperature-interaction physical extension (M3 thermal parameters,
  free `B0` and `B1`; XY only because the observations are XY only).
- T+XY local two-mode observer (frame and scanner) on top of a physical model,
  with a 0.25 K Gaussian prior and a pre-specified 6-prior-SD trust region.
- Explicit analytical controls: nominal Phase 1 parameters and the Phase 2
  primary-instrument parameters. These are labelled and not used as inference
  models.

The hidden gain–coupling degeneracy from Phase 2 was not reopened. Gains were
not estimated; hidden mode labels are the preserved model columns and are not
claimed to be uniquely identifiable physical modes. Nominal parameters were
used only for the labelled analytical controls.

All Phase 3A observation operators supplied X/Y only. Z was never observed
(`z_observed = false` for every row). Predicted Z was evaluated against
synthetic truth only where the physical model defined it, and those columns are
reported separately in `run_metrics.csv` and `summary_by_scenario.csv`. The
XY-only temperature-interaction extension has no identified Z interaction; no
true Z was inserted into any prediction.

### Split and grouping

- Calibration: complete runs from P1, P2, P3, P6; independent Phase 3 seeds.
- Development evaluation: P1, P2, P3, P4, P6 cycled across groups. P5 was
  excluded from the 3A decision because it was already inspected in Phase 2;
  P5 appears only in the read-only Phase 2 baseline/coverage audit.
- Final confirmation: three new sealed protocols in
  `configs/phase3_sealed_protocols.yaml` (ramp reversal, interrupted hold,
  asymmetric fast ramp). Not simulated, fitted, or scored by 3A.
- Groups: 10 independent groups per family (100 latent runs total). Paired
  members, temperature-strength blocks, and transfer instruments share a group;
  sparse/dense histories share the latent truth. Windowing happens only after
  the run-level split.
- Pilot: 10 groups; research mode sized to 120 groups from pilot variability
  (paired-difference SD 0.279 nm; target half-width 0.05 nm; normal
  approximation `n ≈ 120`). The research mode is not the sealed final test.

## 3. Results

All metrics are per-scan root mean squared Euclidean XY increment error at the
original pixel timestamps, in nm; lower is better. CIs are group-level paired
bootstrap intervals (2000 resamples).

### Matched control

| Comparison | Mean (nm) | Paired difference (nm) | 95% CI |
|---|---:|---:|---:|
| M3 U vs M3 T | 0.021865 / 0.021866 | +6.5×10⁻⁷ | −2.0×10⁻⁷ to 1.3×10⁻⁶ |
| M3 T+XY dense no-observer vs T | 0.021866 / 0.021866 | 0.0 | 0.0 |
| M3 T+XY dense observer vs no-observer | 0.309236 / 0.021866 | +0.287371 | 0.208522 to 0.368868 |
| M3 T+XY sparse observer vs no-observer | 0.021865 / 0.021866 | −9.6×10⁻⁷ | −1.9×10⁻⁶ to 8.7×10⁻⁸ |
| TCpl_matched T vs M3 T | 0.043483 / 0.021866 | +0.021618 | 0.010458 to 0.034621 |

The correctly specified physical family is already at 0.022 nm. Temperature
history does not improve it. The observer damages it by overfitting. Sparse
delayed history falls back and leaves the physical forecast unchanged.

### Temperature-dependent coupling

| Strength | M3 T (nm) | TCpl_nominal T (nm) | Difference (nm) | TCpl dense observer vs no-observer |
|---|---:|---:|---:|---:|
| Low | 0.720623 | 0.718320 | −0.0023 (−0.0086 to 0.0033) | 0.748300 vs 0.718320 |
| Nominal | 1.433986 | 0.031153 | −1.4028 (−1.8295 to −0.9931) | 0.260318 vs 0.031153 |
| High | 2.860980 | 1.423668 | −1.4373 (−1.8787 to −1.0161) | 1.503497 vs 1.423668 |

The physical interaction extension removes most of the on-nominal error and
much of the high-strength error. Low-strength change is negligible. The
two-mode observer does not reduce the off-nominal residual; it overfits at
nominal and often falls back under the trust region at high strength.

The remaining low/high residuals (approximately 0.72 and 1.42 nm) are systematic
and larger than the matched-control error, but they are caused by the fixed
calibration strength and were not made history-accessible by the pre-specified
observer. This is the main unresolved scientific question, not a demonstrated
residual-learning opportunity.

### Paired hidden-frame control

- Nominal theoretical X separation at 240 s:
  **1.1317328827798259 nm**;
  half-separation bound:
  **0.5658664413899129 nm**.
- Synthesized X separation: **1.131732882779822 nm** (absolute difference
  3.8×10⁻¹⁵ nm).
- All shared-prediction checks pass. The nominal shared U endpoint X error is
  **0.5658664413899253 nm**.
- Holder-only histories are identical within pairs; observable holder inputs
  cannot distinguish pair members.
- Secondary I0 bound: **0.8193260477503813 nm**; synthesized X separation
  **0.8193260477503941 nm**; all shared checks pass.
- Dense observer improves the pair-specific endpoint X error from 0.565866 to
  0.259140 nm (nominal), and from 0.409663 to 0.107426 nm (I0). Sparse delayed
  frames fall back and give no gain.

| Control | Shared U (nm) | Dense observer (nm) | Difference (nm) |
|---|---:|---:|---:|
| Nominal, NominalControl | 0.410640 | 0.299590 | −0.111051 (CI −0.139864 to −0.081229) |
| Nominal, M3 (transfer) | 2.649998 | 2.649997 | observer rejected by trust region |
| I0, I0Control | 0.375417 | 0.102913 | −0.272504 (CI −0.306118 to −0.241340) |
| I0, M3 | 0.375422 | 0.117771 | −0.257650 (CI −0.291694 to −0.221805) |

This is a classical state-estimation result: dense history helps a correct
physical model; delayed sparse history cannot overcome the release limit.

### Zero-shot transfer

Fresh instruments I1/I2, no recalibration budget:

- M3 T vs U: 1.728905 vs 1.728904 nm (no gain).
- TCpl_matched T vs M3 T: 1.686487 vs 1.728905 nm (small −0.042418 nm).
- Dense observer: all transfer cases rejected by the pre-specified trust
  region; no reliable gain.
- Between-instrument SD for M3: **0.138 nm**, versus approximately zero
  within-instrument repeatability in this deterministic forecast. Instrument
  variability dominates the repeated-noise component for the transferred model.

### Observer fallbacks and sensitivity

- 620 observer rows (310 dense, 310 sparse).
- **460 fallbacks**: 310 sparse cases because fewer than two observations are
  released in the 120 s window; 150 dense cases because the estimated mode
  amplitude exceeded the 6-prior-SD trust region.
- Only **160/310 dense** observer cases accepted a correction.
- Prior sensitivity is in `observer_prior_sensitivity.csv`; estimates shrink as
  the prior changes from 0.1 to 1.0 K. The prior was not selected using test
  outcomes.

### Predicted-image diagnostic

A representative high-strength temperature-coupling run was rendered through
the preserved raster engine (`results/phase3/3a/image_diagnostic.npz` and
`figP3A_06_predicted_image_residual.png`). Using the frozen M3 Z prediction as
a declared Z fallback for the XY-only extension:

- true distorted image vs clean reference: original distortion is visible;
- M3 predicted image RMSE vs true: **0.2116 nm**;
- TCpl_nominal + M3 Z predicted image RMSE vs true: **0.1997 nm**.

The XY-only extension has no identified Z interaction; no true Z was inserted.
This is a diagnostic, not a correction or feedback result.

## 4. Figures

English-labelled figures with units are in `results/phase3/3a/figures/`:

1. `figP3A_01_paired_hidden_frame.png` — paired perturbation, analytical
   separation, shared prediction, dense vs delayed observer.
2. `figP3A_02_horizon_errors.png` — horizon error curves for matched, nominal
   strength, and high strength.
3. `figP3A_03_temperature_coupling_strength.png` — error by mismatch strength.
4. `figP3A_04_delayed_measurements.png` — dense vs delayed observer error and
   released observation counts.
5. `figP3A_05_phase2_coverage_audit.png` — the ~82% audit and sensor-2
   parameter under-coverage.
6. `figP3A_06_predicted_image_residual.png` — predicted-image residual
   diagnostic with declared Z fallback.

The executed notebook is `notebooks/04_phase3a_forecasting.ipynb`.

## 5. Failed cases and negative results

- All sparse delayed XY observer fits fall back: the 120 s window contains no
  completed frame difference at `t0`. This is a genuine information limit, not
  an optimizer failure.
- 150 dense observer fits were rejected by the pre-specified trust region,
  mostly where the base physical model was mismatched (transfer, paired nominal
  M2/M3, matched nominal-parameter control, some temperature M3/TCpl cases).
  Naive observers can absorb model mismatch into implausibly large hidden
  amplitudes and extrapolate poorly.
- The observer worsens the matched control even when its amplitude is inside
  the trust region: extra XY history can overfit a correct physical model.
- The temperature-interaction observer does not improve the extension, and
  the M2/M3 observers do not reliably improve off-nominal strength cases.
- No residual machine learning (ridge or GRU) was trained in 3A, so its value
  remains untested. The evidence does not yet justify the GRU step.

## 6. Decision and Phase 4 recommendation

**Residual machine learning is not justified yet.** The matched control
already has a 0.022 nm error properly explained by the physical model. The
paired control is explained by classical state estimation when history is
available. The dominant temperature-coupling error is captured by the physical
interaction extension. The remaining off-nominal error is a fixed-strength
calibration mismatch; it has not been shown to be predictable from allowed
causal inputs, and the pre-specified classical observer did not resolve it.

If 3B is pursued, the pre-registered order should be:

1. Add a classical online interaction-strength/state estimator baseline.
2. Test a low-capacity ridge residual on independent groups with equal input
   budgets and a pre-specified improvement target.
3. Train a compact GRU only if ridge succeeds and enough independent training
   groups exist.

Phase 4 (correction/feedback) should remain deferred until sealed 3B/3C results
are available. The final protocols remain sealed; no practical deployment
claim is made.

## 7. Artifact index

- Entry point: `main_phase3.py --stage 3a --mode pilot`
- Results: `results/phase3/3a/`
- Run-level metrics: `run_metrics.csv`
- Horizon predictions: `run_predictions.csv`
- Run index: `run_cases.csv`
- Summary: `summary_by_scenario.csv`
- Model comparisons: `model_comparisons.csv`
- Calibration fits: `calibration_fits.json`
- Frozen models: `frozen_models.json`
- Split manifest: `split_manifest.json`
- Replication plan: `replication_plan.json`
- Audit: `audit/phase2_baseline_audit.json`, `audit/phase2_coverage_audit.json`
- Verification: `verification/legacy_pytest.txt`, `verification/phase3a_pytest.txt`
- Figures: `figures/` and `figure_manifest.json`
- Image diagnostic: `image_diagnostic.npz`, `image_diagnostic.json`
- Executed notebook: `notebooks/04_phase3a_forecasting.ipynb`
- Decision report: [PHASE3A_DECISION_REPORT.md](PHASE3A_DECISION_REPORT.md)
