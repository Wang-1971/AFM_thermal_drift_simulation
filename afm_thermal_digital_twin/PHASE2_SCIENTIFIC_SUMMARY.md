# Scientific Summary — Phase 2 AFM Thermal-Drift Inverse Modeling

**Scope and status.** Phase 2 adds a reproducible inverse-modeling, structural
and practical identifiability, state-observability, uncertainty, validation, and
experimental-design framework to the Phase 1 forward digital twin. Every
quantitative result below is from the synthetic benchmark. No real synchronized
temperature and HS-AFM drift dataset was supplied, so **experimental calibration
and experimental validation remain pending**. All temperature limits and
durations are illustrative simulation settings, not measured AFM specifications.

The study deliberately separates:

1. **parameter estimation** (fitting thermal, coupling, or joint models);
2. **state observability** (whether unknown states affect measured outputs);
3. **numerical verification** (equivalence of the state-space and ODE forms,
   reproducibility, unit and sign checks);
4. **synthetic validation** (tests on independent synthetic protocols and known
   ground truth); and
5. **experimental validation** (not performed here).

These terms are not used interchangeably.

## 1. Phase 1 audit and baseline preservation

The original Phase 1 model, configurations, exported results, and notebook were
left untouched. The Phase 1 test suite was rerun and passed **60/60**. The Phase 2
audit reran the fast- and slow-heating protocols and compared every reported
numeric scalar metric against the stored Phase 1 exports. All metrics were
reproduced with maximum absolute difference **0.0** at the recorded precision.
The audit report is `results/phase2/audit/phase1_baseline_audit.json`.

The formal state-space propagator is a separate implementation of the same
linear equations. On the fast-heating protocol its maximum absolute difference
from the original `solve_ivp` trajectory is about **8.0 × 10⁻⁸ °C** (features:
**4.2 × 10⁻⁸ K**). The combined Phase 1 + Phase 2 test suite passes **106 tests**.

One convention discrepancy is documented rather than silently changed: the
Phase 1 virtual sensors measure absolute holder temperature, whereas the formal
brief writes `y_T = C_T x + b_T + ε` with `x` a temperature excursion. The
implementation therefore uses
`y_T = T_ambient + C_T x + b_T + ε`; the known ambient offset can equivalently
be absorbed into the bias.

## 2. Benchmark design and inverse-crime controls

The synthetic benchmark contains **60 runs**. It uses six complete protocols:

| Protocol | Heating (s) | Holding (s) | Peak (°C) |
|---|---:|---:|---:|
| P1 | 180 | 480 | 45 |
| P2 | 600 | 480 | 45 |
| P3 | 90 | 600 | 40 |
| P4 | 300 | 900 | 50 |
| P5 | 900 | 300 | 45 |
| P6 | multi-step | configurable | 48 |

The splits are by complete experimental run: calibration **P1, P2, P3, P6**;
validation **P4**; test **P5**. No neighbouring timestamps were randomly split.
Ground-truth parameters and states are stored in separate truth files and are
never passed to a calibration routine. Calibration code receives only
`ObservationDataset` objects, protocols, known ambient conditions, and known
measurement standard deviations.

Three alternative synthetic instruments were generated within the documented
ranges (holder time-constant multipliers 0.5–2.0, coupling perturbations
±30 %, and hidden perturbations for the nuisance instruments). Five
model-mismatch mechanisms were kept separately configurable: weak holder
neighbour conduction, ambient-temperature fluctuation, an additional slow
thermal mode, temperature-dependent coupling, and weak nonthermal drift.

**Experimental-data interface status.** Mode A (synthetic calibration) is
complete. Mode B (synchronized experimental temperature and drift calibration)
and Mode C (drift-only descriptive analysis) have working ingestion,
unit/sign/coordinate conversion, reference-alignment, missing-channel, and
alignment interfaces but are pending real HS-AFM data. The interface keeps
absolute, cumulative-relative, incremental, velocity, and image-registration
displacement distinct, does not automatically detrend observations, and uses
frame-averaged thermal features for frame-averaged drift. A synthetic Mode A
raw/aligned diagnostic is shown in
`results/phase2/figures/figP2_S2_experimental_data_interface_diagnostics.png`;
it contains no experimental measurements. No thermal-parameter identification
is claimed from drift-only Mode C data.

## 3. Structural identifiability

At the nominal/fitted point the normalized sensitivity matrix and local Fisher
information give the following structural results:

| Analysis | Rank | Parameter count | Finding |
|---|---:|---:|---|
| Temperature-only, all thermal parameters + sensor biases | 8 | 12 | Four holder time constants and four sensor biases identifiable; hidden frame/scanner time constants and gains have zero sensitivity. |
| Joint, all thermal parameters + all coupling coefficients + biases | 25 | 27 | Exactly two missing directions, corresponding to two gain–coupling scaling symmetries. |

The gain–coupling scaling was verified numerically: replacing
`g_frame → c g_frame`, `B[:, frame] → B[:, frame]/c` changed predicted drift by
at most **2.3 × 10⁻¹³ nm**; the scanner analogue changed it by at most
**1.4 × 10⁻¹³ nm**. Exchanging the two hidden mode labels and their coupling
columns changed drift by at most **2.5 × 10⁻¹³ nm**. Consequently:

- hidden gains are **not separately identified** from their coupling columns;
- hidden frame and scanner labels are interchangeable without independent
  temperature measurements;
- the Phase 2 calibration fixes hidden gains at documented nominal values and
  reports effective coupling coefficients;
- hidden time constants are structurally identifiable in the full joint model
  under the assumed model structure, but their practical precision must be
  checked separately.

Holder-only temperature data cannot identify hidden time constants or gains.
The local FIM is a local diagnostic; it is not a proof of global structural
identifiability.

## 4. Practical identifiability and hidden state observability

For the practical identifiable parameterization (four holder time constants,
two hidden time constants, 15 coupling coefficients; hidden gains fixed), the
calibration data give:

- rank **21/21** at the local practical point;
- condition number about **5.27 × 10⁴**;
- weakly identifiable east–west coupling coefficients:
  `B_x,EW`, `B_x,NS`, `B_y,EW`, and `B_z,EW` (marginal relative standard errors
  above the 25 % threshold);
- holder-mean, hidden-frame, hidden-scanner, north–south, and most frame/scanner
  coupling coefficients classified as identifiable under the tested conditions.

Selected profile likelihoods confirm the asymmetry: the approximate 95 % profile
interval for `B_y,EW` is about `[-10.75, 3.19] nm/K` (the synthetic truth is
within it), while the holder-3 time constant is sharply constrained to about
`[90.78, 90.82] s`. The grid-based intervals are local profile summaries, not
global confidence sets.

The observability analysis gives the expected structural limitation:

| Measurement configuration | Observable state dimension |
|---|---:|
| 1 holder temperature sensor | 1 |
| 2 holder temperature sensors | 2 |
| 3 holder temperature sensors | 3 |
| 4 holder temperature sensors | 4 |
| 4 holder sensors + X/Y drift | 6 |
| 4 holder sensors + X/Y/Z drift | 6 |

For holder-only outputs the hidden-column norm of the observability matrix is
**zero** for all 15 nonempty sensor subsets. This follows analytically from the
block-lower-triangular Phase 1 topology. More holder sensors do **not** resolve
the structural unobservability of the frame/scanner states.

Adding drift observations creates a direct output pathway and can give a
full-rank six-state observability matrix in the linearized model. That is not a
claim that hidden states are recoverable with useful precision: the practical
conditioning is poor, and the thermal gains remain confounded with the coupling
rows. Forward computation of hidden states with known parameters and initial
conditions is also not output-based state reconstruction.

The optional reciprocal six-node network, built from positive heat capacities
and symmetric nonnegative conductances, gives rank 6 with four holder sensors.
Its reciprocal feedback is a physically motivated hypothesis, not a
measurement-validated connection; the baseline model remains separate.

## 5. Thermal parameter identification

Four holder time constants were estimated from the noisy, all-sensor
temperature trajectories using bounded nonlinear least squares in
log-time-constant coordinates, with multiple starting points. For synthetic
instrument I0:

| Parameter | Ground truth (s) | Initial (s) | Estimate (s) | Relative error |
|---|---:|---:|---:|---:|
| τ_holder,1 | 64.5383 | 35.0 | 64.5373 | −1.6 × 10⁻⁵ |
| τ_holder,2 | 62.5742 | 70.0 | 62.6013 | +4.3 × 10⁻⁴ |
| τ_holder,3 | 90.8010 | 100.0 | 90.8012 | +3.1 × 10⁻⁶ |
| τ_holder,4 | 100.7070 | 150.0 | 100.7006 | −6.4 × 10⁻⁵ |

The low/nominal/high measurement-noise runs (scales 0.5/1.0/2.5) recovered holder
time constants within about **0.04 s** across noise levels. The local confidence
intervals are reported in
`results/phase2/calibration/thermal_parameter_recovery.csv`.

Hidden frame/scanner time constants were not estimated from holder temperatures;
a direct finite-difference check shows zero sensitivity of holder outputs to
those parameters. In the joint model their estimates were 410.9 s and 188.2 s
versus nominal 420 s and 210 s, with wide local intervals. This is a practical
weakness even though the full structural model has no exact hidden-time-constant
null direction.

## 6. Thermo-mechanical coupling identification

With thermal features from the fitted holder model, full XYZ drift observations,
and all calibration protocols, weighted least squares gives an estimated
coupling matrix with RMSE **1.07 nm/K** against the synthetic I0 truth. The
feature design has rank 5 per axis but condition number about **3,527**. The
weakly conditioned east–west direction is directly responsible for the
poorly recovered `B_y,EW` coefficient (the fit can differ substantially from
truth even when drift residuals are at the noise level).

Relative observations were fitted using
`δd = B[θ(t) − θ(t_ref)]`. The X/Y-only fit correctly leaves the entire Z row
as `NaN` and reports it as unobserved. No Z coupling is claimed when Z is not
measured.

Regularization dependence is strong because of the condition number. On
standardized weighted columns, ridge penalty `α = 10⁻⁶` gave B RMSE 1.24 nm/K,
while `α = 10⁻⁴` and `α = 10⁻²` that increased to 28.7 and 79.2 nm/K
respectively; this demonstrates that small penalties can dominate the weak
singular directions. OLS and WLS were nearly identical; constrained least
squares with wide bounds was also nearly identical in this benchmark.

Excitation matters:

| Excitation group | Rank per axis | Condition | B RMSE (nm/K) | Held-out P4 drift RMSE, X/Y/Z (nm) |
|---|---:|---:|---:|---|
| P1 | 5 | 2,943 | 1.236 | 0.047 / 0.052 / 0.013 |
| P2 | 5 | 5,018 | 1.155 | 0.047 / 0.029 / 0.017 |
| P6 | 5 | 4,725 | 4.843 | 0.105 / 0.090 / 0.004 |
| P1+P2 (multiple rates) | 5 | 3,642 | 0.849 | 0.018 / 0.032 / 0.009 |
| P1+P3 (different peak/hold) | 5 | 2,771 | 1.809 | 0.045 / 0.033 / 0.007 |
| All calibration | 5 | 3,508 | 1.044 | 0.013 / 0.028 / 0.004 |

Lower parameter error and lower held-out error are related but not identical:
the multi-rate pair gave the lowest B RMSE, while the all-calibration set gave
the lowest held-out drift error. A low trajectory residual alone is not proof
of accurate individual coupling coefficients.

## 7. Joint thermal–coupling calibration

Three estimators were executed on the matched benchmark:

| Method | Success | Runtime (s) | B RMSE (nm/K) | Held-out drift (X/Y/Z nm, P5) | Hidden frame / scanner (s) |
|---|---:|---:|---:|---:|---:|
| Sequential | yes | 4.4 | 1.073 | 0.0073 / 0.0184 / 0.0028 | fixed 420 / 210 |
| Variable projection | yes | 16.4 | 1.864 | 0.0073 / 0.0184 / 0.0028 | 410.9 / 188.2 |
| Explicit joint least squares | yes | 49.2 | 1.864 | 0.0073 / 0.0184 / 0.0028 | 410.9 / 188.2 |

A deliberately under-budget stress attempt (`max_nfev = 1`) failed with
"maximum number of function evaluations is exceeded"; it is exported with
`success=False` in `calibration_outcomes.csv` and
`calibration_failure_demo.json` rather than being silently treated as an
estimate.

All successful and unsuccessful per-start records are exported in
`results/phase2/calibration/calibration_outcomes.csv`. The variable-projection
and explicit-joint estimates agree closely, as expected because the coupling
coefficients enter linearly and are solved conditionally in the first method.
The explicit joint optimization required more time but converged.

The sequential model is **more parsimonious** and, for the specific I0
benchmark where the hidden time constants happen to be nominal, it slightly
outperformed the jointly estimated model on the held-out P5 image error while
the joint model was slightly better on P4. Thus the most complex identifiable
model is not automatically the most predictively accurate on every protocol.
The hidden-gain degeneracy is still avoided in both methods by fixing gains, and
no separate gain/coupling identification is claimed.

## 8. Uncertainty propagation

The primary parameter ensemble used the local joint covariance at M3. It is
labelled as a **local Gaussian approximation**, not an exact posterior.
Trajectory-level moving-block bootstrap was also run for holder time constants
and conditional coupling coefficients; the bootstrap resampled whole residual
blocks rather than independent timestamps.

On the held-out P5 test protocol:

- Peak lateral drift across 12 parameter draws varied only from about
  **88.60 to 88.83 nm**, with median-level peak near **88.69 nm** (synthetic
  ground-truth peak is close to this range).
- Predicted combined-image RMSE versus the reference surface varied from about
  **0.851 to 0.877 nm** across parameter draws.
- Parameter-induced drift intervals covered the synthetic true drift in
  **100 % (X), 95.8 % (Y), and 87.0 % (Z)** of test-time points.
- Approximate 95 % parameter-induced holder-temperature intervals covered the
  true holder temperatures for sensors 1, 3, and 4, but sensor 2 coverage was
  essentially zero because the tiny local intervals excluded a small model-fit
  bias.
- Prediction intervals that added independent Gaussian measurement noise had
  empirical coverage of about **81.6–82.5 % for drift** and **81.7 % for holder
  temperature** on independent noise replicates, below the nominal 95 %. This
  is a real under-coverage warning: the local covariance does not capture all
  bias/model-form error.

These results show that small parameter-induced drift intervals can coexist with
poor coverage. The intervals are not relabelled as calibrated confidence
intervals, and the under-coverage is reported explicitly.

The separate initial-state ensemble and the diagnostic model-form spread across
M0–M4 are stored in the uncertainty report and arrays. Model-form spread is a
structural diagnostic, not a probability distribution. No real-data coverage
claim is possible.

## 9. Held-out validation and model comparison

On unseen test protocol P5, using the same reference surface and scan settings:

| Model | Thermal RMSE (°C) | Drift RMSE X/Y/Z (nm) | Image RMSE vs ground truth (nm) | Feature geometric error (nm) |
|---|---:|---:|---:|---:|
| M0 uncalibrated | 0.619 | 19.50 / 19.44 / 1.04 | 0.509 | 7.19 |
| M1 holder thermal | 0.000325 | 18.79 / 6.53 / 1.07 | 0.356 | 5.26 |
| M2 calibrated coupling | 0.000325 | 0.007 / 0.019 / 0.0025 | 0.000833 | 0.014 |
| M3 joint identifiable | 0.000325 | 0.007 / 0.018 / 0.0028 | 0.000882 | 0.015 |
| M4 reciprocal network | 0.807 | 0.026 / 0.020 / 0.007 | 0.00232 | 0.015 |

The M0 uncalibrated model is clearly inadequate. Temperature fitting improves
dramatically at M1, but drift remains badly wrong; coupling calibration at M2 is
what makes drift and image prediction accurate. M3 and M4 are close to M2 on
drift/image prediction despite different parameterization. On P4, M3 gave a
slightly lower image RMSE than M2 (0.00380 vs 0.00526 nm), while on P5 M2 was
slightly better (0.000833 vs 0.000882 nm). Hence the preferred model depends on
the held-out protocol and the target metric; no universal superiority is claimed.

Image localization errors are **not** judged against the undistorted reference
surface alone. The geometric-distortion error compares predicted and true
feature-localization error vectors; the reference-surface localization error is
also reported but can be confounded with the true drift-induced shift.

## 10. Model-mismatch robustness

Calibration on data with one separately configured mismatch mechanism, followed
by P5 evaluation, gave:

| Mismatch mechanism | B RMSE vs primary (nm/K) | P5 drift RMSE X/Y/Z (nm) | P5 image RMSE (nm) |
|---|---:|---:|---:|
| Matched | 1.86 | 0.007 / 0.018 / 0.003 | 0.00088 |
| Weak holder coupling | 20.4 | 0.018 / 0.028 / 0.005 | 0.00058 |
| Ambient fluctuation | 5.14 | 0.103 / 0.112 / 0.009 | 0.01295 |
| Extra slow mode | 16.6 | 0.017 / 0.024 / 0.008 | 0.00256 |
| Temperature-dependent coupling | 20.8 | 1.099 / 0.554 / 0.078 | 0.03596 |
| Nonthermal drift | 1.57 | 0.131 / 0.078 / 0.035 | 0.02155 |

Some mechanisms are absorbed into effective coupling or hidden-mode changes
(extra slow mode, weak holder coupling), while temperature-dependent coupling
causes the largest held-out drift error and image error. Nonthermal drift is not
representable by the thermal features and produces time-correlated residual
error. The mismatch results do not define a universal safety margin; they show
which model-form errors matter most for this benchmark.

## 11. Sensor-subset analysis

All 15 nonempty holder-sensor subsets were evaluated for observability and for
practical parameter/prediction accuracy. A striking negative result is that
very large unobserved-holder time-constant errors can coexist with small
held-out drift errors:

| Sensor subset | Observable dimension (temperature only) | Observed-tau RMSE (s) | Unobserved-tau deviation (s) | Held-out lateral drift RMSE (nm) |
|---|---:|---:|---:|---:|
| {1} | 1 | 0.001 | 29.3 | 0.052 |
| {2} | 1 | 0.027 | 33.6 | 0.082 |
| {1,2} | 2 | 0.019 | 35.5 | 0.024 |
| {1,2,3,4} | 4 | 0.014 | 0.0 | 0.021 |

Effective coupling can partially compensate for wrong unobserved thermal states
on the held-out drift trajectory. This is precisely why a low drift prediction
error is not evidence of correct hidden thermal states or correct full
parameters. It also does not mean that the extra sensors are unnecessary:
unobserved temperatures remain wrong, parameter recovery is not identifiable
for those states, and sensor subset choice matters for calibration and
diagnostics even when a drift-only score looks good.

## 12. Experimental design

The rank-aware local design analysis for the identifiable parameterization gave
the following values with a **calibration protocol (P1) as the fixed reference**
for propagated drift uncertainty; the held-out test protocol P5 was not used as
a reference or in fitting/model selection. P5 appears in the candidate table
only as a known schedule; no test observations are used:

| Protocol | Minimum informative singular value | Expected prediction drift RMS std (nm) |
|---|---:|---:|
| P1 | 0.603 | 0.0342 |
| P2 | 0.365 | 0.0443 |
| P3 | 0.563 | 0.0415 |
| P4 | 0.558 | 0.0300 |
| P5 | 0.325 | 0.0475 |
| P6 | 0.386 | 0.0491 |

The ranking is P4, P1, P3, P2, P5, P6. The ranking of P4 as the best candidate
was unchanged when a non-test reference was used. P4-like excitation (50 °C
peak, 300 s heating, 900 s hold) ranked best, but P4 was intentionally withheld
from the Phase 2 calibration and is a future-experiment recommendation. P4 is
not claimed to be experimentally safe. Shorter sampling intervals improve the
minimum singular value and D-optimality: over the tested P4 scheme, the minimum
singular value fell from 0.558 at 1 s to 0.126 at 20 s. Increasing the
measurement-noise scale from 0.5 to 2.0 reduced the minimum singular value from
1.115 to 0.279. Adding Z measurements raised the identifiable-model rank from
16 (X/Y) to 21 (X/Y/Z) and increased the log-determinant information.
A supplementary cooling-duration sweep on P4-like excitation (cooling 150, 300,
600, and 900 s) gave expected drift RMS uncertainty 0.0265, 0.0300, 0.0342, and
0.0356 nm respectively; within this simulated range the shortest cooling scored
best, but this is schedule-specific and is not a general experimental
recommendation.

Recommended future experiments from these simulations:

1. Use all four holder sensors; adding more is not useful for hidden-state
   observability, but all four are needed to identify all four holder time
   constants and improve practical conditioning.
2. Record X, Y, and Z drift. X/Y-only fits cannot identify Z coupling rows.
3. Sample at 1 s or faster for this time-scale range; 2 s and slower lose
   information.
4. Include multiple heating rates, peak temperatures, holding durations, and a
   multi-step protocol. P6 alone is not a substitute for combined excitation.
5. Use a P4-like high-information protocol and at least one faster/slower
   protocol in a future experimental design, subject to instrument and sample
   compatibility checks.
6. Obtain independent frame/scanner temperature measurements if the objective
   is to identify thermal gains separately from coupling, not merely predict
   drift.
7. Record the metadata listed in `results/phase2/experimental_design/recommendations.json`,
   including sign convention, reference time, frame timing, sensor placement,
   uncertainties, and instrument/sample conditions.

## 13. Answers to the motivating questions

1. **Thermal time constants from noisy temperatures?** Yes for the four holder
   time constants under the tested noisy protocols. Hidden time constants are
   not identifiable from holder temperatures alone; they are only weakly
   practically identified from drift plus temperature in the joint model.
2. **Effective coupling from drift?** Yes for most coefficients with rich
   multi-protocol excitation, but the east–west coefficients are weakly
   identified and can be badly biased. X/Y-only data do not identify Z rows.
3. **Structurally identifiable parameters?** Holder time constants and sensor
   biases; not hidden gains or hidden time constants from holder-only data.
   Full-model structural rank is 25/27 due to two gain–coupling symmetries, plus
   discrete hidden-mode interchangeability.
4. **Practically identifiable parameters?** Four holder time constants and most
   B entries, with weak east–west coefficients; hidden time constants have wide
   intervals. The practical FIM is full rank but ill-conditioned.
5. **Can four holder sensors provide sufficient hidden-state information?** Not
   in the structural state-space sense. Adding drift gives rank 6 in the ideal
   linear model, but hidden gains remain confounded and practical noise
   sensitivity is severe.
6. **How does parameter uncertainty propagate?** It produces small changes in
   simulated drift near the fitted optimum, but local intervals under-cover
   independent synthetic noise replicates and can miss model bias. Image metrics
   show narrow parameter-induced spread but model-form mismatch can dominate.
7. **Do calibrated parameters generalize to unseen protocols?** Yes on synthetic
   held-out P4/P5 for drift and image prediction relative to M0, but not
   uniformly: M2 and M3 trade places by protocol, and model-mismatch mechanisms
   can degrade prediction substantially.
8. **What data are required?** Synchronized stage and holder temperatures over
   multiple protocols, independent hidden-state temperature proxies, relative
   XYZ drift with explicit sign/reference conventions, stable fiducial surfaces,
   hold-out protocols, repeated cycles, and full metadata. No real experimental
   validation is possible until these are collected.

## 14. Negative findings and unresolved limitations

- The full joint model is not automatically the best predictive model. Hidden
  time-constant estimation added variance and, for this synthetic instrument,
  did not improve test prediction over the parsimonious sequential model.
- Large unobserved thermal-state errors can be hidden by effective coupling
  compensation in held-out drift predictions.
- Local covariance intervals under-covered independent synthetic noise
  replicates (about 82 % rather than 95 %), and one holder-temperature channel
  showed near-zero parameter-interval coverage because a small fitting bias was
  outside the narrow local interval.
- Ridge regularization strongly changes the ill-conditioned east–west
  coefficients even for small penalties.
- The ambient-fluctuation, extra-slow-mode, temperature-dependent-coupling, and
  nonthermal-drift benchmarks show that different physical omissions have very
  different effects; the matched-model result is not a general robustness claim.
- The reciprocal-network observable rank is a property of an unvalidated
  hypothetical topology. It is not evidence that the real frame/scanner states
  are observable or that reciprocal coupling exists.
- No real HS-AFM data were available. Mode B and Mode C are implemented as
  interfaces but are not populated or validated. No claim of experimental
  validation is made.

## 15. What Phase 2 provides for Phase 3

The repository now provides a defensible baseline for future physics-informed
learning:

- identifiable and non-identifiable parameters are separated;
- hidden-state observability and gain–coupling symmetries are documented;
- calibration targets, noise weights, and held-out splits are explicit;
- residual and uncertainty diagnostics reveal where learned models can help
  (model-form error, nonthermal drift, temperature-dependent coupling, ambient
  fluctuations) without being used to disguise non-identifiability;
- Mode B and Mode C interfaces are ready for real HS-AFM data.

Phase 3 should not treat a low empirical drift error as proof of physical
parameter recovery. It should use the Phase 2 identifiable parameterization,
respect the gain–coupling symmetries, validate against real independent
measurements, and report calibration/coverage failures rather than hiding them.
