# Phase 3A.3 Protocol
## Prior-Aware Online Update Gating for the Calibrated AFM Thermal-Drift Twin

**Date:** 2026-12-16  
**Status:** Pre-registered before any Phase 3A.3 development or evaluation result was generated.  
**Scope:** Phase 3A.3 only. No sealed protocol access. No Phase 3B/3C execution. No neural network, learned residual model, scan correction, active feedback, or Ridge re-screen. Phase 1–3A.2 code, configs, tests, results, and notebooks are to remain unchanged.

---

## 1. Core question

At the fixed forecast origin, can the released measurement information alone decide whether a scalar coupling-strength update is worth accepting, with the prior-calibrated physical predictor F1 as the default fallback? We quantify the new rule's incremental benefit relative to F1 and the cost of erroneous updates. F1, rejecting all updates, and an insufficient-evidence conclusion are all acceptable outcomes.

The candidate is **F3_prior_gate**: the preserved F3 scalar update preceded by a prior-predictive consistency gate. When the gate rejects, the issued strength equals the prior strength and the forecast is exactly F1. The candidate is not a new estimator and is not named F4.

---

## 2. Evidence audit and baseline provenance (historical, not new results)

Before any new simulation, the Phase 3A.1 and 3A.2 reports, statistics, per-group files, verification records, configs, and relevant source are re-read. The following historical values are recomputed from the Phase 3A.2 unrounded per-run/per-group artifacts and treated as **historical checks**, not as expectations for Phase 3A.3:

| Historical comparison (Phase 3A.2) | Reported check value |
|---|---|
| F2 vs F0, stable stronger, frame | mean improvement 0.7598 nm; median 0; 14/30 groups |
| F3 vs F1, stable nominal, frame | mean improvement −0.0204 nm; 1/30 groups |
| F2 vs the true matched base | mean improvement −0.3536 nm; 95% interval [−0.5576, −0.1578] nm |
| Original A1 rule used for F3 | acceptance 6.7%; accepted vs fallback RMSE 1.2333 / 0.5893 nm |
| F3 vs F1, run-to-run / slow / abrupt pre-scan | mean improvements 0.1240 / 0.2359 / 0.2306 nm |

The recomputation must record the exact denominator, comparison object, aggregation, and scenario for each historical value. In particular, the A1/F3 acceptance statistics are computed over the **stable category, primary frame measurement, 30 evaluation groups × 4 strength levels = 120 stable runs**; 8 updates were accepted (8/120 = 6.7%). Accepted and fallback RMSE are means over those accepted and rejected subsets, not over all runs.

Parameter provenance is recorded explicitly:

- **F0** uses the nominal extension with fixed `a = 1` and no prior calibration.
- **F1** uses the prior-run calibrated scalar strength `a_prior` and no current-run update. For each instrument and declared stable strength, the prior is the mean of four completed prior runs (protocols P1, P2, P3, P6; 4 × 960 s = 3840 s per key). The current run and its seeds are excluded.
- **F2** uses the noprior nominal fallback/update (`a = 1` prior).
- **F3** uses the prior mean, the preserved generic prior standard deviation, and the preserved A1 update rule.
- **F2/F3/F3_prior_gate** receive the same released measurement history, temperature context, forecast origin, and prior calibration records. F0/F2 are no-prior auxiliary controls.
- The true matched base is the nested `a = 0` base of the nominal extension. It is a simulation/offline scoring reference, not a deployable input. Where a comparison uses it, it is labeled a reference upper bound (the true strength is unavailable at deployment).

F1 vs F0 at the matched stable condition is large because F0 fixes `a = 1` while the matched true strength is `a = 0`; F1's prior mean at the matched calibration condition is near zero. This is a prior-information effect, not a contradiction. The exact F1 prior mean, F0 value, and base gap are recomputed and recorded. Any part that cannot be decomposed from the available artifacts is listed as unresolved; no per-group data are fabricated from rounded report values.

The preserved Phase 3A cache defect is also recorded: the old `_t_context` key omitted the observation history. The preserved audit found a maximum cached-vs-fresh difference of 0.0514 in the theta context. Phase 3A.3 uses the verified history-aware content-addressed cache (`HistoryAwareTemperatureCache` and `MeasurementHistoryCache`) or disables caching. Tests must verify that different histories do not share contexts or measurements and report the maximum enabled-vs-disabled numeric difference. The old Phase 3A results are not modified.

### 2.1 Historical clustering check

Phase 3A.2 used 6 instruments × 5 protocols. The group-level observations are crossed by instrument and protocol, so the 30 groups are not independent replicates of both factors. From the available Phase 3A.2 per-group results, the original intervals are recomputed and the following sensitivity analyses are recorded:

- leave-one-instrument-out means;
- leave-one-protocol-out means;
- instrument-cluster bootstrap;
- protocol-cluster bootstrap;
- two-way instrument × protocol cluster bootstrap, resampling instrument rows and protocol columns separately while retaining within-cell pairing and repeated runs.

The historical check is reported separately from the new Phase 3A.3 evaluation. It does not modify any Phase 3A.2 file. For Phase 3A.3, the primary sampling unit is the instrument × protocol group. Instruments are random synthetic realizations. The E1–E5/E6 temperature programs are fixed, deliberately chosen implementations; conclusions are limited to those program implementations. The primary uncertainty interval is a group-level bootstrap; instrument-cluster, protocol-cluster, and two-way cluster intervals are reported as sensitivity analyses. If a protocol is treated as a fixed factor, no claim of generalization to other protocol implementations is made.

---

## 3. Primary estimand and pre-specified aggregation

The primary metric is the preserved **pixel-time XY RMSE**:

`RMSE = sqrt(mean_over_valid_pixels((pred_x − true_x)^2 + (pred_y − true_y)^2))`, in nm, over the 240 s forecast window beginning at the fixed origin. No new metric replaces it. X and Y separate RMSE, endpoint error, and maximum intra-scan error are reported as secondary metrics. Pixel weights are equal over valid pixel times; overlapping forecast horizons and all pixels are not treated as independent observations.

For a paired run, improvement is

`Δ = RMSE(F1) − RMSE(candidate)`.

Positive Δ means benefit. The sign convention is tested. A tie tolerance of `1.0e-9 nm` is used: |Δ| ≤ 1.0e-9 nm is a tie, Δ > 1.0e-9 nm is a win, and Δ < −1.0e-9 nm is a degradation. Missing required baseline/candidate pairs are excluded and counted; no imputation is used. Within a group, paired run improvements are averaged with the pre-specified weights below; groups are then equally weighted. The primary benefit scenario is **native frame observations under run-to-run (cross-experiment) strength variation**, using the Phase 3A.2 run-to-run offsets and the fixed Phase 3A.2 forecast origin.

**Pre-specified strength strata and weights:** the four stable strength levels are equally weighted (0.25 each): matched, weak, nominal, stronger. Within each level the three run-to-run offsets (−0.0025, 0, +0.0025 1/K) are equally weighted (1/3 each). Thus each group's primary improvement is the equal-weight average of its 12 run-to-run frame improvements. The nominal-only run-to-run estimate is reported as a pre-specified anchor to the Phase 3A.2 scenario, but the primary estimate is the four-level equal-weight average. The primary scenario is not changed after seeing evaluation results.

Secondary benefit analyses, pre-specified but exploratory: slow variation, abrupt pre-scan, abrupt post-scan (nominal level, frame), and the auxiliary instantaneous point mode under the same run-to-run strength variation. The auxiliary point mode is an explicitly labelled synthetic auxiliary, not a realizable 240 s-frame acquisition. No secondary result is used to relabel the primary scenario.

---

## 4. Safety controls and decision rules

Three co-primary safety layers use the native frame measurement:

1. **true matched** stable condition (`a = 0` true strength);
2. **weak** stable condition (`a = 0.0025 1/K`);
3. **stable nominal** condition (`a = 0.005 1/K`, no change).

For each layer, candidate degradation is `D = RMSE(candidate) − RMSE(F1) = −Δ`. The layer passes only if the 95% group-level confidence **upper bound on mean degradation is ≤ 0.05 nm**. The F1 and candidate total error gaps relative to the true matched base are also reported: `RMSE(F1) − RMSE(base)` and `RMSE(candidate) − RMSE(base)`. The base uses the true strength and is labeled a reference upper bound, not a deployable comparator. The I0 instrument is reported separately for every layer. Failure of any safety layer is a candidate failure; passing the mean primary scenario cannot compensate for a safety failure.

The pre-specified provisional thresholds are 0.10 nm for the primary mean improvement and 0.05 nm for allowed mean degradation. They are research thresholds, not real AFM deployment tolerances. If the study claims "improvement of at least 0.10 nm," the 95% confidence lower bound must also be at least 0.10 nm. A confidence interval crossing zero is never used as evidence of equivalence.

**Tail-risk criteria (both required):** on the primary benefit scenario, (i) the worst-group improvement must be at least −0.20 nm, and (ii) no more than 10% of groups may have mean degradation greater than 0.05 nm (≤3/30 groups; scaled for the final n). The 5th percentile of group-level improvement is reported. A candidate that fails tail risk cannot pass even if the mean passes.

**Influence criterion:** leaving out any single instrument or any single protocol must leave the primary mean improvement positive and at least 0.05 nm. This tests dependence on a single implementation.

**Minimum effective sample:** primary and safety inference require at least 24 independent groups and at least 5 instruments. The I0 subgroup is descriptive. If the requirement is not met, the result is INSUFFICIENT EVIDENCE, not a pass.

**Multiplicity handling:** the primary benefit comparison is a single confirmatory comparison at 95% confidence. The three safety layers and the tail criteria are intersection-union requirements (all must pass), not an alpha-spending family. Secondary benefit comparisons are exploratory; unadjusted 95% intervals are shown, and any formal secondary p-value claiming significance is Holm-adjusted across the pre-specified secondary family. No secondary result changes the primary decision.

**Fixed threshold sensitivity:** fractions of groups meeting 0.05/0.10/0.20/0.30/0.50 nm improvements and the corresponding FOV pixel-equivalent thresholds are tabulated. These do not alter the pre-specified decision rule.

---

## 5. Prior-aware gate: model, formulas, and candidate family

The gate is applied **before** the preserved F3 update, using the same F3 scalar estimator and the same released history. It is an acceptance-rule ablation, not an estimator change. If F3 would reject, the candidate rejects and equals F1. If F3 accepts, the gate may still reject; acceptance can only be a subset of F3 acceptance. No history, insufficient information, a numerical anomaly, or a gate rejection forces the F1 prediction exactly.

### 5.1 F1 predictive innovation

For each run and measurement, build the same scalar whitened system as F3. Let `y_w` be the whitened observed history relative to the learned base `m`, `x_w` the whitened scalar sensitivity `Hq`, and `N_w` the nuisance design (the shared-reference common offset; none for point mode). Under the F1 fixed prior `a_prior`:

1. fit the nuisance on `y_w − a_prior x_w` by least squares;
2. form the F1 innovation residual `r_w`;
3. project onto the nuisance-orthogonal subspace with orthonormal basis `U`;
4. let `x_u = U^T x_w` and use the known observation covariance already whitened (identity) plus calibration prior uncertainty:
   `Σ_r = I + σ_prior² x_u x_u^T`;
5. compute `χ² = r_u^T Σ_r^{-1} r_u` (Woodbury form) and `dof = 2n − rank(N_w)`; `p = chi2.sf(χ², dof)`.

Here `σ_prior` is the calibration prior standard deviation from the completed prior runs, with a declared floor for numerically unreliable estimates. The observation noise, shared-reference covariance, and nuisance rank are those of the preserved measurement operator. The effective rank and dof are reported. For the primary frame (2 current frames, 1 independent contrast), the innovation has 2 dof; the measurement does not independently estimate noise or a residual variance. The F1 innovation test and the F3 fit use the same contrast, so the innovation test is a causal consistency diagnostic, **not** independent validation. The calibration prior runs are independent of the current run. The point auxiliary has 24 observations and is reported separately.

### 5.2 Prior-consistency z and excitation

For the F3 posterior scalar estimate `a_fit` and data-only `conditional_se_a`, define

`z_prior = |a_fit − a_prior| / sqrt(conditional_se_a² + σ_prior²)`.

Minimum excitation is represented by a pre-specified maximum data-only conditional SE (`max_conditional_se_a`), not by fitting a variance from the same contrast. Observation age is the latest release age, in seconds. F1 and F3 remain unchanged; the gate uses only quantities available at the forecast origin.

### 5.3 Candidate family (pre-specified, small, interpretable)

All candidates start from the preserved F3/A1 accepted update. The alternatives are ablations:

| Candidate | Additional gate conditions beyond the preserved F3/A1 update |
|---|---|
| `PG_innovation` | F1 innovation p ≤ 0.05 |
| `PG_prior_z` | z_prior ≥ 2.0 |
| `PG_combined` | F1 innovation p ≤ 0.05 and z_prior ≥ 2.0 |
| `PG_combined_excitation_age` | `PG_combined` and conditional SE ≤ 0.25 and latest release age ≤ 240 s |
| `PG_strict` | innovation p ≤ 0.01, z_prior ≥ 2.5, conditional SE ≤ 0.20, latest release age ≤ 120 s |

The final selected rule is named **F3_prior_gate**. If no candidate satisfies the development selection rule, F1 is frozen directly and the reason is recorded. The gate never uses the true strength, true change label, future errors, final-run scalar fit, random seed, filename, or scenario identifier. Paired runs with identical released history but different unseen futures must produce identical gate decisions and predictions.

### 5.4 Development-only selection

The development pilot is six independent groups (six instruments, one protocol cycle), generated from fresh non-sealed seeds. All five candidates and the preserved F3 baseline are evaluated on the same development runs. The primary development objective is the pre-specified run-to-run frame, four-level equal-weight group mean improvement. A candidate is eligible only if:

- development primary mean improvement > 0;
- primary coverage (fraction of candidate acceptances) ≥ 0.05;
- all three safety layers have development mean degradation ≤ 0.05 nm;
- development tail: worst-group improvement ≥ −0.20 nm and at most 1/6 groups with degradation > 0.05 nm;
- leaving out any single instrument or protocol leaves the primary mean > 0.

Eligible candidates are ranked by development primary mean improvement, then coverage. If none is eligible, F1 is frozen. The complete selection table is saved before evaluation. The selected candidate, gate thresholds, code hashes, config hashes, group assignments, and data split are frozen in a hashed manifest. No rule or threshold is changed after the evaluation begins.

### 5.5 Precision and evaluation group count

The evaluation target is a 95% group-level CI half-width of 0.10 nm for the primary improvement. Using the development group-level SD `s_dev`, the planning SD is `1.25 × s_dev` (small-sample inflation). The required n is `ceil((1.96 × planning_sd / 0.10)^2)`. If n ≤ 30, the evaluation uses **30 groups (6 instruments × 5 new temperature programs)**. If 30 < n ≤ 42, the evaluation uses **42 groups (7 instruments × 6 new temperature programs)**, adding an independent instrument and an independent program implementation. If n > 42, the evaluation uses 42 and reports that the target precision is not met. The final count is frozen before inspection of evaluation results. The one-time evaluation is not repeated and has no optional stopping.

Diagnostic innovation dof and conditional SE are reported for every prediction. The frame's 1-contrast limitation is a required limitation statement, not an excuse to use fewer independent groups.

---

## 6. Data, splits, and preservation

- **Development instruments:** I0 plus 5 new synthetic variants (6); **evaluation instruments:** I0 plus 5 new variants (6), or I0 plus 6 (7) only under the precision augmentation. Random variants are independent across splits; I0 is the shared fixed reference. No hidden modes are fitted; `hidden_perturbed = false`.
- **Development temperature programs:** existing non-sealed P1, P2, P3, P4, P6. **Evaluation temperature programs:** new non-sealed program implementations E1–E5, plus E6 only under augmentation. The evaluation program implementations are not used in development. The prior calibration uses completed runs under P1, P2, P3, P6, not the current evaluation run.
- **Noise seeds:** new independent namespaces for Phase 3A.3; development and evaluation temperature, sample, and reference seeds are disjoint. Prior calibration seeds are disjoint from evaluation run seeds.
- **Groups:** Phase 3A.3 groups use a new `a3_` prefix. The evaluation design is pre-assigned and frozen before the evaluation. The prior calibration is generated per evaluation instrument and strength level, four completed runs per key (3840 s per key).
- **Preservation:** explicitly allow-listed, non-sealed Phase 1–3A.2 code, configs, tests, notebooks, reports, and results are hashed before Phase 3A.3 and re-hashed after. The sealed protocol file is excluded from the manifest and is never opened, hashed, imported, copied, run, summarized, or used. New artifacts are written only to new Phase 3A.3 paths.

---

## 7. Evaluation outputs and statistical reporting

For every evaluation run and measurement, the following are recorded: group, instrument, program, scenario, level, measurement mode, observation count, independent contrasts, innovation dof, conditional SE, latest release/effective age, prior mean/std, F1 innovation χ²/p, z_prior, F3 fit, F3 decision, candidate decision, acceptance/fallback flags, and paired F1/candidate/F3 RMSEs. True strength is retained only in the scoring file and is never an estimator input.

Reported quantities:

- group-level mean, median, 95% group bootstrap CI, instrument-cluster/protocol-cluster/two-way cluster sensitivity intervals, win/tie/degradation counts, worst group, 5th percentile, and fraction of groups with degradation > 0.05 nm;
- acceptance rate with denominator, accepted vs F1 and accepted vs F3 errors on the same accepted windows, fallback error on rejected windows, harmful-update frequency and magnitude, and all-prediction net benefit;
- F3 vs F1 and candidate vs F1 differences, separating protection from fewer updates from genuine improvement;
- F1 and candidate total error gaps to the true matched base (reference upper bound), I0 separately;
- per-layer safety degradation confidence upper bounds and pass/fail;
- development risk–coverage curves with the independent evaluation frozen point highlighted; no evaluation curves are used for selection;
- change-type and measurement-mode comparisons; instrument and program sensitivity;
- FOV pixel-equivalent conversions using the preserved actual raster coordinate definition (`FOV / n_x`), with the explicit statement that this is not a registration-accuracy claim.

The report lists the real AFM inputs still missing: frame time, release/processing latency, registration noise, calibration cycle, allowable localization/position error, and real acceptance criteria. No real-AFM deployment claim is made.

---

## 8. Decision categories and stopping

The seven answers use **SUPPORTED**, **CONDITIONAL**, **NOT SUPPORTED**, or **INSUFFICIENT EVIDENCE**:

1. Is F1 still suitable as the default candidate?
2. When is an update worth making?
3. Are true matched and weak mismatch protected?
4. Is the measurement information sufficient?
5. Does the conclusion generalize across instruments and programs?
6. Is there a reason to start machine learning?
7. Is the study ready to request a separately authorized independent validation?

A candidate passes only if the primary benefit lower bound is >0, the mean reaches the provisional 0.10 nm target, all three safety layers and both tail criteria pass, and no single instrument/program is necessary. A separate claim of "at least 0.10 nm" additionally requires the lower bound ≥0.10 nm. If F1 is the only defensible default, that is reported; if the candidate fails, no Phase 3C execution is proposed. A request for independent validation is not authorization to execute Phase 3C. The study stops after the Phase 3A.3 decision report and the written Phase 3C validation plan. Phase 3C, scan correction, and any sealed protocol remain out of scope.

---

## 9. Analysis and verification plan

- New tests cover release boundary, future-perturbation invariance, same-history/different-future invariance, calibration isolation, noprior fallback, weak excitation, single-contrast limitation, shared-reference covariance, cache consistency, split isolation, crossed resampling with within-cell pairs, zero-acceptance conditional metrics, improvement sign, selected-rule freezing, and preservation of Phase 1–3A.2 results.
- Test collection safety is checked from source before running any suite. The existing sealed-protocol readability test is preserved and is not executed. If collection could read the sealed file, only explicitly allowed test files/nodes are run. The actual command, pass/fail/skip/deselect counts, and reasons are recorded without prefilled pass numbers.
- The analysis notebook is executed and includes group-level paired benefit, instrument/program sensitivity, accepted-subset comparison, risk/coverage, matched/weak safety, and change-type/measurement-mode comparisons. Figures use English labels and physical units, 300 dpi PNG plus vector output.
- Deliverables: `main_phase3a3.py`, `configs/phase3a3.yaml`, `configs/phase3a3_protocols.yaml`, new Phase 3A.3 modules/tests, `PHASE3A3_PROTOCOL.md`, `PHASE3A3_DECISION.md`, `PHASE3A3_SCIENTIFIC_SUMMARY.md`, `PHASE3C_VALIDATION_PLAN.md`, and `results/phase3a3/` audit, config snapshot, group manifests, frozen manifest, per-prediction/per-group data, statistics, verification, figures, and executed notebook.
