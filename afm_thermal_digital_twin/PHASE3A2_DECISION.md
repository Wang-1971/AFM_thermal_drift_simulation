# Phase 3A.2 Decision Report
## Measurement-Aware Adaptive Forecasting and Operating-Regime Analysis for AFM Thermal Drift

**Date:** 2026-12-16  
**Status:** Phase 3A.2 completed. Synthetic development and independent synthetic evaluation.  
**Scope guard:** No sealed protocol was read, executed, summarized, or used. No neural network was trained. No scan correction or active feedback was implemented. Phase 3B/3C were not started.

---

## 1. Executive decision

Phase 3A.2 supports **instrument-specific offline prior calibration for stable instruments**. It supports **conditional online adaptation only when the instrument strength changes in a way that is observable in the released history** and the available history is adequate. It does **not** establish a uniform benefit, a globally safe online rule, or an AFM-application-level practical benefit.

The independent evaluation gives three primary results that must be read together:

1. **F2 vs F0, stable strong mismatch, frame 240 s:** mean improvement **0.7598 nm** (95% group CI 0.4105–1.1102; instrument-cluster CI 0.6388–0.8668), but **median 0.0**, only **14/30 groups** improve, and the worst group degrades by **−0.4484 nm**.
2. **F2 vs F0, stable strong mismatch, auxiliary point 10 s:** mean improvement **0.8491 nm** (CI 0.4195–1.2807), **median 1.0471 nm**, **21/30 groups** improve, but the worst group degrades by **−1.3823 nm**.
3. **F3 vs F1, stable nominal, frame 240 s (pre-specified primary):** mean improvement **−0.0204 nm** (CI −0.1003 to 0.0390), only **1/30 groups** improves. The prior-calibrated F1 strategy is sufficient on stable data; online adaptation does not add value there.

The A1 acceptance rule is retained as the frozen baseline, but the independent evaluation reveals a serious limitation: **F3 accepted updates are rare and harmful when accepted** (accepted error 1.2333 nm vs fallback 0.5893 nm). The existing diagnostics did not identify those unreliable updates. A prior-aware acceptance gate remains a **future hypothesis**, not an evaluated Phase 3A.2 method.

---

## 2. Preservation and the Phase 3A cache audit

The Phase 3A.1 audit was rerun inside the Phase 3A.2 audit. It reproduced the Phase 3A.1 primary and dense results exactly; the maximum absolute metric difference was **0.0** for all four reproduced metrics. The original `results/phase3/` tree was preserved. The sealed protocols were not accessed.

| Preserved Phase 3A.1 result | Reported | Reproduced |
|---|---:|---:|
| Primary sparse-window A1 adaptive | 0.5366 nm | 0.5366 nm |
| Primary TCpl_nominal baseline | 1.1676 nm | 1.1676 nm |
| Primary mean improvement | 0.6310 nm | 0.6310 nm |
| Primary 95% CI | 0.2362–1.0543 | 0.2362–1.0543 |
| Primary win count | 6/10 | 6/10 |
| Dense improvement | 0.8787 nm | 0.8787 nm |
| Dense win count | 10/10 | 10/10 |
| Low-excitation improvement | 0.1996 nm | 0.1996 nm |
| Low-excitation win count | 2/10 | 2/10 |
| Prior-budget fallback | 0.2319 nm | 0.2319 nm |
| Prior-budget adaptive-minus-fallback | 0.0 nm | 0.0 nm |
| Sparse-window improvement | 0.0 nm | 0.0 nm |
| Ridge pilot | 0.5411 nm | 0.5411 nm |
| Ridge baseline | 0.5366 nm | 0.5366 nm |
| Ridge alpha | 1000 | 1000 |

The preserved Phase 3A cache discrepancy is confirmed. The Phase 3A `_t_context` cache key contained protocol, thermal parameters, t0, and frame duration, but **not the holder-temperature observation history**. Two runs with different noise seeds but the same protocol reused the first run's context; cached vs fresh theta differed by up to **0.05138** (0.0514 K equivalent). Phase 3A.1 clears the cache for every run and prior-calibration trajectory; the original Phase 3A results are not modified. Phase 3A.2 uses content-addressed SHA-256 keys for both the temperature context and the measurement history. The audit verified:

- cached vs uncached history-aware temperature context: maximum difference **0.0**;
- different histories produce distinct contexts: maximum theta difference **0.11742**;
- cached vs uncached measurement history: maximum difference **0.0**;
- different seeds produce different measurements.

The A1 reproduction and cache audit are recorded in `results/phase3a2/audit/phase3a2_audit.json` and `phase3a1_reproduction.json`.

---

## 3. What Phase 3A.2 built

### 3.1 Causal measurement timing

Each observation has an explicit acquisition start and end, effective timestamp, processing/registration latency, release time, and forecast origin. A measurement contributes only when `release_time <= t0_forecast`. The validated primary mode is the **frame-level** model with 240 s frames, 960 s window, and 5 s latency. The auxiliary mode is an explicitly labelled **instantaneous point-mode synthetic observation** (10 s interval, 240 s window, 5 s latency). The point mode is not claimed to be a realizable 240 s-frame acquisition; it is used as a fast-auxiliary sensitivity mode. No unrealistically frequent frame mode is used in the primary design.

At the Phase 3A.2 forecast origin the primary frame mode releases **2 current frames**, **1 independent contrast**, latest effective age 360 s, latest release age 235 s, and a shared noisy reference frame whose release age is 715 s. The auxiliary point mode releases 24 observations and 24 contrasts with a 10 s latest effective age and a 5 s release age.

The measurement noise model uses shared reference covariance for the frame mode (same reference for current frames), diagonal sample noise, a Z-axis nuisance for frame-level differences, and independent contrasts computed from the covariance. The point mode has no Z nuisance. Tests verify release causality, frame acquisition consistency, shared-reference covariance, and the no-future-leakage property.

The timing pilot swept point interval (1/5/10/30/60/120/240 s), point latency (0/5/15/30/60 s), point window (60/120/240/480/960 s), frame duration (60/120/240 s), frame latency (0/5/15/30/60 s), and sample noise (0.5/0.75/1.0/1.5 nm). The pilot is development evidence from 6 groups; it is not the independent sample.

### 3.2 Instrument stability benchmark

The benchmark crosses five scenarios (stable; run-to-run offset; slow within-run variation; abrupt pre-scan; abrupt post-scan) with matched, weak, nominal, and stronger mismatch. Strength profiles are reconstructed as base plus `f(t) × interaction`, with the declared time-varying profile. The stable nominal construction was verified against the Phase 2 generator to within 1e-8 nm; `theta @ coupling.T` reconstructs the drift. The true strength is not leaked to the adaptation; the adaptation sees only the causal measurement history, the temperature-conditioned context, and, for F1/F3, completed prior-run calibration. No unrestricted hidden mode is estimated.

### 3.3 Strategies

- **F0** — frozen nominal fallback (nominal extension, a = 1).
- **F1** — prior-run calibrated fallback (a from completed prior runs; no current-run observations).
- **F2** — causal scalar online adaptation with nominal prior/fallback.
- **F3** — causal scalar online adaptation initialized from the prior.
- **F4** — classical baselines (persistence and constant velocity).
- **M3_matched_base** — the nested a = 0 base of the I0 extension. It is the matched control for F2; it is **not** the preserved Phase 3 M3 comparator.

F2 and F0 are equal-information except for the causal online update. F3 and F1 are equal-information except for the causal online update. F1 adds prior calibration relative to F0. Prior calibration uses only **completed prior runs**, excludes the current run, and records the duration and count. Each prior key has 4 prior runs of 960 s (3840 s total), using protocols P1, P2, P3, and P6; 96 prior runs are used in each split. The current evaluation run and its seeds are disjoint from the prior runs.

### 3.4 Acceptance rule

The Phase 3A.1 A1 rule is preserved as the frozen baseline. Development-only screening compared A1 with `two_contrast`, `se_025`, `age_240`, `consistency_1p5`, and `two_contrast_se_025`. None produced a better development objective that also met the coverage and safety constraints; the frozen design retained **A1_frozen**. The design was frozen before the 30-group independent evaluation. The candidate screen is recorded in `results/phase3a2/pilot/acceptance_rule_selection.csv`.

### 3.5 Groups and inference

The development pilot used 6 independent groups (6 instruments, one protocol cycle). The independent evaluation used **30 groups** (6 instruments × 5 protocols), 28 runs per group, and 840 latent runs. The evaluation instruments use independent random variants and seeds from the development split; I0 is the shared fixed baseline. Primary inference is on independent groups, not pixels or overlapping forecast windows. The uncertainty reporting includes group-level bootstrap CIs and instrument-cluster bootstrap CIs, mean and median paired improvements, win fractions, worst-group degradation, and the full group distribution.

The evaluation produced 840 latent runs, 11,760 metric rows, 58,800 prediction rows, and 96 prior runs. The main trajectories, forecasts, and pixel-time metrics are stored under `results/phase3a2/evaluation/`. The independent split was not used for rule selection.

---

## 4. Measurement-availability findings

The primary measurement state is sparse: at t0 the frame mode has only two usable current frames. The independent evaluation shows that the same F2 vs F0 comparison is more consistent with the 24-observation auxiliary point mode than with the 2-observation frame mode:

| Mode | Current observations | Independent contrasts | Mean improvement | Median | Win fraction | Worst group |
|---|---:|---:|---:|---:|---:|---:|
| Frame 240 s, 960 s window, 5 s latency | 2 | 1 | 0.7598 nm | 0.0000 nm | 14/30 (46.7%) | −0.4484 nm |
| Point 10 s, 240 s window, 5 s latency (auxiliary) | 24 | 24 | 0.8491 nm | 1.0471 nm | 21/30 (70.0%) | −1.3823 nm |

The point mode's worst group is worse, so more observations do not guarantee safety. The consistent message is that the frame 240 s primary is a sparse-history regime and that availability materially changes the distribution of outcomes.

The development timing pilot gives the following strong-mismatch F2 patterns:

| Sweep | Condition | F2 error (nm) | Observation context |
|---|---:|---:|---|
| Frame duration | 60 s | 0.591 | 14 current frames |
| Frame duration | 120 s | 0.574 | 6 current frames |
| Frame duration | 240 s | 0.966 | 2 current frames |
| Frame latency | 0 s | 0.723 | 3 frames, including the frame ending at the origin |
| Frame latency | 5 s | 0.966 | 2 frames |
| Point latency | 0–5 s | 0.708–0.709 | 25–24 observations |
| Point latency | 15–60 s | 0.746–0.749 | 23–19 observations |
| Point noise | 0.5/0.75 nm | 0.709 | 24 observations |
| Point noise | 1.0/1.5 nm | 0.743/0.739 | 24 observations |
| Point window | 60 s | F3 0.518 | 6 observations |
| Point window | 120 s | F3 0.556 | 12 observations |
| Point window | 240–960 s | F3 0.639 | 24–95 observations |

F0 and F1 are flat across timing sweeps by construction. F2/F3 respond. The timing pilot is a 6-group development benchmark; the independent evaluation did not sample all of these timing conditions. The detailed plots are P3A2-2 through P3A2-4.

**Interpretation.** The qualitative direction is supported: availability, latency, and frame duration matter, and the 240 s two-frame primary is the weakest regime. A universal minimum cannot be specified from this study. The evidence supports the following **provisional** operating statement:

- at least 2 current frames / 1 independent contrast is required for any current-run update in the frame mode;
- 6–24 current observations materially improve the consistency of the mean effect, but do not eliminate group-level harm;
- latency should be small enough that the most recent frame is not lost (0–5 s in this benchmark; 15–60 s degraded the point mode);
- frame durations shorter than 240 s (60/120 s) were better in the development timing pilot;
- the 2-observation/1-contrast primary is a lower-bound availability case, not a recommended operational mode.

These are provisional design statements, not application-qualified thresholds.

---

## 5. Offline calibration versus online adaptation

The independent evaluation separates stable-instrument performance from changing-strength performance:

| Comparison | n | Baseline | Candidate | Mean improvement | Median | Win | Worst group | Group 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Primary F2 vs F0, stable stronger, frame | 30 | 1.5721 | 0.8123 | **0.7598** | 0.0000 | 14/30 | −0.4484 | 0.4105–1.1102 |
| Primary F2 vs F0, stable stronger, aux | 30 | 1.5721 | 0.7230 | **0.8491** | 1.0471 | 21/30 | −1.3823 | 0.4195–1.2807 |
| Primary F3 vs F1, stable nominal, frame | 30 | 0.6144 | 0.6349 | **−0.0204** | 0.0000 | 1/30 | −1.0029 | −0.1003–0.0390 |
| Secondary F3 vs F1, run-to-run nominal | 30 | 0.9038 | 0.7798 | **0.1240** | 0.0983 | 16/30 | −0.3332 | 0.0663–0.1867 |
| Secondary F3 vs F1, slow nominal | 30 | 0.9984 | 0.7625 | **0.2359** | 0.0000 | 11/30 | −0.2205 | 0.1163–0.3739 |
| Secondary F3 vs F1, abrupt pre nominal | 30 | 0.9988 | 0.7682 | **0.2306** | 0.0000 | 14/30 | −0.6638 | 0.0627–0.3971 |
| Secondary F3 vs F1, abrupt post nominal | 30 | 1.5641 | 1.5788 | **−0.0146** | 0.0000 | 1/30 | −0.8284 | −0.0828–0.0390 |

Instrument-cluster CIs: F2/F0 strong frame 0.6388–0.8668; F2/F0 strong aux 0.6799–1.0481; F3/F1 stable nominal −0.1003–0.0390; run-to-run 0.0887–0.1526; slow 0.1808–0.2925; abrupt pre 0.0920–0.3509.

The principal conclusions are:

1. **Stable instruments:** the prior-calibrated F1 is sufficient across stable levels. Additional descriptive group comparisons (not all pre-specified primary) gave F1 vs F0 mean improvements: matched **+1.0751 nm** (28/30 wins), weak **+0.4423 nm** (26/30), nominal **+0.0446 nm** (15/30), and stronger **+0.9277 nm** (22/30). F3 was slightly worse than F1 at every stable level (matched −0.0171, weak −0.0323, nominal −0.0204, stronger −0.0080 nm). The nominal F1 vs F0 result is small because F0 already uses the nominal model. The prior must be instrument-specific: the prior a-mean ranges 0.693–1.402 at nominal and 1.685–2.242 at stronger.
2. **Changing strength observed in the history:** F3 vs F1 has positive group means for run-to-run, slow, and abrupt pre-scan changes, with CIs above zero. It does not improve stable nominal or abrupt post-scan changes. The effect is conditional and heterogeneous: the median is often zero, the win fraction is 36.7–53.3%, and the worst group can degrade by 0.22–0.66 nm.
3. **Unobserved change:** abrupt post-scan F3 vs F1 is negative and not distinguishable from zero. No causal online method can use an event that is not in the released history by t0. The F0/F1 fallback is the appropriate behavior.
4. **No prior:** F2 vs F0 at strong mismatch is positive on average, but the median of the 30 groups is zero and 46.7% of groups improve. This is not a uniform benefit. The auxiliary faster mode is more consistent (70% wins), but has a worse worst-group outcome.
5. **Equal-information caution:** the mean improvement must not be presented as "improvement for the instrument." The group-level distribution and worst group are the relevant deployment quantities.

The development pilot's F3 slow objective was negative; the independent evaluation's F3 slow mean was positive but with median zero and 11/30 wins. This development-to-evaluation reversal is a reason to prefer the conservative group-level and worst-group summaries over a single development mean.

---

## 6. Matched and weak-mismatch safety

The safety controls are the most important negative/conditional evidence in the study:

| Safety comparison | n | Mean improvement | 95% group CI | Reading |
|---|---:|---:|---:|---|
| F2 vs F0, matched nominal, I0 | 5 | 0.0000 | 0.0000–0.0000 | F2 falls back to F0; protected. |
| F2 vs F0, weak nominal, I0 | 5 | 0.0000 | 0.0000–0.0000 | F2 falls back to F0; protected. |
| F2 vs M3_matched_base, matched | 30 | **−0.3536** | −0.5576 to −0.1578 | **F2 is worse than the true matched base.** |
| F2 vs M3_matched_base, weak | 30 | 0.1652 | −0.0656 to 0.4012 | Not conclusive. |
| F3 vs F1, stable nominal, all | 30 | −0.0204 | −0.1003 to 0.0390 | No gain; within 0.05 tolerance. |
| F3 vs F1, weak, all | 30 | −0.0323 | −0.0969 to 0.0000 | No gain; 0/30 wins. |
| F3 vs M3_matched_base, matched, all | 30 | 0.0091 | −0.0951 to 0.0984 | F3 prior is close to base. |
| F1 vs F0, matched, all | 30 | **1.0751** | 0.7961–1.3415 | Prior calibration strongly helps at matched. |
| F1 vs F0, nominal, all | 30 | 0.0446 | −0.0413 to 0.1395 | Prior ≈ nominal fallback at nominal. |
| F2 vs F0, nominal, all | 30 | −0.0054 | −0.1048 to 0.0623 | No nominal gain; stress control. |

The A1 deadband protects the **nominal fallback** when the instrument is at the nominal condition. It does **not** protect F2 against the true matched base (a = 0), and it does not make F3 safe on stable nominal data. The matched-base comparison is the correct equal-information control for F2, and the result is a significant degradation. This is the main safety caveat for any "no-prior strong-mismatch online" recommendation.

The F3 weakness also appears in the acceptance diagnostics. F3 accepted only 8/120 runs, but the accepted error was 1.2333 nm vs a fallback error of 0.5893 nm. The F2 accepted error was 0.7883 nm vs fallback 0.8510 nm. Harmful-update frequencies were 3.3% for both, with mean harmful magnitudes of 0.4795 nm (F2) and 0.9663 nm (F3). The A1 diagnostics therefore did not identify unreliable F3 updates. A prior-aware acceptance rule is a plausible next hypothesis, but it is not an evaluated Phase 3A.2 result and would need development-only selection and a fresh independent evaluation.

The acceptance/risk-coverage outcomes for the frozen A1 rule are summarized in P3A2-8. The actual A1 coverage is 36.7% for F2 and 6.7% for F3; accepted F2 updates were modestly beneficial, accepted F3 updates were not.

---

## 7. Operating regimes

The independent operating-regime maps contain 120 measured cells. Unsampled condition combinations are shown as gaps and are not interpolated. The independent evaluation only sampled two released-count regimes (2 and 21–50) and two age regimes (0–10 s and 121–240 s) because those are the primary frame and auxiliary point states; the timing pilot supplies additional development-only count/age cells.

Key map observations:

- **Count and age:** the primary 2-observation/1-contrast strong-mismatch cell is beneficial on the mean (0.7598 nm) but the median is zero; the auxiliary 21–50 cell is beneficial (0.8491 nm; median 1.0471); nominal cells are near zero or negative. The development count sweep reaches 101+ observations and shows the mean improvement saturating around 6–10 observations rather than increasing monotonically; it is development evidence from 6 groups.
- **Instrument variation:** this is a major factor. The prior a-mean varies across the evaluation instruments; the strong-mismatch F2/F0 map is positive at I0 and also positive across variants, but the magnitude varies substantially. The prior must be instrument-specific.
- **Forecast horizon:** the matched/strong cells generally accumulate more improvement at longer horizons, because the drift and the prior mismatch manifest over time. The nominal rows remain near zero or slightly negative. This is not evidence for a uniform long-horizon gain.
- **Weak/matched:** the matched-control cells expose the negative safety result for F2; the F1 prior is the appropriate matched/near-matched comparator.

The operating-regime analysis is descriptive. Cells with fewer than the minimum number of independent groups are marked insufficient; unsampled cells are gaps. The independent map cells have 30 groups each; the development timing cells have 6 groups and are not independent of one another across repeated sweep configurations.

---

## 8. Application metrics

The application analysis used four independent evaluation groups (I0/P1, EVA_V1/P2, EVA_V2/P3, EVA_V3/P4), the stable stronger scenario, four FOVs (100/250/500/1000 nm), three feature-size variants (small/nominal/large), two measurement modes, and four strategies. This produced 384 image-level rows.

Summary:

- Mean predicted distorted-image RMSE: **0.2385 nm**.
- Mean M3 Z-fallback RMSE: **0.1784 nm**.
- Mean feature-localization displacement proxy: **0.6493 nm**.
- The Z fallback dominates much of the image RMSE; Z is never observed.
- Image RMSE decreases with FOV because the absolute Z drift is being compared to a larger surface structure. The image RMSE by FOV (auxiliary primary methods averaged across the four methods) spans roughly 0.19–0.44 nm; F1/F3 are lower than F0 at small FOV.

Pixel-equivalent lateral improvement for F2 vs F0 at stable stronger:

| FOV (nm) | Pixel pitch (nm/px) | Frame mean improvement (px) | Point mean improvement (px) |
|---:|---:|---:|---:|
| 100 | 0.5208 | 1.459 | 1.630 |
| 250 | 1.3021 | 0.584 | 0.652 |
| 500 | 2.6042 | 0.292 | 0.326 |
| 1000 | 5.2083 | 0.146 | 0.163 |

These are **FOV/n_x conversions**, not image-registration accuracy claims. The primary pixel-time XY RMSE improvement in nm is the metric; the pixel-equivalent value depends on the application's FOV and pixel sampling. The feature-localization proxy is a displacement proxy at reference feature centers, not a demonstrated feature-tracking result. The surfaces and feature catalogs are synthetic. No real AFM application requirement was used to establish that 0.15–1.6 px of predicted lateral improvement is operationally meaningful.

**Application-level conclusion:** at small FOV (100 nm) the predicted improvement is larger than one pixel; at large FOV (1000 nm) it is a fraction of a pixel. The evidence is sufficient to show scale dependence and to propose application acceptance criteria, but **insufficient** to claim application-level establishment. Proposed (not established) criteria are: (i) a pre-declared target-FOV pixel-equivalent improvement threshold, (ii) matched-base degradation below the application tolerance, (iii) image-RMSE improvement at the target feature size, and (iv) validation on real acquisition frames. The provisional 0.10 nm mean-improvement and 0.05 nm matched-degradation thresholds used here are not application-derived.

---

## 9. Decision on the seven questions

### Q1. Is offline calibration sufficient for stable instruments?

**Category: SUPPORTED.**

F1 (prior-run calibrated) captures the stable instrument across all four stable levels. Additional descriptive F1 vs F0 improvements were matched +1.0751 nm (28/30 wins), weak +0.4423 nm (26/30), nominal +0.0446 nm (15/30), and stronger +0.9277 nm (22/30). F3 was slightly worse than F1 at every stable level: matched −0.0171, weak −0.0323, nominal −0.0204 (primary; CI includes zero; 1/30 wins), and stronger −0.0080 nm. Current-run online updating therefore adds no stable-instrument benefit. The prior must be instrument-specific; the prior a-mean varies substantially across instruments. The stable-instrument conclusion is conditional on having completed prior runs at the instrument's stable condition, but within that condition the evidence supports offline calibration as sufficient.

### Q2. Under which parameter-change conditions does online adaptation add value?

**Category: CONDITIONAL.**

It adds value when the strength change is observable in the released history and the prior is not already matched: F3 vs F1 run-to-run +0.1240 nm, slow +0.2359 nm, abrupt pre-scan +0.2306 nm, all with group CIs above zero. It does not add value for stable nominal (−0.0204 nm) or abrupt post-scan (−0.0146 nm, unobserved at t0). The benefit is heterogeneous: median improvements are often zero, win fractions are 36.7–53.3%, and worst-group degradations are 0.22–0.66 nm. F2 without a prior is positive on the mean at strong mismatch but has median zero and a matched-base safety failure. The condition is **observable change + adequate history + prior not already sufficient**, not a blanket online benefit.

### Q3. How much released drift history is required, and how does observation timing constrain forecasting?

**Category: CONDITIONAL.**

Any current-run frame update requires at least 2 current frames / 1 independent contrast in this design. The 240 s two-frame primary is the sparse lower-bound case; it is positive on the mean but has median zero and a 46.7% win fraction. The 24-observation point auxiliary is more consistent (70% wins, median 1.0471 nm) but has a worse worst group. The development timing pilot shows frame 60/120 s better than 240 s, loss of the current frame at 5 s latency in the 240 s mode, and degradation at 15–60 s point latency. The exact minimum is condition-dependent and not established by the independent evaluation, which sampled only the two primary modes. The qualitative availability constraint is supported; a universal numeric threshold is not.

### Q4. Does adaptation remain protected under matched and weak mismatch?

**Category: CONDITIONAL.**

The A1 rule protects the nominal fallback: F2 vs F0 at matched and weak I0 is exactly 0.0 nm; F3 vs F1 at nominal and weak is −0.0204/−0.0323 nm, within the 0.05 nm tolerance. But equal-information F2 vs the true matched base is **−0.3536 nm** (CI −0.5576 to −0.1578; 8/30 wins), a significant degradation. F3 accepted updates are harmful when accepted (accepted error 1.2333 nm vs fallback 0.5893 nm). The protection is therefore real relative to the nominal fallback but **not** relative to the matched base and not for F3 acceptances. This is a conditional, not a supported, safety result. An operational online method would need a prior-aware gate and matched-base safety before deployment.

### Q5. Are the improvements meaningful at relevant AFM imaging scales?

**Category: INSUFFICIENT EVIDENCE.**

The predicted lateral improvement corresponds to about 1.46 px at 100 nm FOV for the frame mode and 0.146 px at 1000 nm FOV; the point mode gives 1.63 px and 0.163 px. The image RMSE mean is 0.2385 nm and is dominated by the unobserved Z fallback (0.1784 nm). The application surfaces, feature sizes, and feature localization are synthetic, and no real AFM acquisition or application requirement was used. The evidence shows scale dependence and can support proposed acceptance criteria, but it does not establish operational meaningfulness for a real AFM application.

### Q6. Is further machine learning scientifically justified?

**Category: NOT SUPPORTED.**

The prior Ridge screen was negative (0.5411 nm vs 0.5366 nm baseline; alpha 1000) and was not reopened. The current classical scalar adaptation shows conditional benefits and clear failure modes: measurement availability (2-frame sparsity), prior transfer (instrument-specific a-mean), matched-base safety, and unreliable F3 acceptance. These are measurement/calibration/gating problems, not evidence that a more flexible learned residual model would solve the underlying issue. No neural network, GRU/LSTM, PINN, or learned residual model was trained or selected. Further ML is not justified by the Phase 3A.2 evidence; a separately authorized measurement/calibration study is the better next step.

### Q7. Should the project proceed to a separately authorized independent validation or scan-correction phase?

**Category: CONDITIONAL.**

A separately authorized independent validation of a **measurement-aware, prior-calibrated scalar candidate** is justified, with: (i) explicit matched-base and weak-mismatch safety, (ii) real AFM acquisition-frame timing rather than the synthetic point auxiliary, (iii) application-derived acceptance thresholds at declared FOVs, (iv) a pre-declared prior-aware acceptance gate if F3 is retained, and (v) fresh groups not used for rule selection. **Scan correction is not yet justified**: the current evidence is synthetic, the matched-base safety failure is unresolved, the F3 acceptance problem is unresolved, and the AFM-scale meaningfulness is insufficient. This study stops at Phase 3A.2; no next phase was started automatically.

---

## 10. Final method selection

There is no single globally dominant method. The evidence supports the following conditional selection:

| Regime | Preferred method | Evidence status |
|---|---|---|
| Stable instrument, prior runs available | **F1** (prior calibrated); do not run online updates | Supported; F3 stable nominal no gain, F1 matched gain large |
| Stable instrument, no prior, strong mismatch | **F2** online, used with caution | Conditional; mean positive, median 0, matched-base risk; not uniform |
| Stable instrument, no prior, matched/near-matched | **F0** nominal fallback | Supported safety fallback; F2 vs matched base negative |
| Observable run-to-run/slow/abrupt pre-scan change, prior available | **F3** prior-initialized online | Conditional; positive mean, heterogeneous, worst-group risk |
| Observable change, no prior | **F2** online | Conditional; same cautions |
| Abrupt post-scan / change not yet observed | **F0/F1** fallback | Supported; F3 abrupt post no gain |
| Matched base with prior available | **F1** prior-calibrated | Supported; F3 vs matched base near zero, F1 prior captures the matched strength |
| No usable current history | **F0/F1** fallback | Supported; no-history equivalence verified |
| Any regime | **F4** persistence/constant velocity | Not selected; physical model is stronger in the preserved A1/3A results |

The A1 rule remains the frozen baseline. The independently observed F3 acceptance failure means that, before F3 is operationalized, a **prior-aware acceptance rule** must be defined and selected on a fresh development set, frozen, and evaluated on fresh groups. That is future work, not a Phase 3A.2 result.

---

## 11. What would change the decision

- A prior-aware acceptance gate that rejects F3 updates when the prior uncertainty is small, selected on development data and evaluated on fresh groups, could convert Q2/Q4 from CONDITIONAL toward SUPPORTED. It was not evaluated here.
- Real AFM acquisition frames at 60/120/240 s and real feature catalogs at declared FOVs could move Q5 from INSUFFICIENT EVIDENCE. The present image analysis is synthetic.
- A larger independent benchmark (the recommended 30–50 groups) with more count/age conditions and a matched-base safety comparison in every cell could refine Q3/Q4. This study used 30 groups and only two count/age states in the independent evaluation.
- A direct cost/benefit analysis of extra acquisition/processing latency versus improved forecast error is still missing. The timing pilot shows the direction, not an application-level trade-off.
- No evidence here justifies scan correction, active feedback, or a learned residual model. Those remain out of scope.

---

## 12. Verification and artifacts

### 12.1 Test record

- Command executed: `..\.venv\Scripts\python.exe -m pytest tests -q -k "not sealed"`
- Result: **146 passed, 1 deselected**.
- Legacy tests preserved: **122**. Legacy tests executed: **121**. The single deselected test is the pre-existing **Phase 3A sealed-protocol readability test**; it was intentionally not executed because this task forbids opening the sealed protocol file. The test was not modified.
- New Phase 3A.1 tests: **12**, all passing.
- New Phase 3A.2 tests: **13**, all passing.
- Phase 3A.2 tests cover release causality, frame acquisition consistency, no-history fallback, history-aware cache correctness, cached/uncached equivalence, prior-calibration isolation, no future leakage, development/evaluation group separation, stable strength recovery, time-varying benchmark correctness, shared-reference covariance, group-level aggregation, pixel-equivalent conversion, artifact preservation, primary/safety outcomes, and protocol-access/scope guards.

The full verification record is `results/phase3a2/verification/phase3a2_verification.json`.

### 12.2 Audit and cache record

- A1 reproduction: pass, maximum absolute metric difference 0.0.
- Original Phase 3A.1 and Phase 3A outputs: preserved.
- Old Phase 3A cache discrepancy: reproduced, max 0.05138 theta / 0.0514 K.
- Phase 3A.2 history-aware cache: cached vs uncached 0.0; different histories distinct (0.11742).
- Sealed protocols accessed: false.

### 12.3 Notebook and entry point

- Executed notebook: `notebooks/05_phase3a2_measurement_adaptive.ipynb` (all cells executed; 12 figures embedded).
- Analysis entry point verified: `main_phase3a2.py --mode analysis` completed in 119.4 s, producing 18 comparisons, 384 application image rows, and 12 figures.
- Pilot and evaluation were executed through the same `Phase3A2Runner` branches; the main entry point exposes those branches. Pilot: 6 groups, 168 latent runs, 4,872 timing rows, 96 prior runs. Evaluation: 30 groups, 840 latent runs, 11,760 metric rows, 58,800 prediction rows, 96 prior runs.

### 12.4 Artifacts

- `main_phase3a2.py`
- `configs/phase3a2.yaml`
- `src/phase3a2_*.py`
- `tests/test_phase3a2.py`
- `results/phase3a2/pilot/`
- `results/phase3a2/evaluation/`
- `results/phase3a2/statistics/`
- `results/phase3a2/application/`
- `results/phase3a2/audit/`
- `results/phase3a2/figures/`
- `results/phase3a2/design_frozen.json`
- `notebooks/05_phase3a2_measurement_adaptive.ipynb`
- `PHASE3A2_SCIENTIFIC_SUMMARY.md`
- `PHASE3A2_DECISION.md`

---

## 13. Final statement

Phase 3A.2 achieved its purpose: it established when offline calibration is sufficient (stable instruments with instrument-specific prior runs), when online adaptation adds value (observable strength changes with adequate history and a non-matched prior), and how measurement availability constrains the result (the 2-frame primary is a sparse regime; faster/point auxiliary modes change consistency but not uniform safety). It did **not** establish a uniform online benefit, a matched-base-safe no-prior rule, a reliable F3 acceptance gate, or application-level practical significance.

The study stops here. Any next phase, including a separately authorized independent validation or scan correction, requires explicit authorization. No automatic progression was made.
