# Phase 3A.2 Scientific Summary
## Measurement-Aware Adaptive Forecasting and Operating-Regime Analysis for AFM Thermal Drift

**Date:** 2026-12-16  
**Scope:** Phase 3A.2 only. Synthetic development and independent synthetic evaluation. The sealed final-confirmation protocols were not accessed. No neural network was trained, no scan correction or active feedback was implemented, and Phase 3B/3C were not started.

---

### 1. What was asked and what was delivered

Phase 3A.2 asked whether online physical adaptation is useful for AFM thermal drift, when offline prior calibration is sufficient, and how measurement availability constrains forecasting. The study extends the preserved Phase 3A.1 scalar-only framework without reopening the negative Ridge screen.

The deliverables are:

- Causal measurement timing models with explicit acquisition start/end, effective timestamp, release time, and forecast origin for the validated frame mode and an explicitly labelled instantaneous point-mode auxiliary.
- Instrument stability scenarios (stable, run-to-run, slow variation, abrupt pre-scan, abrupt post-scan) crossed with matched/weak/nominal/stronger strength.
- Frozen strategies F0–F4, including equal-information and additional-calibration comparisons.
- The Phase 3A.1 A1 adaptation rule preserved as a frozen baseline; development-only screening of candidate acceptance rules; risk–coverage and accepted/fallback diagnostics.
- Empirical operating-regime maps from measured outcomes, with unsampled cells marked as gaps.
- Application-derived metrics at FOVs 100/250/500/1000 nm, with multiple feature sizes and gradients, plus pixel-equivalent conversions.
- A 6-group development pilot followed by a pre-assigned 30-group independent evaluation.
- The twelve required figures (P3A2-1 through P3A2-12), an executed notebook, and verification records.

### 2. Preservation and the Phase 3A cache discrepancy

The Phase 3A.1 audit was rerun within the Phase 3A.2 audit. It reproduced the Phase 3A.1 primary and dense results exactly (maximum absolute metric difference 0.0), preserved the original 3A outputs, and left the sealed protocols unopened.

The preserved Phase 3A cache defect was reproduced and recorded: the Phase 3A runner's `_t_context` key omitted the observation history. Cached and fresh temperature-conditioned contexts with different histories differed by up to **0.0514 K** (theta maximum absolute difference 0.05138). The original Phase 3A results are unchanged and remain an audit finding. Phase 3A.2 uses content-addressed SHA-256 keys over the temperature/truth history and over the measurement history; cached vs uncached contexts matched exactly (0.0) and different histories produced distinct contexts (0.1174). Phase 3A.1 cleared the cache per run.

The original Phase 3A.1 reported results were reproduced: primary sparse-window adaptive 0.5366 nm vs TCpl_nominal 1.1676 nm (improvement 0.6310 nm, 6/10 groups); dense 0.8787 nm (10/10); prior-budget fallback 0.2319 nm with adaptive-minus-fallback 0.0; low-excitation 0.1996 nm (2/10, CI includes zero); sparse window 0.0 improvement; Ridge 0.5411 vs 0.5366 nm (negative). These are preserved results, not new Phase 3A.2 claims.

### 3. Measurement availability

The primary measurement is the validated frame-level synthetic mode: **240 s frames, 960 s requested window, 5 s processing latency**. At the forecast origin it releases exactly **2 current frames**, forming **1 independent contrast**, with latest effective age 360 s, latest release age 235 s, and a shared noisy reference frame whose release age is 715 s. The auxiliary measurement is an explicitly labelled **instantaneous synthetic point mode** (10 s interval, 240 s window, 5 s latency), releasing 24 observations and 24 independent contrasts; it is not claimed to be a realizable 240 s-frame acquisition.

The independent evaluation used these two modes. The 6-group timing pilot swept point interval (1–240 s), latency (0–60 s), window (60–960 s), frame duration (60/120/240 s), frame latency (0–60 s), and sample noise (0.5–1.5 nm). Key measured results for the strong-mismatch, stable F2 comparison are:

- Frame duration: F2 error **0.966 nm at 240 s** (2 current frames) vs **0.574 nm at 120 s** and **0.591 nm at 60 s**. The 240 s primary is the sparse case.
- Frame latency: F2 error **0.966 nm at 5 s latency** vs **0.723 nm at 0 s**; the 0 s case releases the frame that ends at the origin.
- Point latency: F2 0.708–0.709 nm at 0–5 s vs 0.746–0.749 nm at 15–60 s.
- Point window/count: F3 prior-initialized error 0.518 nm with 6 observations (60 s window), 0.556 nm with 12, and 0.639 nm with 24 or more; F2 remained roughly 0.68–0.72 nm across windows. More history did not produce a simple monotone gain for F2 in this pilot.
- F0 and F1 are flat across timing sweeps by construction; they ignore current-run observations. F2/F3 respond to availability.
- The timing pilot is development evidence from 6 groups; it is not an independent sample.

In the independent evaluation, the frame (2 observations) and point (24 observations) comparison gave the same qualitative direction but different consistency: F2 vs F0 at stable stronger had mean improvement 0.7598 nm with 14/30 winning groups (median 0) for the frame, and 0.8491 nm with 21/30 winning groups (median 1.0471 nm) for the point mode. The point mode's worst group was worse (−1.3823 nm). Measurement availability is therefore an important driver of reliability, but it does not by itself guarantee per-group safety.

### 4. Offline calibration, online adaptation, and heterogeneity

**Offline calibration is sufficient for stable instruments.** Across all four stable levels, F1 vs F0 mean improvements were matched **+1.0751 nm** (28/30 wins), weak **+0.4423 nm** (26/30), nominal **+0.0446 nm** (15/30), and stronger **+0.9277 nm** (22/30). F3 was slightly worse than F1 at every stable level (matched −0.0171, weak −0.0323, nominal −0.0204, stronger −0.0080 nm). The preselected primary F3 vs F1 stable-nominal comparison was **−0.0204 nm** (CI −0.1003 to 0.0390; 1/30 wins), so it did **not** show a stable-instrument gain for online adaptation. The F1 vs F0 nominal result is small because F0 already uses the nominal extension. The prior a-mean varied materially by instrument (nominal range 0.693–1.402; stronger 1.685–2.242), so instrument-specific prior calibration is necessary.

**Online adaptation adds value conditionally when the strength changes in the observed history.** F3 vs F1 at nominal was: run-to-run **+0.1240 nm** (CI 0.0663–0.1867), slow **+0.2359 nm** (CI 0.1163–0.3739), and abrupt pre-scan **+0.2306 nm** (CI 0.0627–0.3971). However, median improvements were 0.0 for slow and abrupt pre, win fractions were only 36.7–53.3%, and worst-group degradations were −0.2205 to −0.6638 nm. For abrupt post-scan, where the change is unobserved at the origin, F3 vs F1 was **−0.0146 nm** (CI includes zero). The F2 no-prior comparison at strong mismatch was +0.7598 nm (frame) and +0.8491 nm (point), but the median and worst-group results show that this is a heterogeneous mean effect, not a uniform improvement.

**Matched-base safety is the critical limitation.** The A1 rule protected the nominal fallback exactly at the matched and weak I0 controls (F2 vs F0 0.0 nm) and F3 vs F1 at nominal/weak was −0.0204/−0.0323 nm, within the 0.05 nm safety tolerance. However, F2 vs the true nested matched base (`M3_matched_base`, a = 0) was **−0.3536 nm** (95% CI −0.5576 to −0.1578; 8/30 wins). The A1 deadband therefore protects the nominal fallback but does not protect the no-prior online method against a true matched base. This is a negative safety result, not a positive one.

### 5. Acceptance diagnostics and harmful updates

The development-only rule screen retained **A1_frozen**. Candidate rules with stronger restrictions had zero coverage (two-contrast) or lower coverage (se_025), and the age/consistency variants did not beat the A1 development objective. The design was frozen before the independent evaluation.

The independent A1 behaviour was:

| Strategy | Acceptance | Accepted error | Fallback error | Harmful updates | Mean harmful magnitude |
|---|---:|---:|---:|---:|---:|
| F2 online nominal | 36.7% | 0.7883 nm | 0.8510 nm | 3.3% | 0.4795 nm |
| F3 online prior | 6.7% | 1.2333 nm | 0.5893 nm | 3.3% | 0.9663 nm |

F2's accepted updates were modestly better than fallback. F3 accepted only 8/120 runs, but those accepted updates were substantially worse than fallback. The existing A1 diagnostics did **not** reliably identify unreliable F3 adaptation. A prior-aware gate would be a new rule and would require a new development-only selection and fresh evaluation; it is not claimed here as an evaluated result.

### 6. Operating regimes and application metrics

The independent operating-regime maps contain 120 measured cells. The primary/auxiliary maps cover released counts 2 and 21–50, latest-release ages 0–10 s and 121–240 s, I0 and variant instruments, and horizons 10–240 s. Unsampled cells are displayed as gaps. Counts 2 and 21–50 were beneficial in the independent maps (primary mean 0.7598 and auxiliary 0.8491 nm at strong mismatch), while nominal cells were near zero/negative; instrument variation produced the largest spread; the horizon maps show gains accumulating with horizon. Cells that were not sampled are not interpolated. The development timing pilot contributed additional count/age cells, but it is not independent evidence and is labelled as development.

Application metrics used 4 independent groups (I0/P1, EVA_V1/P2, EVA_V2/P3, EVA_V3/P4), stable stronger, 4 FOVs, 3 feature-size variants, 2 measurement modes, and 4 strategies (384 image rows). Mean predicted distorted-image RMSE was **0.2385 nm**, mean M3 Z-fallback RMSE was **0.1784 nm**, and mean feature-localization displacement proxy was **0.6493 nm**. Pixel-equivalent lateral improvement for F2 vs F0 was 1.459/0.584/0.292/0.146 px at FOV 100/250/500/1000 nm for the frame, and 1.630/0.652/0.326/0.163 px for the point auxiliary. These are FOV/n_x conversions, not registration-accuracy claims. The Z fallback dominates much of the image RMSE, and the reference surface and feature catalog are synthetic. No real AFM application requirement was used to establish practical meaningfulness.

### 7. Decision categories

| Question | Evidence category |
|---|---|
| Offline calibration sufficient for stable instruments | **SUPPORTED** |
| Online adaptation adds value under observed parameter change | **CONDITIONAL** |
| Measurement availability required | **CONDITIONAL** |
| Protection under matched/weak mismatch | **CONDITIONAL** |
| Meaningful at AFM imaging scales | **INSUFFICIENT EVIDENCE** |
| Further machine learning justified | **NOT SUPPORTED** |
| Proceed to separately authorized validation / scan correction | **CONDITIONAL** |

The evidence supports instrument-specific prior calibration for stable instruments. Online adaptation is useful only in the conditional regime where the strength change is observable in the released history and the prior is not already matched. Measurement availability matters, but the exact minimum is condition/prior dependent. The A1 rule does not protect the matched base for F2 and does not identify unreliable F3 acceptances; matched-base safety must be addressed before operational use. AFM-scale practical meaningfulness is not established without real acquisition requirements. The next step should be a separately authorized validation of a measurement-aware, prior-calibrated scalar candidate with explicit matched-base and weak-mismatch controls; scan correction and further learned models are not justified by this evidence.

### 8. Limitations

- Synthetic development and synthetic evaluation only; 6 instruments per split and 30 independent evaluation groups (lower end of the recommended 30–50).
- The instantaneous point mode is an auxiliary synthetic construct, not a realizable 240 s-frame observation.
- The independent maps sample only 2 count/age conditions; the timing sweeps are development evidence from 6 groups.
- The application image subset uses 4 groups and synthetic surfaces; Z is never observed and uses the declared M3 fallback.
- The model class is the preserved scalar interaction-strength family; unrestricted hidden modes, scan correction, active feedback, and learned residual models are out of scope.
- The 0.10 nm improvement and 0.05 nm matched-degradation thresholds are provisional, not application-derived.
- A confidence interval including zero is not used as evidence of equivalence.

### 9. Verification

- **Tests:** `..\.venv\Scripts\python.exe -m pytest tests -q -k "not sealed"` → **146 passed, 1 deselected**. The deselected test is the pre-existing Phase 3A sealed-protocol readability test, intentionally not executed because the sealed protocol must not be opened. All 122 legacy tests were preserved; 121 legacy tests ran, plus 12 Phase 3A.1 tests and 13 Phase 3A.2 tests.
- **A1 reproduction:** 3A.1 primary and dense mean differences 0.0; reproduction pass true; original Phase 3A outputs preserved; no sealed access.
- **Cache audit:** preserved 3A discrepancy 0.05138; new history-aware cached vs uncached 0.0; different histories distinct.
- **Notebook:** `notebooks/05_phase3a2_measurement_adaptive.ipynb` executed with outputs.
- **Entry point:** `main_phase3a2.py --mode analysis` reproduced the analysis, application metrics, and 12 figures (119.4 s).
- **No sealed protocols, no neural network, no scan correction, no Phase 3B/3C.**

### 10. Artifact map

- Decision report: [`PHASE3A2_DECISION.md`](PHASE3A2_DECISION.md)
- Machine-readable results: `results/phase3a2/`
- Statistics: `results/phase3a2/statistics/`
- Application metrics: `results/phase3a2/application/`
- Audit and cache records: `results/phase3a2/audit/`
- Figures: `results/phase3a2/figures/` (12 PNG at 300 dpi plus SVG)
- Frozen design: `results/phase3a2/design_frozen.json`
- Notebook: `notebooks/05_phase3a2_measurement_adaptive.ipynb`
- Verification record: `results/phase3a2/verification/phase3a2_verification.json`

This summary stops at Phase 3A.2. No later phase was started.
