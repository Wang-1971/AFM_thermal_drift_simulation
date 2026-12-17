# Phase 3A.3 Decision Report
## Prior-Aware Online Update Gating for the Calibrated AFM Thermal-Drift Twin

**Date:** 2026-12-16  
**Status:** Phase 3A.3 completed. The development-selected candidate **failed** the one-time independent evaluation. **F1 is retained as the default scalar predictor; no online update gate is recommended; Phase 3C is paused.**  
**Scope:** Synthetic Phase 3A.3 only. No sealed protocol was accessed. No neural network, learned residual model, scan correction, active feedback, Ridge re-screen, or Phase 3B/3C execution was performed.

---

## 1. Executive decision

The core question was whether released measurement information alone can decide at the forecast origin whether a scalar coupling-strength update is worth accepting, with the prior-calibrated F1 predictor as fallback. The answer from the independent evaluation is **no for the selected candidate**.

The development pilot selected the simple prior-consistency gate **PG_innovation** (named **F3_prior_gate** in the frozen design): it accepted the preserved F3/A1 update only when the calibrated F1 predictive innovation was significant at p ≤ 0.05. The independent evaluation used 30 fresh groups (6 instruments × 5 new non-sealed temperature programs E1–E5), 840 runs, 13,440 metric rows, 67,200 prediction rows, and 96 completed prior runs.

The primary result was negative:

- **F3_prior_gate vs F1**, native frame, run-to-run strength variation, equal weight over the four strength strata and three offsets: mean improvement **−0.0462 nm**, median **0.0000 nm**, 95% group CI **[−0.1689, 0.0529] nm**, 11/30 winning groups, 13/30 ties, 6/30 degraded groups, worst group **−1.1546 nm**, 5th percentile **−0.7506 nm**, and **20.0%** of groups degraded by more than 0.05 nm.
- The original F3/A1 reference was also negative on the same primary scenario: mean **−0.0422 nm** (CI −0.1742 to 0.0658), 40.0% wins.
- All three preselected safety layers failed: mean degradation relative to F1 was **+0.1671 nm** (95% upper 0.3408), **+0.1750 nm** (upper 0.3720), and **+0.1943 nm** (upper 0.3903) for stable matched, weak, and nominal, respectively. The allowed mean-degradation upper bound was 0.05 nm.
- Tail risk and influence failed as well: the worst primary group degraded by 1.1546 nm, the fraction degraded by >0.05 nm was 20% (limit 10%), and leaving out any single instrument or program left the primary mean negative (minimum −0.0775 nm / −0.0774 nm).

The candidate therefore fails the pre-specified primary benefit, safety, tail-risk, and influence requirements. **The final decision is to retain F1 and reject the F3_prior_gate for the native frame at the Phase 3A.3 evaluation.** F1 remains the default fallback; no update gate is recommended. Phase 3C is paused (Section 11).

The negative result is not a tuning failure. The gate was selected on development only, the design was frozen with hashes, and the evaluation was one-time. The development-to-evaluation reversal is itself a central finding (Section 7).

---

## 2. Historical Phase 3A.2 evidence recheck

The Phase 3A.2 results were recomputed from unrounded per-run and per-group artifacts; no Phase 3A.2 simulation was rerun. All 18 recomputed comparison means reproduced the reported values. The key historical checks are:

| Historical comparison | Reported / recomputed |
|---|---:|
| F2 vs F0, stable stronger, frame | 0.7598 nm; median 0; 14/30 wins |
| F3 vs F1, stable nominal, frame | −0.0204 nm; 1/30 wins |
| F2 vs M3_matched_base | −0.3536 nm; 95% CI [−0.5576, −0.1578] nm |
| Original A1 rule used for F3 | 8/120 = 6.7% accepted; accepted/fallback RMSE 1.2333/0.5893 nm |
| F3 vs F1, run-to-run / slow / abrupt pre-scan | 0.1240 / 0.2359 / 0.2306 nm |

The A1/F3 acceptance denominator is explicit: the Phase 3A.2 **stable category**, **primary frame**, **30 groups × 4 strength levels = 120 runs**, with no current-run exclusion other than the run being scored. Accepted and fallback RMSE are means over the accepted and rejected subsets, respectively, not over all runs. The Phase 3A.2 F3/A1 acceptance was not a safety success; accepted F3 updates were worse than fallback.

The 30 Phase 3A.2 groups are crossed by 6 instrument realizations and 5 fixed programs. Within an instrument, the thermal/coupling realization is shared; within a program, the implementation is shared; noise and truth seeds are group-specific. The 30 groups are therefore not independent replicates of both factors. The original group-level intervals were reproduced, and leave-one-instrument, leave-one-program, instrument-cluster, program-cluster, and two-way cluster sensitivities were computed. The group-level interval is the primary interval; the cluster intervals are sensitivity analyses. The A2 group-level F2/F0 interval [0.4105, 1.1102] and instrument-cluster interval [0.6388, 0.8668] are reported with this crossed structure.

The historical matched-result explanation is quantified:

- At stable matched, mean RMSE was **F0 = 1.6778 nm**, **F1 = 0.6027 nm**, **F3 = 0.6198 nm**, and **M3_matched_base = 0.6289 nm**.
- F1 vs F0 was **+1.0751 nm** (28/30 wins). This is a prior-information effect: F0 fixes `a = 1`, while F1 uses the completed prior calibration at the matched level (the matched prior a-mean is near zero). F1 vs the true matched base was **−0.0262 nm** (F1 slightly better than the nested a=0 base); F0 vs the same base was **+1.0489 nm**. F1's gain over F0 is therefore not evidence for online updating; it is evidence for offline prior calibration.
- The prior calibration at matched uses four completed runs per instrument/level under P1, P2, P3, and P6, 3840 s per key. The current run is excluded.
- F1 vs F0 across the stable levels was positive at matched, weak, nominal, and stronger; the Phase 3A.2 F1 prior was instrument-specific and the prior a-mean varied materially across instruments.

The old Phase 3A temperature-context cache defect remains recorded: the original key omitted the observation history, and cached vs fresh contexts differed by up to **0.0514** (theta context). Phase 3A.3 uses the history-aware content-addressed cache. The Phase 3A.3 cache audit found cached vs uncached difference **0.0**, distinct contexts for distinct histories (0.1174), and repeat-same-history identity. The original Phase 3A results were not modified. The Phase 3A.1 audit and the Phase 3A.2 audit both remain passed and the original outputs are unchanged.

---

## 3. New Phase 3A.3 design

- **Development pilot:** 6 independent groups (6 instruments, one protocol cycle), 168 runs, 4,032 metric rows, 96 prior runs. The pilot selected one of five interpretable gates.
- **Evaluation:** 30 independent groups (6 new instruments × 5 new program implementations E1–E5), 840 runs, 13,440 metric rows, 67,200 prediction rows, 96 prior runs. Development and evaluation instruments, programs, noise seeds, and calibration records are separate. I0 is the shared fixed baseline; random instruments are independent across splits.
- **Measurement:** the validated primary frame mode (240 s frames, 960 s window, 5 s latency) gives **2 current frames and 1 independent contrast**. The auxiliary instantaneous synthetic point mode (10 s, 240 s window, 5 s latency) gives 24 observations and 24 contrasts. It is not a realizable 240 s-frame acquisition.
- **Prior:** four completed prior runs per instrument and level under P1/P2/P3/P6, 3840 s per key. F1, F3, and F3_prior_gate share the same prior records, forecast origin, and released measurement.
- **Gate family:** all candidates started from the preserved F3/A1 update and added only causal acceptance conditions. The development pilot considered:
  - `PG_innovation`: F1 predictive innovation p ≤ 0.05;
  - `PG_prior_z`: z_prior ≥ 2.0;
  - `PG_combined`: both;
  - `PG_combined_excitation_age`: both plus conditional SE ≤ 0.25 and release age ≤ 240 s;
  - `PG_strict`: p ≤ 0.01, z_prior ≥ 2.5, SE ≤ 0.20, age ≤ 120 s.
- **Development selection:** `PG_innovation` was selected by the pre-specified development objective. It had pilot primary mean **+0.1431 nm** (CI 0.0472–0.2390), coverage 0.1806, and safety-layer mean degradation 0.0. The F3/A1 baseline was higher on the pilot primary (+0.2043 nm) but was not a gate candidate. The stricter combined/excitation/age gates had lower development means (e.g. 0.0824 nm) or zero coverage; they were not selected.
- **Precision:** pilot group SD 0.1321 nm, planning SD 0.1652 nm (1.25 inflation), required n = 24, target 95% half-width 0.10 nm. The pre-registered evaluation design was 30 groups (6×5), not augmented. It was frozen with a SHA-256 manifest before the evaluation.
- **One-time evaluation:** a completion marker prevents a second independent evaluation. The evaluation used only the frozen selected gate. No evaluation result changed the gate or scenario.

---

## 4. Independent evaluation: primary benefit

The primary benefit is F3_prior_gate vs F1 on **native frame run-to-run strength variation**, equal weight over matched/weak/nominal/stronger and the three run-to-run offsets. Each group contributes 12 paired runs.

| Quantity | F3_prior_gate vs F1 | F3_online_prior vs F1 (reference) |
|---|---:|---:|
| Mean baseline RMSE | 1.1709 nm | 1.1709 nm |
| Mean candidate RMSE | 1.2171 nm | 1.2131 nm |
| Mean improvement | **−0.0462 nm** | **−0.0422 nm** |
| Median improvement | 0.0000 nm | 0.0000 nm |
| 95% group CI | [−0.1689, 0.0529] | [−0.1742, 0.0658] |
| Instrument-cluster CI | [−0.1786, 0.0792] | — |
| Program-cluster CI | [−0.1454, 0.0336] | — |
| Two-way cluster CI | [−0.2908, 0.0900] | — |
| Wins / ties / degradations | 11 / 13 / 6 | 12 / 13 / 5 |
| Win fraction | 36.7% | 40.0% |
| Worst group | −1.1546 nm | −1.1546 nm |
| 5th percentile | −0.7506 nm | — |
| Groups degraded >0.05 nm | 20.0% | 20.0% |
| Leave-one-program minimum | −0.0774 nm | — |
| Leave-one-instrument minimum | −0.0775 nm | — |

The nominal-only run-to-run anchor was also negative: **−0.0378 nm**, CI [−0.1509, 0.0573]. The pre-specified target of mean ≥ 0.10 nm and positive lower bound was not met; the claim of "at least 0.10 nm" was not met. The primary mean, safety, tail, and influence criteria all failed. The candidate pass flag is **false**.

The negative mean is consistent across the group, instrument-cluster, program-cluster, and two-way cluster intervals, all of which include zero or are negative. It is not a case of a confidence interval crossing zero being interpreted as equivalence; the point estimate itself is negative and the gate accepted harmful updates (Section 6).

---

## 5. Safety layers

The three co-primary safety layers used native frame, stable conditions. Candidate degradation is `RMSE(candidate) − RMSE(F1)`; the allowed 95% upper bound is 0.05 nm.

| Layer | Mean degradation vs F1 | 95% upper | Pass? | F1 vs true matched-base gap | Candidate vs base gap |
|---|---:|---:|---|---:|---:|
| stable matched | **+0.1671 nm** | 0.3408 nm | **Fail** | −0.0647 nm | +0.1024 nm |
| stable weak | **+0.1750 nm** | 0.3720 nm | **Fail** | −0.5620 nm | −0.3870 nm |
| stable nominal | **+0.1943 nm** | 0.3903 nm | **Fail** | −1.2486 nm | −1.0543 nm |

The I0 subgroup was also reported separately: the gate had zero mean effect at matched and weak I0, and −0.0987 nm at nominal I0. The full 30-group safety layers fail because the gate accepted harmful updates in the new instruments/programs.

The **F1 vs true matched base** gap is negative at all three layers: F1 is better than the nested `a = 0` base. At matched this is a small advantage (−0.0647 nm; CI includes zero); at weak/nominal the `a = 0` base is not the true weak/nominal strength, so this gap is a reference comparison to the matched model, not a literal true-weak/nominal baseline. The reference base uses the true nested matched strength and is not deployable. The candidate is worse than F1 and, at matched, worse than the true matched base (+0.1024 nm gap). F1 itself is the safe fallback; the candidate is not protected.

The original F3/A1 behavior also failed in the independent evaluation. Stable F3 acceptance and error were:

| Stable level | F3 acceptance | F3 accepted error | F3 fallback error |
|---|---:|---:|---:|
| matched | 4/30 (13.3%) | 1.7520 nm | 0.9384 nm |
| weak | 4/30 (13.3%) | 1.8039 nm | 0.9666 nm |
| nominal | 5/30 (16.7%) | 1.6139 nm | 0.9977 nm |
| stronger | 5/30 (16.7%) | 1.7060 nm | 1.0635 nm |

The preserved F3/A1 rule accepted harmful stable updates in every level. This is the same failure mode as Phase 3A.2 (accepted F3 updates worse than fallback), now reproduced in the new E-program evaluation.

---

## 6. Acceptance, fallback, and error-update cost

The candidate gate acceptance window on the primary run-to-run frame scenario is 360 run-measurements (30 groups × 12 runs). The denominator is explicit.

- Candidate acceptance: **82/360 = 22.8%** (F3: 93/360 = 25.8%).
- Rejected: 278/360; the candidate is exactly F1 there.
- Candidate accepted updates: mean candidate RMSE **1.1987 nm**, mean F1 RMSE on the same windows **0.9958 nm**, mean improvement **−0.2029 nm**. Harmful frequency **56.1%**; mean harmful magnitude **0.8835 nm**.
- F3 accepted updates (all 93): mean F3 **1.1620 nm** vs F1 **0.9986 nm**, mean improvement **−0.1789 nm**; harmful frequency 49.5%.
- Gate-rejected but F3-accepted windows: 11. F3 0.8883 nm vs F1 1.0197 nm, so the rejected F3 updates were **beneficial** by 0.1314 nm on average. The gate removed 11 beneficial updates while retaining 82 harmful ones.
- All predictions: candidate vs F1 net benefit **−0.0462 nm**; F3 vs F1 net benefit **−0.0422 nm**. The gate slightly worsened the all-prediction mean relative to F3 because it rejected some beneficial updates.

The gate therefore did **not** buy safety by fewer updates. It reduced coverage from 25.8% to 22.8%, but the accepted subset remained harmful and the rejected subset contained beneficial F3 updates. The F1 predictive innovation test did not distinguish instrument/model mismatch from a genuine strength change. The prior z, minimum-excitation, and observation-age conditions were screened in development but were not selected; the selected PG_innovation gate used only the F1 innovation p-value.

The development pilot had shown candidate safety mean degradation 0.0 and primary +0.1431 nm; the independent evaluation showed safety degradation +0.167 to +0.194 nm and primary −0.0462 nm. The pilot's F3/A1 baseline was +0.2043 nm; the evaluation F3/A1 was −0.0422 nm. This is a clear development-to-evaluation reversal under new program implementations and fresh instruments. The development selection was not robust.

---

## 7. Secondary scenarios and measurement modes

Secondary analyses are exploratory and were not used to relabel the primary scenario:

| Secondary scenario | Mean improvement | 95% group CI | Win fraction | Worst group |
|---|---:|---:|---:|---:|
| auxiliary point, run-to-run all levels | **+0.1773 nm** | [0.1030, 0.2534] | 83.3% | −0.3047 nm |
| slow nominal frame | −0.0620 nm | [−0.3245, 0.1652] | 20.0% | −2.7830 nm |
| abrupt pre-scan nominal frame | −0.2184 nm | [−0.6695, 0.1856] | 23.3% | −4.0761 nm |
| abrupt post-scan nominal frame | −0.0842 nm | [−0.2367, 0.0467] | 6.7% | −1.5517 nm |

The auxiliary point mode is the only positive secondary: 24 observations/24 contrasts, 83.3% wins. It is an explicitly labelled **instantaneous synthetic auxiliary**, not a realizable 240 s-frame acquisition, and its worst group still degrades by 0.3047 nm. The native frame primary fails. No primary-scenario switch is made.

The primary frame has one independent contrast (two axes, F1 innovation dof 2); its noise/residual variance is not independently estimated. The auxiliary point has 24 observations and 48 innovation dof. The positive auxiliary result suggests measurement availability matters, but it does not rescue the native frame and is not a validated acquisition mode. The F1 innovation itself and the F3 fit use the same contrast; the gate is a causal decision, not independent validation.

---

## 8. F1 default evidence

F1 remains the defensible default:

- F1 vs F0 across stable levels: matched **+1.0563 nm** (24/30 wins), weak **+0.4087 nm** (21/30), nominal **+0.1122 nm** (19/30), stronger **+1.2516 nm** (25/30). F1 prior calibration is consistently better than the fixed nominal F0.
- F1 vs the true matched base: matched **−0.0647 nm** (CI −0.1653 to 0.0372), weak **−0.5620 nm**, nominal **−1.2486 nm**. F1 is at or better than the nested `a = 0` base, with the matched CI including zero. The F1 residual gap is a reference comparison, not a deployment claim.
- The F1 prior is instrument/level specific and uses only completed prior runs. It is not an oracle input. The true strength is not used by F1.

F1 is the only method that passes the safety intent in this evaluation. The selected gate does not. The original F3/A1 rule also does not. The F2/F0 no-prior controls were not promoted: they are auxiliary controls, and the new study's primary comparison was F3_prior_gate vs F1. The F4 classical baselines were not selected.

**Important limitation:** F1 is not perfect. Its matched reference gap CI includes zero; its prior calibration can be instrument-specific; it uses four prior runs per instrument/level. F1's safety advantage over the gate does not imply that F1 is optimal or that its prior-calibration cycle is operationally validated on real AFM data.

---

## 9. Decision on the seven questions

### Q1. Is F1 still suitable as the default candidate?

**SUPPORTED.**

F1 prior calibration improved over F0 at all four stable levels (matched +1.0563, weak +0.4087, nominal +0.1122, stronger +1.2516 nm) and was at or better than the true matched base (negative gaps; matched CI includes zero). F1 is the safe fallback; the candidate gate failed. F1 is retained. Its prior-calibration cycle and residual reference gap remain limitations to validate.

### Q2. When is an update worth making?

**NOT SUPPORTED for the selected gate.**

F3_prior_gate vs F1 was −0.0462 nm (CI −0.1689 to 0.0529), with 56.1% harmful accepted updates and a −0.2029 nm mean on accepted windows. The original F3/A1 was −0.0422 nm. No primary-scenario update is supported. The auxiliary point secondary was positive (+0.1773 nm) but is an explicitly synthetic instantaneous mode, not the native frame; it does not change the primary decision. No update gate is recommended. A future gate would need a new development-only selection, a fresh freeze, and a new independent evaluation; it must not be tuned on this evaluation.

### Q3. Are true matched and weak mismatch protected?

**NOT SUPPORTED.**

Candidate degradation vs F1 was +0.1671 nm (matched, 95% upper 0.3408), +0.1750 nm (weak, upper 0.3720), and +0.1943 nm (nominal, upper 0.3903), all above the 0.05 nm allowed upper bound. The gate accepted harmful updates at every stable level. F1 itself is at or better than the true matched-base reference; the candidate is worse than F1 and, at matched, worse than the reference base (+0.1024 nm gap). The candidate is not protected.

### Q4. Is the measurement information sufficient?

**CONDITIONAL.**

The native frame gives 2 current frames, 1 independent contrast, F1 innovation dof 2, and no independent estimate of noise/residual variance. That is sufficient to compute a causal prior-consistency diagnostic but not to identify and validate the gate safely; the F1 innovation and F3 fit share that contrast. The auxiliary point has 24 observations/48 dof and a positive secondary result, but it is a synthetic instantaneous auxiliary. The native frame result is the relevant negative result. The conclusion is conditional on acquisition mode and on a future measurement design that provides more independent contrasts.

### Q5. Can the conclusion generalize across instruments and programs?

**CONDITIONAL, with a negative gate result.**

The evaluation used 6 new instruments and 5 fixed new E program implementations; leave-one-instrument and leave-one-program means were negative, and the gate failed primary and safety. The F1 default is consistent across these. The 30 groups are crossed by instrument and program; program-cluster and two-way intervals are reported. The programs are fixed new implementations, not a random sample of all possible programs; the conclusion is limited to E1–E5. The policy conclusion (retain F1, reject this gate) is negative; generalization to other program families is not established. No single instrument or program drives a positive result because there is no positive result to drive.

### Q6. Is there a reason to start machine learning?

**NOT SUPPORTED.**

The prior Ridge screen remains negative. The Phase 3A.3 failure is not a lack of model capacity; it is a failure of causal prior consistency under instrument/program mismatch, with 1 frame contrast, harmful accepted updates, and a development-to-evaluation reversal. No neural network, learned residual, GRU/LSTM, or PINN was trained. The next useful work, if any, is measurement/calibration and a new gate that separates instrument mismatch from strength change, not a more flexible learned residual.

### Q7. Is the study ready for a separately authorized independent validation?

**NOT SUPPORTED. Phase 3C is paused.**

No candidate passed. The gate failed primary benefit, all safety layers, tail risk, and influence. The safety failure is large relative to the 0.05 nm allowance. A Phase 3C validation of this gate would be inappropriate. The Phase 3C plan is paused; a future validation would require a new candidate that first passes a fresh development-only gate selection and a new frozen one-time evaluation, followed by explicit separate authorization. This Phase 3A.3 result does not authorize Phase 3C, further sealed access, or scan correction.

---

## 10. Final method selection

| Regime | Selected method | Status |
|---|---|---|
| Native frame, all evaluated scenarios | **F1 prior-calibrated fallback** | **Retained**; gate rejected |
| Stable matched/weak/nominal safety | **F1** | F1 at or better than reference base; candidate fails |
| Run-to-run, slow, abrupt pre/post frame | **F1** | F3_prior_gate negative; F3/A1 also negative |
| Auxiliary point run-to-run | candidate positive, but **not selected** | Synthetic auxiliary; no primary/scenario switch |
| Any online scalar update gate | **Not recommended** | Candidate fails primary, safety, tail, influence |
| F0 nominal, F2 no-prior, F4 classical | Not selected | Auxiliary controls only |
| F3_prior_gate | Rejected | Failed pre-specified criteria |

F1 is retained as the default. The final decision is **no online update gate**. The failed candidate must not be re-tuned against this evaluation; any new gate must be developed and frozen afresh.

---

## 11. Phase 3C status and pause

Phase 3C is **paused**. No candidate passed. The Phase 3C validation plan is provided as a future-only document (`PHASE3C_VALIDATION_PLAN.md`), but it is not authorized and must not be executed from this result. The primary reasons are:

1. the gate's primary mean is negative and its CI includes zero;
2. all three safety layers fail, with degradation upper bounds 0.34–0.39 nm vs the 0.05 nm limit;
3. the accepted subset is harmful (56.1% harmful; mean accepted improvement −0.2029 nm);
4. the gate rejects some beneficial F3 updates while retaining harmful ones;
5. the result reversed from development to evaluation under new program implementations and fresh instruments.

Any future Phase 3C proposal must start from a new candidate, a fresh development set, a development-only gate selection, a hashed freeze, and a new one-time independent evaluation. It also needs real AFM frame/latency/noise/calibration specifications and explicit separate authorization. No sealed protocol, scan correction, or Phase 3B/3C execution is authorized.

---

## 12. Limitations

- Synthetic development and evaluation; 6 instruments per split, 30 evaluation groups. The evaluation programs E1–E5 are new but fixed; their generalization is not established.
- The primary frame is sparse: 2 current frames, 1 independent contrast, dof 2. The F1 innovation and F3 fit share that contrast; the noise/residual variance is not independently identified.
- The auxiliary point mode is an explicitly labelled synthetic instantaneous mode, not a realizable 240 s-frame acquisition. Its positive secondary result cannot substitute for the native frame.
- The true matched base is the nested `a = 0` base of the retained nominal extension; at weak/nominal it is a reference to the matched model, not the true weak/nominal strength. Gaps are labeled reference upper-bound comparisons.
- The pilot selected the gate on 6 groups; the precision plan estimated 24 required groups and froze 30. The development-to-evaluation reversal shows that 6-group selection was optimistic.
- The safety and primary intervals use group bootstrap; instrument/program/two-way cluster intervals are sensitivity analyses. The programs are fixed, not a random sample.
- The pre-specified 0.10 nm and 0.05 nm thresholds are provisional research thresholds, not real AFM deployment tolerances. No real AFM acquisition requirement was supplied.
- The accepted/fallback conditional metrics use the primary run-to-run frame window (360 run-measurements); accepted/fallback errors are subset means, not all-run means. Zero-acceptance is marked not estimable.
- The F1 default is supported for this synthetic benchmark; its prior-calibration cycle and residual reference gap require real-AFM validation.

---

## 13. Verification and artifacts

- **Historical preservation:** all 639 allow-listed Phase 1–3A.2 files were hashed before Phase 3A.3 and re-hashed after. The historical files are unchanged (0 missing, 0 changed). The sealed protocol file is excluded and was not accessed.
- **Cache:** new history-aware cache cached vs uncached maximum difference 0.0; different histories distinct (0.1174); repeat same history identical. The old Phase 3A 0.0514 discrepancy is preserved as an audit finding.
- **Historical recheck:** 18/18 Phase 3A.2 comparison means reproduced from unrounded artifacts; the A1/F3 acceptance 8/120 (6.7%), accepted/fallback 1.2333/0.5893 nm; the crossed 6×5 group structure, leave-one, and cluster sensitivities recorded.
- **Evaluation:** one-time marker present; 30 groups, 840 runs, 13,440 metric rows, 67,200 prediction rows, 96 prior runs; 6 new instruments × 5 new E programs.
- **Reports/figures:** 10 figures (300 dpi PNG + SVG), executed analysis notebook, decision and scientific summary, Phase 3C validation plan.
- **Tests:** `pytest tests -q -k "not sealed"` → **157 passed, 1 deselected**. The deselected test is the pre-existing Phase 3A sealed-protocol readability test, intentionally not executed. The suite preserves 122 legacy tests (121 executed), 12 Phase 3A.1 tests, 13 Phase 3A.2 tests, and 11 Phase 3A.3 tests. Collection safety was checked from source before running; the command and result are recorded in `results/phase3a3/verification/phase3a3_verification.json`.
- **Scope:** no sealed protocol, neural network, scan correction, active feedback, Ridge re-screen, or Phase 3B/3C execution.

The verification record and the executed test run are the authoritative source for the final test counts.

---

## 14. Final statement

Phase 3A.3 asked whether released measurements alone can decide when a scalar strength update is worth accepting. The development-selected gate passed development but failed the independent evaluation: negative primary benefit, all safety layers failed, harmful accepted updates, and a dependency/robustness failure. The correct scientific conclusion is **F1 remains the default; the online update gate is not supported; Phase 3C is paused.**

The study stops after Phase 3A.3 and the proposed, paused Phase 3C validation plan. No Phase 3C, Phase 3B, scan correction, sealed protocol, or neural-network work was started.
