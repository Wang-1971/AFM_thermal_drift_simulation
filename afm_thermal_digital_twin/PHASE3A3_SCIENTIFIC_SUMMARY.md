# Phase 3A.3 Scientific Summary
## Prior-Aware Online Update Gating for the Calibrated AFM Thermal-Drift Twin

**Date:** 2026-12-16  
**Scope:** Phase 3A.3 only. Synthetic development and one-time synthetic evaluation. No sealed protocol, neural network, scan correction, active feedback, Ridge re-screen, or Phase 3B/3C execution.

---

### 1. Question

At the forecast origin, can the released measurement information alone decide whether a scalar coupling-strength update is worth accepting, with the prior-calibrated F1 predictor as default fallback? The candidate was **F3_prior_gate**: the preserved F3/A1 scalar update preceded by a causal prior-consistency gate. Rejecting all updates, or a negative result, was an acceptable outcome.

### 2. What was done

- A pre-registered protocol was written before new data: primary frame run-to-run strength change, equal weights over matched/weak/nominal/stronger and three offsets; secondary slow, abrupt pre/post, and auxiliary point; safety at stable matched, weak, and nominal; 0.10 nm mean target and 0.05 nm degradation limit; group-level and two-way crossed-cluster inference.
- The development pilot used 6 new groups (6 instruments), 168 runs, and 96 prior runs. It selected **PG_innovation** from five interpretable gates. The design was frozen with hashes; the 30-group (6 instruments × 5 new E programs) one-time evaluation was then run.
- The new evaluation used 840 runs, 13,440 metric rows, 67,200 prediction rows, and 96 prior runs. The primary frame gives 2 current frames / 1 independent contrast; the auxiliary point gives 24 observations / 24 contrasts.
- The preserved F3/A1 rule, F1, F2, F0, F4, and the true matched-base reference were retained. No truth, future error, scenario label, seed, or filename was used by the gate.

### 3. Headline result: the candidate failed

Primary benefit, F3_prior_gate vs F1, native frame, run-to-run, equal-weight four strength strata:

- mean improvement **−0.0462 nm**; median **0.0000 nm**; 95% group CI **[−0.1689, 0.0529] nm**;
- 11/30 wins, 13/30 ties, 6/30 degradations; 36.7% win fraction;
- worst group **−1.1546 nm**; 5th percentile −0.7506 nm; 20.0% of groups degraded by >0.05 nm;
- instrument-cluster CI [−0.1786, 0.0792]; program-cluster CI [−0.1454, 0.0336]; two-way CI [−0.2908, 0.0900].

The original F3/A1 reference was also negative on the same scenario: **−0.0422 nm** (CI −0.1742 to 0.0658), 40.0% wins. The nominal-only anchor was −0.0378 nm. The candidate failed mean, statistical-support, target, tail, and influence criteria.

**Safety failed at every layer:**

| Layer | Mean degradation vs F1 | 95% upper | Allowed upper |
|---|---:|---:|---:|
| stable matched | **+0.1671 nm** | 0.3408 nm | 0.05 nm |
| stable weak | **+0.1750 nm** | 0.3720 nm | 0.05 nm |
| stable nominal | **+0.1943 nm** | 0.3903 nm | 0.05 nm |

F1 was at or better than the true matched-base reference (matched gap −0.0647 nm, CI includes zero; weak −0.5620; nominal −1.2486), while the candidate was worse than F1 and, at matched, worse than the reference base (+0.1024 nm). The original F3/A1 rule also accepted harmful stable updates in the new evaluation (stable accepted errors 1.61–1.80 nm vs fallback 0.94–1.06 nm).

### 4. Accepted-update cost

On the primary run-to-run frame scenario (360 run-measurements):

- candidate acceptance **82/360 = 22.8%** (F3: 93/360 = 25.8%);
- accepted candidate RMSE 1.1987 nm vs F1 0.9958 nm; mean accepted improvement **−0.2029 nm**;
- harmful accepted-update frequency **56.1%**; mean harmful magnitude **0.8835 nm**;
- the gate rejected 11 F3-accepted windows where F3 was beneficial relative to F1 (F3 0.8883 vs F1 1.0197 nm, 0.1314 nm benefit);
- all-prediction net benefit: candidate vs F1 **−0.0462 nm**; F3 vs F1 **−0.0422 nm**.

The gate reduced coverage but did not improve safety: it retained harmful updates and removed some beneficial ones. The F1 predictive innovation test did not distinguish instrument/model mismatch from a true strength change. The prior z, minimum-excitation, and observation-age conditions were screened in development but not selected.

### 5. Development-to-evaluation reversal

The development pilot was optimistic: selected candidate primary **+0.1431 nm** (CI 0.0472–0.2390), safety degradation 0.0; F3/A1 +0.2043 nm. The independent evaluation, with fresh instruments and new E1–E5 program implementations, gave candidate −0.0462 nm, safety +0.167 to +0.194 nm, and F3/A1 −0.0422 nm. The 6-group selection did not survive the 30-group new-program evaluation. This reversal is why the candidate was not re-tuned and the evaluation was not repeated.

### 6. Secondary scenarios

Auxiliary point run-to-run was positive: **+0.1773 nm** (CI 0.1030–0.2534), 83.3% wins, but worst group −0.3047 nm. It is an explicitly labelled instantaneous synthetic auxiliary, not a realizable 240 s-frame acquisition, and it did not change the primary decision. Slow (−0.0620), abrupt pre (−0.2184), and abrupt post (−0.0842) frame scenarios were negative or inconclusive. No primary-scenario switch was made.

### 7. F1 default and the seven answers

F1 prior calibration improved on F0 at all stable levels: matched +1.0563, weak +0.4087, nominal +0.1122, stronger +1.2516 nm. F1 was at or better than the true matched-base reference. F1 remains the default.

| Question | Evidence category |
|---|---|
| F1 still suitable as default | **SUPPORTED** |
| When is an update worth making | **NOT SUPPORTED** |
| True matched and weak protected | **NOT SUPPORTED** |
| Measurement information sufficient | **CONDITIONAL** |
| Generalization across instruments/programs | **CONDITIONAL** |
| Further machine learning justified | **NOT SUPPORTED** |
| Ready for independent validation | **NOT SUPPORTED** |

The primary frame's one independent contrast (2 innovation dof) is insufficient to independently identify/validate the gate; the F1 innovation and F3 fit share that contrast. The auxiliary point has 24 contrasts but is synthetic. The protocol programs are fixed new implementations, so generalization is limited. The Ridge screen remains negative. Phase 3C is paused because no candidate passed; a future gate requires a new development-only selection, fresh freeze, and new independent evaluation.

### 8. Historical checks

Phase 3A.2 was recomputed from unrounded artifacts (no rerun): all 18 comparison means reproduced; the A1/F3 acceptance was 8/120 = 6.7%, accepted/fallback 1.2333/0.5893 nm. The F1 vs F0 matched improvement (+1.0751 nm) is a prior-information effect: F0 fixes a = 1 while F1 uses the matched prior; F1 vs the true matched base was −0.0262 nm. The 30 A2 groups are crossed by 6 instruments and 5 fixed programs; leave-one and cluster sensitivities were recorded. The old 0.0514 context-cache defect is preserved; the new history-aware cache has cached-vs-uncached difference 0.0 and distinct histories 0.1174.

### 9. Verification and conclusion

The one-time evaluation marker is present. The evaluation used 30 groups, 6 new instruments, 5 new E programs, 96 prior runs, and no evaluation-based selection. The test command `pytest tests -q -k "not sealed"` gave **157 passed, 1 deselected** (the sealed readability test not executed); the full record is in `results/phase3a3/verification/phase3a3_verification.json`. No sealed protocol, neural network, scan correction, active feedback, or Phase 3B/3C was started.

**Conclusion:** Phase 3A.3 is a negative result for the update-gate hypothesis. F1 is retained as the default scalar predictor; the F3_prior_gate is rejected; Phase 3C is paused. A future update gate must first establish a causal prior-consistency statistic that separates instrument/program mismatch from strength change and must pass a fresh development-only selection and independent evaluation.
