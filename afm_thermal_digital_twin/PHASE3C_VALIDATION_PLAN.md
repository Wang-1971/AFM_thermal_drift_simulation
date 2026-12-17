# Phase 3C Validation Plan
## Future-Only Plan — Currently Paused

**Date:** 2026-12-16  
**Status:** **PAUSED. No candidate passed Phase 3A.3. Phase 3C is not authorized and has not been started.**  
**Scope:** Future validation planning only. This document does not authorize access to the sealed Phase 3C confirmation protocols, does not authorize Phase 3B, and does not authorize scan correction, active feedback, neural networks, learned residual models, or a Ridge re-screen.

---

## 1. Pause reason

Phase 3A.3 tested the selected update gate **F3_prior_gate (PG_innovation)** against F1 on a one-time independent 30-group evaluation. It failed every pre-specified pass condition:

- primary mean improvement **−0.0462 nm** (95% group CI −0.1689 to 0.0529), median 0.0, 11/30 wins, worst group −1.1546 nm;
- all three safety layers failed: matched +0.1671 nm (95% upper 0.3408), weak +0.1750 nm (upper 0.3720), nominal +0.1943 nm (upper 0.3903), versus the 0.05 nm limit;
- tail risk failed: 20% of groups degraded by >0.05 nm and the worst group degraded by 1.1546 nm;
- influence failed: leaving out any single instrument or program left the primary mean negative;
- accepted updates were harmful (56.1% harmful; mean accepted improvement −0.2029 nm), and the gate rejected 11 beneficial F3 updates while retaining harmful ones.

F1 is retained as the default scalar predictor. The failed F3_prior_gate/PG_innovation must **not** be re-tuned against the Phase 3A.3 evaluation. No Phase 3C candidate version is currently authorized.

---

## 2. Candidate versions

| Version | Status | Notes |
|---|---|---|
| **F1 prior-calibrated scalar** | Current default; **Phase 3C pause** | Retained as fallback; not a passing Phase 3A.3 update gate. Its prior-calibration cycle and reference gaps still require real-AFM validation. |
| **F3_prior_gate / PG_innovation** | **Rejected; not eligible** | Negative primary, failed safety/tail/influence; do not re-tune on this evaluation. |
| **F3/A1 original** | **Not selected** | Also negative in the new evaluation; stable acceptance harmful. |
| **Future gate candidate (v1)** | **Undefined** | Must be developed and frozen in a new, separately authorized development study. No version is authorized now. |

A future candidate must be defined by a new pre-registered development protocol with its own development-only selection, a new hashed freeze, and a new one-time independent evaluation. The current Phase 3A.3 evaluation is to remain untouched.

---

## 3. Proposed primary estimand and comparisons (if a future candidate is authorized)

- **Primary metric:** preserved pixel-time XY RMSE (nm), same definition as Phase 3A.1–3A.3. X/Y separate, endpoint, maximum intra-scan, and pixel-equivalent metrics are secondary. Pixel-equivalent conversion is not a registration-accuracy claim.
- **Primary benefit scenario:** native frame, run-to-run strength variation at the fixed Phase 3A.2/3A.3 forecast origin, equal weights over the matched/weak/nominal/stronger strength strata and run-to-run offsets. The primary scenario is pre-specified and must not be switched.
- **Baseline:** F1 prior-calibrated fallback. Additional reference: the nested matched base (true matched condition; reference upper-bound comparator, not deployable), F0 nominal, F2 no-prior, and F4 classical controls.
- **Primary support:** mean improvement ≥ 0.10 nm and 95% group-level CI lower bound > 0; a claim of "improvement of at least 0.10 nm" requires the lower bound ≥ 0.10 nm.
- **Safety layers:** stable matched, weak, and nominal; candidate degradation vs F1; 95% upper bound on mean degradation ≤ 0.05 nm for every layer. Also report F1 and candidate gaps to the nested matched base and the I0 subgroup separately.
- **Tail risk:** worst-group improvement ≥ −0.20 nm and ≤ 10% of groups degraded by >0.05 nm; report the 5th percentile.
- **Influence/robustness:** leaving out any single instrument or program leaves a positive primary mean of at least 0.05 nm; report instrument/program/two-way cluster intervals and the fixed-program limitation.
- **Minimum sample:** at least 24 independent groups and at least 5 instruments; the final evaluation group count must be pre-specified from a development precision plan.
- **Acceptance/fallback reporting:** acceptance denominator, accepted vs F1 and accepted vs F3 errors on the same windows, fallback error, harmful frequency/magnitude, rejected beneficial updates, all-prediction net benefit, and zero-acceptance marked not estimable.
- **Multiplicity:** primary single confirmatory comparison; safety/tail intersection-union; secondary exploratory with Holm-adjusted claims if any.

These criteria mirror Phase 3A.3 but a future candidate cannot be judged against the Phase 3A.3 evaluation as if it were a retest. A new one-time evaluation is required.

---

## 4. Failure conditions

A future candidate fails Phase 3C validation if any of the following occurs:

1. primary mean improvement is < 0.10 nm, the 95% CI lower bound is ≤ 0, or the "at least 0.10 nm" condition fails when claimed;
2. any safety layer has a 95% upper bound on mean degradation > 0.05 nm;
3. worst-group improvement < −0.20 nm or >10% of groups degrade by >0.05 nm;
4. leaving out a single instrument or program makes the primary mean < 0.05 nm or removes a claimed benefit;
5. accepted updates are harmful (harmful frequency > 0, or accepted update error exceeds F1 on the same windows) without an explicit, pre-specified justification;
6. the result depends on a synthetic instantaneous auxiliary rather than the native frame;
7. the evaluation was selected, tuned, or repeated after seeing evaluation results;
8. the candidate relies on truth, future errors, scenario labels, seeds, filenames, hidden modes, or sealed protocols;
9. a safety layer is unidentifiable (for example, the frame provides only one independent contrast and the noise/residual variance cannot be independently assessed) and the claim requires independent validation;
10. the required real-AFM specifications (Section 5) are missing or not connected to the claimed regime.

Failure of any condition returns the project to the F1 default and pauses Phase 3C. A confidence interval crossing zero is not evidence of equivalence or safety.

---

## 5. Required real-AFM specifications

The Phase 3A.3 results are synthetic. Before any real Phase 3C validation, the following must be supplied by the AFM application and acquisition system:

- **Frame time** and number of current frames released at the forecast origin; actual frame-level registration behavior.
- **Release/processing latency** distribution (not a single nominal 5 s value).
- **Registration noise** and **shared-reference covariance** for frame differences; whether a reference frame is shared and how its noise enters.
- **Calibration cycle**: how many completed prior runs, at what strengths, under which programs, and how long calibration takes; what happens when the calibration cannot be reliably estimated.
- **Acceptable localization/position error** and application FOV(s); feature sizes/gradients; whether the claimed pixel-equivalent improvement is operationally meaningful.
- **Z-axis** behavior: Z is not observed by the primary mode; the M3 fallback and its error need real validation.
- **Protocol family** used for the evaluation, and whether the conclusion is limited to those fixed implementations.
- **Instrument population**: real instruments, not only I0 plus synthetic perturbations.
- **Sample size**: at least 24 independent groups and 5 instruments per the current pre-specification; a power/precision plan.
- **Real failure costs**: cost of a harmful update vs a missed beneficial update; acceptance criteria.

Until these are available, no real-AFM deployment or Phase 3C claim is possible.

---

## 6. Separate authorization scope

Any future Phase 3C work requires explicit separate authorization covering, at minimum:

- access to the sealed Phase 3C confirmation protocols (not authorized by Phase 3A.3);
- execution of Phase 3C (not started);
- use of real AFM data and any sealed data;
- any scan correction, active feedback, neural network, or learned residual model (none authorized);
- a new candidate version, new development split, new freeze, and new one-time evaluation;
- a new failure/stop rule and a new audit of the sealed-access boundary.

Phase 3B remains paused. Scan correction and active feedback remain out of scope. The current Phase 3A.3 result does not authorize Phase 3C, does not authorize sealed-protocol access, and does not declare the overall Phase 3 program validated.

---

## 7. Current disposition

**Phase 3C paused.** F1 is the default. The failed F3_prior_gate is rejected. No independent validation of the gate is justified. The next permitted scientific step, if separately authorized, would be a new development-only study of a causal statistic that separates instrument/program mismatch from a true strength change, with a new frozen one-time evaluation; until then, the project remains paused at Phase 3A.3.
