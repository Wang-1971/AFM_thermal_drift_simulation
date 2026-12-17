# Phase 3A.1 Decision

**Causal interaction-strength identification, regularized hidden-state estimation, and joint parameter/state identifiability.**

This is a **synthetic, development-only** study. Phase 3A.1 asks whether causal pre-scan XY history identifies the interaction-strength coefficient, whether hidden decay modes can be estimated separately, and whether the resulting forecast survives matched-control, sparse-observation, fresh-group, and residual-learning checks.

No neural network was trained. No scan correction or active feedback was implemented. Phase 3B/3C were not started. The sealed final-confirmation protocols were not opened, hashed, selected on, or used.

---

## 1. Phase 3A audit and reconciliation

The Phase 3A pilot was reproduced in an isolated directory by a subclass that does not read the sealed protocol file. The original `results/phase3/3a/` tree was hashed before and after and is unchanged.

| Reconciliation item | Result |
|---|---:|
| Latent runs | 100 |
| Metric rows | 2,860 |
| Prediction rows | 14,300 |
| Observer rows | 620 |
| Dense observer rows | 310 |
| Sparse observer rows | 310 |
| Sparse fallbacks | 310 |
| Dense rejections | 150 |
| Dense acceptances | 160 |

The 620 observer rows are exactly the 310 dense + 310 sparse rows; the 310 sparse rows are all fallbacks because the original 120 s causal window contains no released frame at `t0 = 960 s`. The dense rejections (150) and acceptances (160) sum to 310. All metric and prediction arrays in the isolated reproduction match the preserved 3A results with maximum absolute difference 0.0.

Exact low-strength errors from the audit:

| Method | Mean pixel-time XY RMSE (nm) |
|---|---:|
| M2 | 0.7197552342974904 |
| M3 | 0.7206225816764324 |
| TCpl_nominal | 0.7183198170473114 |
| Persistence | 21.926678901407097 |

The low-strength errors differ at the \(10^{-3}\) nm level; the old observer did not resolve the off-nominal strength error. This motivates testing a causal strength coefficient rather than a richer hidden-mode observer.

### 1.1 Clarified I0

I0 is the **primary Phase 2 synthetic instrument** (`hidden_perturbed=False`, instrument seed 202601), not the Phase 1 nominal instrument.

| Parameter | I0 | Phase 1 nominal |
|---|---:|---:|
| `tau_holder_s` | 64.5383066, 62.5741952, 90.8009531, 100.7070069 | 35, 70, 100, 150 |
| `tau_frame_s` | 420 | 420 |
| `tau_scanner_s` | 210 | 210 |
| Frame / scanner gains | 0.45 / 0.75 | — |
| `B_x_frame` (nm/K) | -9.4114422 | -13 |

### 1.2 Audit discrepancy found

The preserved `Phase3ARunner._t_context` cache key contains protocol, thermal parameters, `t0`, and frame duration, **but not the holder-temperature observation history**. Two runs with the same protocol therefore reuse the first run's temperature-conditioned context. The exact 3A reproduction reproduces this implementation behavior; it is an audit finding, not a reason to alter the frozen 3A outputs.

The cache audit shows:

- repeated protocol: yes (P1);
- same noise seeds: no;
- maximum absolute difference between a cached and a freshly computed temperature context: **0.0513788 K**;
- context-cache key includes the observation history: no.

Phase 3A.1 avoids this path by clearing the context cache before every prior-calibration run and every evaluation run. The 3A code and results were not modified. This finding means that 3A T-conditioned numbers should not be treated as per-run temperature-conditioned results without this caveat; the U-conditioned and main 3A conclusions are not changed by this audit alone. The A1 audit records the finding in `results/phase3/3a1/audit/phase3a_audit.json`.

---

## 2. What was implemented

The executable stage is:

```bash
python main_phase3.py --stage 3a1 --mode pilot
```

The frozen development design has:

- `t0 = 960 s`, frame time 240 s, horizons 10/30/60/120/240 s;
- four strength groups: zero (0.0), low (0.0025), nominal (0.0050), high (0.0100) \(1/\mathrm{K}\);
- a hidden-frame pair at the zero strength and a hidden-plus-high-strength pair;
- eight runs per independent group: four strength runs, the two hidden pair members, and the two combined pair members;
- ten independent groups in exploratory and ten fresh groups in the pilot;
- identical thermal states and measurement-noise streams across the strength levels of a group;
- one completed-pre-scan-frame sparse track (two reference-relative frame observations, one independent contrast after removing the shared reference, release at frame end + 5 s) while preserving the original 120 s sparse-window case;
- a separate 32-run prior-calibration budget (eight runs at each strength).

The primary settings, recorded before the fresh pilot groups were scored, are:

| Setting | Value |
|---|---|
| Primary cadence | `T+XY_sparse_released` |
| Primary calibration budget | nominal |
| Primary decomposition | `nominal_base` |
| Deployable mode policy | scalar only |
| Primary metric | original 192 x 192 pixel-time XY RMSE |
| Provisional matched-control degradation | 0.05 nm |
| Provisional minimum useful improvement | 0.10 nm |
| Independent groups | 10 fresh pilot groups |

These tolerances are **provisional pilot-scale tolerances**, not application-derived requirements. The report therefore treats the primary result as a development effect size, not an operational acceptance certificate.

### 2.1 Estimator and fallbacks

For the primary nominal decomposition the past observations are modeled as

\[
y_{\mathrm{hist}} - Hm = a\,Hq + H D c + Z b + \varepsilon,
\]

and the future increment forecast is

\[
\widehat{\Delta d}(t_0+s) = m(t_0+s)-m(t_0)
+ \hat a\big[q(t_0+s)-q(t_0)\big]
+ \big[D(t_0+s)-D(t_0)\big]\hat c,
\]

with the residual constrained to zero at \(s=0\). Here \(m = B0_{\mathrm{nom}}\theta\), \(q = B1_{\mathrm{nom}}\theta_0\theta\); \(a=1\) reproduces the 3A nominal extension and \(a=0\) its nested base. The primary `nominal_base` decomposition has zero interaction in the base and zero strength in the base coupling: the strength enters only through the declared interaction term. The matched-baseline decomposition was explored only during development and is not used for the fresh-pilot decision; the fresh-pilot comparison uses the primary `nominal_base` decomposition and the frozen M3 comparator.

The estimation uses whitened GLS/Bayesian ridge with the shared-reference covariance, nuisance columns, and priors. The shared reference contributes a rank-one common-mode covariance term and a declared \(Z\) nuisance. The primary sampling covariance is \(I(\sigma^2)+\sigma_{\mathrm{ref}}^2\mathbf{1}\mathbf{1}^T\) per axis.

Calibration budgets and frozen fallbacks:

| Budget | Fallback | Description |
|---|---|---|
| zero | M3 | no interaction calibration |
| nominal | TCpl_nominal | Phase 3A nominal-strength extension, \(a=1\) |
| prior | TCpl_prior | offline prior-run recalibration, \(a=a_{\mathrm{prior}}\) |

The deployable candidate is `A1_adaptive`, a scalar-only reduced model. It accepts the scalar fit only if there are data, at least one independent contrast, conditional SE of \(a\) is at most 0.5, the update from the prior mean is at least 0.4, and the fitted value is not unstable. Otherwise it uses the declared fallback. Hidden modes are not used by the deployable candidate. Modes-only and combined fits, the hard-rejection variant, and the preserved 3A observer are retained as comparators and diagnostics.

---

## 3. Primary results on the fresh pilot groups

The primary comparison is `A1_adaptive` versus the frozen `TCpl_nominal` fallback on the `T+XY_sparse_released` track, nominal budget, ten independent fresh groups. All dependent cases (strength levels, hidden pair members, combined pair members, and shared noise) remain in the same group for the bootstrap.

| Comparison | Baseline (nm) | Candidate (nm) | Improvement (nm) | 95% bootstrap CI | Group wins |
|---|---:|---:|---:|---:|---:|
| Primary sparse-released, all cases | 1.1676 | 0.5366 | **0.6310** | 0.2362 to 1.0543 | 6/10 |
| Dense 1 s, all cases | 1.1676 | 0.2889 | **0.8787** | 0.5747 to 1.2017 | 10/10 |
| Original sparse 120 s window | 1.1676 | 1.1676 | 0.0000 | 0.0000 to 0.0000 | 0/10 |
| Prior-budget sparse-released | 0.2319 | 0.2319 | 0.0000 | 0.0000 to 0.0000 | 0/10 |
| Prior-budget dense | 0.2319 | 0.2434 | -0.0115 | -0.0345 to 0.0000 | 0/10 |

The primary mean improvement exceeds the provisional 0.10 nm effect-size threshold and its bootstrap interval excludes zero. It is **not uniform**: four of ten independent groups had no improvement, and the sparse-released result is weaker than the dense diagnostic. The exploratory development result was very close (primary improvement 0.6169 nm, CI 0.2330 to 1.0335, 6/10), so the fresh pilot replicated the development effect.

The original 120 s sparse window has no released frame in the causal window and is exactly the frozen fallback. The new completed-frame track provides one independent contrast and supports partial adaptation. Dense 1 s history is the strong diagnostic upper bound.

### 3.1 Strength-level results

Primary sparse-released, strength-only runs:

| Strength | Fallback (nm) | Adaptive (nm) | Improvement (nm) | 95% CI | Group wins |
|---|---:|---:|---:|---:|---:|
| zero | 1.4314 | 0.6245 | 0.8070 | 0.2714 to 1.3780 | 5/10 |
| low | 0.7183 | 0.5187 | 0.1996 | 0.0000 to 0.4803 | 2/10 |
| nominal | 0.0312 | 0.0312 | 0.0000 | 0.0000 to 0.0000 | 0/10 |
| high | 1.4237 | 0.4787 | 0.9449 | 0.3883 to 1.4983 | 6/10 |

The adaptive candidate clearly improves zero and high strength and protects the nominal matched control. **Low strength is not reliably improved**: only 2/10 groups improved, the interval includes zero, and many low-strength runs fall back for insufficient excitation or the matched deadband. This is a real limitation of the deployment-relevant sparse-released cadence.

Hidden and combined pair scopes, primary sparse-released:

| Scope | Fallback (nm) | Adaptive (nm) | Improvement (nm) | 95% CI | Group wins |
|---|---:|---:|---:|---:|---:|
| hidden nominal | 1.4366 | 0.6894 | 0.7472 | 0.2438 to 1.2826 | 5/10 |
| combined hidden + high | 1.4315 | 0.6304 | 0.8011 | 0.3425 to 1.3026 | 6/10 |

These are improvements over the nominal-budget fixed extension, not over the physically matched M3 fallback. The matched M3 fallback is the budget-zero comparator; the matched extension is the extension's own nested base. The different budgets must not be conflated.

### 3.2 Matched-control protection

The nominal-strength matched control on the primary cadence is exact:

- fallback: 0.0311543 nm;
- adaptive: 0.0311543 nm;
- degradation: **0.0000 nm**;
- provisional allowed degradation: 0.05 nm.

This protection is produced by the pre-specified deadband. The **unconditional** scalar fit (no deadband) gives 0.1494 nm at nominal, a degradation of 0.1182 nm, which would violate the provisional tolerance. The deployable candidate is therefore the deadband-gated scalar adaptation, not the unconditional scalar fit. The budget-zero M3 fallback has zero degradation by construction.

The no-history cases are exactly equivalent to their frozen fallbacks: for `U`, `T`, and the original `T+XY_sparse_window` tracks, the adaptive and fallback pixel RMSE arrays are identical to machine precision. The temperature-only forecasts are identical across strength levels, confirming that thermal inputs and noise were held fixed and the strength difference is not leaking into the temperature-only baseline.

### 3.3 P95, horizon errors, and image error

Primary sparse-released all-case means:

| Metric | Fallback | Adaptive |
|---|---:|---:|
| Pixel-time XY RMSE (nm) | 1.1676 | 0.5366 |
| Pixel p95 (nm) | 1.883 | 0.8524 |
| 240 s endpoint error (nm) | 1.9547 | 0.8889 |
| Image RMSE with declared M3-Z fallback (nm) | 0.10855 | 0.09669 |

Strength-only primary horizon errors:

| Horizon | Fallback (nm) | Adaptive (nm) |
|---:|---:|---:|
| 10 s | 0.0731 | 0.0299 |
| 30 s | 0.2193 | 0.0918 |
| 60 s | 0.4316 | 0.1884 |
| 120 s | 0.7725 | 0.3568 |
| 240 s | 1.5076 | 0.7003 |

The image metric is secondary and uses the **declared M3 Z fallback** for all XY methods. True Z is never inserted. All Phase 3 observation operators are XY-only; the large common Z error is why the image improvement is much smaller than the XY improvement. Any Z claim from XY strength would require an explicit shared-strength assumption.

The dense cadence has lower errors and 10/10 group wins: adaptive pixel RMSE 0.2889 nm, p95 0.4847 nm, image 0.08989 nm. This is a diagnostic upper bound, not the deployment-relevant sparse regime.

### 3.4 Conditional accepted-only diagnostic

On the primary sparse-released cadence, the adaptive candidate accepted 35 of 80 runs and fell back 45 of 80. Accepted runs had mean pixel RMSE 0.4126 nm; fallback runs had mean 0.6330 nm. These are descriptive secondary numbers; the primary decision is unconditional. The high fallback rate is due to insufficient excitation and the matched deadband.

Acceptance reasons by strength (strength-only runs, ten groups each):

| Strength | Accepted | Insufficient excitation | Matched deadband |
|---|---:|---:|---:|
| zero | 5 | 4 | 1 |
| low | 2 | 4 | 4 |
| nominal | 0 | 4 | 6 |
| high | 6 | 4 | 0 |

For the hidden nominal pair (20 runs): 10 accepted, 8 insufficient excitation, 2 matched deadband. For the combined pair (20 runs): 12 accepted, 8 insufficient excitation. The nominal block is intentionally protected: six of ten fall back on the deadband and four on insufficient excitation.

---

## 4. Conditional strength information, singular spectrum, and uncertainty

The unregularized conditional strength information and its inverse-square-root uncertainty are:

| Cadence | Conditional information for \(a\) | Unregularized SE of \(a\) | Mode rank | Mode condition number |
|---|---:|---:|---:|---:|
| Dense 1 s | 93,314.0 | 0.00327 | 2 | 27.69 |
| Released 240 s frames | 6.270 | 0.399 | 0 | infinity |
| Original 120 s window | no data | infinite | 0 | infinity |

The dense full whitened singular spectrum (median across strength runs) is approximately **[309.4, 261.6, 9.77]**, with mode singular values **[271.6, 9.81]**. The modes are structurally observable in the dense design; the rank is full and the condition number is modest. The sparse-released track has only one independent contrast, so no decay mode is structurally estimable from it: mode rank 0 and infinite condition number.

The relevant distinction is:

- the **strength coefficient** is conditionally identifiable on both dense and sparse-released histories;
- the **hidden decay modes** are structurally estimable on dense history but are **not scientifically separable from model-form error**;
- the sparse-released track cannot estimate the modes at all and only supports a scalar reduced model.

The conditional SE above is the unregularized local uncertainty. The posterior standard deviations used by the ridge estimator are saved in the per-run diagnostics; the primary gate uses the conditional SE. The two are not the same, and the latter is not used as a coverage guarantee.

---

## 5. Hidden-state estimation and joint identifiability: negative result

The controlled matched experiment includes strength-only, hidden-frame, and combined runs with the same thermal states and noise. The fitted hidden-mode amplitudes are similar whether or not a hidden perturbation is present:

| Dense combined fit, maximum |`c|` (K) | Mean | Median | Maximum |
|---|---:|---:|---:|
| Strength-only | 0.178 | 0.170 | 0.341 |
| Hidden nominal pair | 0.201 | 0.193 | 0.353 |
| Combined pair | 0.198 | 0.176 | 0.342 |

The true hidden perturbation is 0.1 K; the fitted mode amplitudes reach roughly 0.2 K even in strength-only runs. The modes absorb interaction/base model mismatch. The old observer, which uses hard trust-region rejection with a 0.25 K prior, is worse than M3 on dense history (mean improvement -0.0614 nm, 95% CI -0.1539 to 0.0227) and has no sparse-released history in the old causal window. On sparse-released it is exactly the fallback.

Regularization and hard rejection were compared directly. On dense history, the shrinkage `A1_combined` improves over `A1_combined_hard` by 0.9719 nm (95% CI 0.6727 to 1.3071; 10/10 groups). On sparse-released the improvement is 0.6006 nm (95% CI 0.1908 to 1.0293; 8/10). Thus **shrinkage beats hard rejection**, but the improvement is produced by modes that are not scientifically identifiable: the modes-only and combined candidates degrade matched controls, cannot be deployed, and should not be read as hidden-state recovery.

The joint identifiability conclusion is:

- **strength parameter:** conditionally identifiable, especially dense; partially identifiable from completed sparse frames; not identifiable from the original 120 s window;
- **hidden modes:** structurally present in the dense design but confounded with baseline/interaction model-form error; not separable as physical hidden states;
- **deployable choice:** scalar strength adaptation only. The old observer and the new mode models are diagnostics, not deployment candidates.

This negative hidden-state result is scientifically acceptable and is the main reason the A1 deployable candidate is scalar-only.

---

## 6. True-strength recovery after predictions were locked

The recoveries were computed in a separate pass after the run metrics and forecasts were written. They did not feed the estimator, gates, or forecast. The compatible parameter is the projection of the true residual (including the extension base mismatch) onto the strength direction after modes/nuisance; the interaction projection is the physical `f/f_nom` interaction only. The interpolation of the true interaction signal by the learned \(q\) direction is also reported.

Dense cadence:

| Strength | True compatible \(a\) | True interaction projection | Fitted scalar \(a\) | Recovery error |
|---|---:|---:|---:|---:|
| zero | 0.0370 | 0.0000 | 0.0384 | +0.0014 |
| low | 0.5365 | 0.4995 | 0.5377 | +0.0012 |
| nominal | 1.0359 | 0.9989 | 1.0369 | +0.0010 |
| high | 2.0349 | 1.9979 | 2.0355 | +0.0006 |

The dense estimator recovers the compatible coefficient essentially exactly. The true interaction is explained by the learned strength direction with fraction approximately 1.0000.

Released sparse frames:

| Strength | True compatible \(a\) | True interaction projection | Fitted scalar \(a\) | Recovery error |
|---|---:|---:|---:|---:|
| zero | -0.0125 | 0.0000 | 0.4712 | +0.4837 |
| low | 0.5061 | 0.5186 | 0.7557 | +0.2496 |
| nominal | 1.0247 | 1.0373 | 1.0403 | +0.0155 |
| high | 2.0620 | 2.0745 | 1.6093 | -0.4527 |

The sparse-released coefficient is biased toward the prior by the one-contrast noise; it still supports forecast improvement but not unbiased strength recovery. The true interaction signal is explained by the learned direction with fraction approximately 0.998. This supports the **scalar-multiplier validity** for the interaction direction: \(q\) represents the true interaction almost exactly in measurement space. The remaining sparse error is estimation noise and prior shrinkage, not an invalid multiplier.

The physical strength \(f/f_{\mathrm{nom}}\) is 0, 0.5, 1, 2. The compatible dense coefficient is close to this but includes a small base-mismatch shift. The report does not claim exact physical-\(f\) recovery from sparse history.

---

## 7. Paired analytical bound kept separate

The preserved Phase 3A Phase-1 nominal paired bound and the I0 paired bound are different and are kept separate:

| Pair definition | Theoretical X endpoint bound (nm) |
|---|---:|
| Preserved Phase 3A Phase-1 nominal | 1.1317328827798259 |
| I0 primary synthetic instrument | 0.8193260477503813 |
| I0 half-bound | 0.40966302387519066 |

The A1 hidden-nominal pair is an I0 pair. Its true X endpoint separation is 0.819326 nm, matching the I0 bound. The former 3A bound 1.131733 nm is **not** used for that pair. For the combined pair, the hidden-frame gain depends on the interaction; the true separation is reported as an observed value (0.9131 to 1.0597 nm across the pilot groups), not as the simple 3A constant-coupling bound.

The shared-prediction inequality was verified separately from pixel RMSE. For the hidden-nominal pair, the maximum shared M3 X endpoint error was about 0.4104 to 0.4232 nm, above the I0 half-bound 0.40966 nm. For every group and for both hidden and combined pairs, the shared-prediction inequality passes. This is an analytical endpoint check, not the primary pixel-time metric.

---

## 8. Optional conditional Ridge residual screen: negative result

The screen was run because the best deployable classical estimator left a meaningful residual on the available sparse-released cadence (mean 0.5366 nm versus fallback 1.1676 nm) and causal summary features varied across groups. The training used **exploratory groups only**; the ten fresh pilot groups were used only for replication. The screen used a multi-output ridge to predict the future-increment residual at the five horizon knots, with the time-origin residual fixed at zero. Features were causal diagnostics and known setpoint summaries; no strength, scenario, group, protocol-name, or instrument-identity label was a feature.

Nested group validation selected alpha 1000 from the grid (0.01 to 100,000). The nested cross-validated residual-prediction MSE was 0.2021. The replication result was negative:

| Replication metric | Baseline | Ridge | Difference |
|---|---:|---:|---:|
| Mean pixel RMSE (nm) | 0.5366 | 0.5411 | **+0.0045 worse** |
| Pixel p95 (nm) | 0.8524 | 0.8648 | +0.0124 worse |
| 240 s endpoint (nm) | 0.8889 | 0.9027 | +0.0138 worse |
| Image RMSE with M3-Z fallback (nm) | 0.09669 | 0.09658 | -0.00011 (negligible) |
| Group-level improvement | — | — | -0.0045 nm; 95% CI -0.0195 to 0.0098; 4/10 wins |

The group-wise shuffled-history control was also negative (mean improvement -0.0079 nm; 95% CI -0.0198 to 0.0057; 5/10 wins). The matched nominal control degraded from 0.0312 to 0.0699 nm under the ridge (degradation 0.0388 nm), and to 0.0826 nm under the shuffled control (degradation 0.0514 nm). The ridge did not provide a useful gain and the matched control did not improve. Under the pre-specified stop rule, **residual learning is not supported** and no Phase 3B neural model is justified by this screen.

The alpha selection at strong regularization and the absence of a feature-linked gain indicate that the remaining sparse-released residual is not predicted by these causal summary features. The negative result is recorded rather than used to tune further on the pilot.

---

## 9. Prior calibration and calibration budgets

The prior calibration uses 32 independent runs, eight at each strength, from the same I0 instrument and declared protocols. The offline scalar estimates were:

| Strength | Prior mean \(a_{\mathrm{prior}}\) | Prior scatter (std) |
|---|---:|---:|
| zero | -0.0120 | 0.083 |
| low | 0.5143 | 0.110 |
| nominal | 0.9591 | 0.103 |
| high | 2.0276 | 0.099 |

The prior-run coefficient is approximately stable at each fixed strength but varies by protocol; the scatter is about 0.08 to 0.11. With the prior budget, the fixed fallback `TCpl_prior` has mean sparse-released pixel RMSE 0.2319 nm, much lower than the nominal-budget fallback 1.1676 nm. Test-time adaptation on top of the prior fallback did not add a gain (0.0000 nm sparse-released, -0.0115 nm dense). The prior calibration itself is therefore the strongest supported alternative when prior runs from the same instrument and strength are available. The test-time adaptive candidate is intended for the nominal-calibration-budget regime.

The prior calibration does not make a single coefficient perfectly protocol-invariant: the compatible coefficient still absorbs protocol-dependent base/interaction mismatch. This is consistent with the negative ridge result.

---

## 10. Decision

### 10.1 Which route is supported

| Route | Dense 1 s | Completed-frame sparse (new track) | Original 120 s sparse window | Prior-run calibration |
|---|---|---|---|---|
| Causal scalar strength adaptation | **Supported** (10/10 groups; 0.879 nm improvement) | **Partially supported** (6/10 groups; 0.631 nm improvement; low strength not reliable) | **Not supported** (no released frame) | **No additional gain** on top of prior fallback |
| Hidden-state / mode estimation | **Not deployable** (confounded; old observer worse than M3) | Not estimable (rank 0) | Not estimable | Not addressed |
| Offline prior recalibration | — | — | — | **Supported** when prior runs exist (0.232 nm fallback) |
| Better measurement timing | **Supported** | **Supported relative to the 120 s window** | Not sufficient | — |
| Residual learning | — | **Not supported** by the optional ridge screen | Not supported | — |

The deployable 3A.1 candidate is **scalar strength adaptation with the pre-specified fallback and matched deadband**. It is not the mode/combined estimator and not the old observer.

### 10.2 Provisional effect-size read

Under the provisional 0.10 nm minimum useful improvement and 0.05 nm matched-control degradation:

- The primary sparse-released mean improvement 0.6310 nm passes the effect-size threshold, and its bootstrap interval excludes zero.
- The primary nominal-strength matched control has 0.0000 nm degradation, passing.
- The dense diagnostic improvement 0.8787 nm passes with 10/10 groups.
- The primary result is not uniform: low strength (0.1996 nm, CI includes zero, 2/10 wins) is not reliably improved; four of ten groups had no primary improvement.
- The ridge screen does not pass: its primary improvement is negative, and the matched control degrades.

Because the tolerances are provisional and not application-derived, this is a development decision with a positive average effect and a clear matched-control protection, not an operational acceptance. The low-strength and group-heterogeneity limitations remain.

### 10.3 Recommendation

1. **Keep scalar strength adaptation with the matched deadband** as the only 3A.1 deployment candidate. Do not deploy the hidden-mode observers, modes-only, combined, or hard-rejection candidates.
2. **Prefer offline prior calibration** when prior runs from the same instrument and strength are available. The prior-budget fallback is much better than the nominal-budget fallback and needs no test-time adaptation.
3. **Improve measurement timing** if the deployment regime is the original 120 s sparse window. Completed-frame pre-scan history or denser XY history is necessary for strength identification. Dense 1 s history is the strong diagnostic upper bound and gives 10/10 group wins.
4. **Do not proceed to Phase 3B based on this result.** The optional ridge residual screen fails on the available sparse cadence and degrades the matched control. Any later residual-learning attempt must first explain or model the protocol-dependent baseline/interaction mismatch and must be validated with group-held-out matched controls. That work is not started here.
5. **Do not treat hidden modes as identified physical states.** They are structurally present in dense data but confounded with model-form error; the old observer overfits and is worse than M3.
6. **Preserve the sealed protocols.** Do not open or use the final confirmation protocols until a later phase explicitly authorizes them.

No scan correction, active feedback, or neural-network training was implemented.

---

## 11. Verification and reproducibility

### 11.1 Entry points

The canonical entry points are:

```bash
python main_phase3.py --stage 3a1 --mode audit
python main_phase3.py --stage 3a1 --mode exploratory
python main_phase3.py --stage 3a1 --mode pilot
python main_phase3.py --stage 3a1 --mode ridge
```

The `audit`, `pilot`, and optional `ridge` commands were verified end-to-end through `main_phase3.py`. The exploratory groups were generated through the same `Phase3A1Runner` class with `mode="exploratory"` before the fresh pilot; the main entry point exposes the identical code path. The ridge screen is intentionally separate from the primary pilot run. Its settings were selected on exploratory groups; the fresh pilot groups were used only for replication.

### 11.2 Tests

- **Legacy tests preserved without modification:** all 122 test functions remain present.
- **Legacy tests executed:** 121 passed; the one Phase 3A sealed-protocol readability test was intentionally deselected because this task forbids opening the sealed protocol file. No legacy test was edited.
- **New Phase 3A.1 tests:** 12 passed. They cover the 3A audit preservation, primary/matched results, no-history equivalence, equal thermal inputs, future-mutation causality, weak excitation, collinear modes, shared-reference weighting, noise-free scalar recovery, strength-entry-only-interaction, I0/3A paired-bound separation, and the negative Ridge screen/zero-origin constraint.

Command:

```bash
pytest tests -q -k "not sealed"
```

Result: `133 passed, 1 deselected` (the 121 non-sealed legacy tests plus the 12 new Phase 3A.1 tests). The deselect is deliberate and is not a failure.

### 11.3 Key artifacts

| Artifact | Path |
|---|---|
| Phase 3A audit | `results/phase3/3a1/audit/phase3a_audit.json` |
| Isolated 3A reproduction | `results/phase3/3a1/audit/phase3a_reproduction/` |
| Frozen A1 design | `results/phase3/3a1/pilot/frozen_design.json` |
| Pilot run cases | `results/phase3/3a1/pilot/run_cases.csv` |
| Pilot run metrics | `results/phase3/3a1/pilot/run_metrics.csv` |
| Pilot horizon predictions | `results/phase3/3a1/pilot/run_predictions.csv` |
| Pilot strength recovery | `results/phase3/3a1/pilot/strength_recovery.csv` |
| Pilot paired I0/3A analysis | `results/phase3/3a1/pilot/paired_analysis.json` |
| Pilot group comparisons | `results/phase3/3a1/pilot/group_comparisons.csv` |
| Pilot acceptance rates | `results/phase3/3a1/pilot/acceptance_rates.csv` |
| Pilot observer diagnostics | `results/phase3/3a1/pilot/observer_diagnostics.csv` |
| Pilot prior calibration | `results/phase3/3a1/pilot/prior_calibration.json` |
| Pilot figures | `results/phase3/3a1/pilot/figures/` |
| Verification record | `results/phase3/3a1/verification/phase3a1_verification.json` |
| Optional Ridge screen | `results/phase3/3a1/ridge/ridge_summary.json` |
| Ridge model and comparison | `results/phase3/3a1/ridge/ridge_model.json`, `ridge_group_comparisons.csv` |
| Exploratory groups | `results/phase3/3a1/exploratory/` |
| Preserved 3A outputs | `results/phase3/3a/` |

The primary figure is `figP3A1_02_error_by_strength_cadence.png`; the group-improvement/fallback figure is `figP3A1_03_group_improvement_fallback.png`; the hidden-mode confounding diagnostic is `figP3A1_04_mode_confounding.png`; the historical/future strength sensitivity figure is `figP3A1_01_strength_sensitivity.png`; and the Ridge screen is `figP3A1_05_ridge_screen.png`.

---

## 12. Final conclusion

Phase 3A.1 provides **partial positive evidence** for causal scalar interaction-strength identification, and **clear negative evidence** for hidden-state identifiability and residual learning under the tested conditions.

The strongest supported route is: use dense or completed pre-scan XY frames, apply a scalar strength correction with shrinkage and a matched deadband, and fall back to the fixed or prior-calibrated model when information is weak. Offline prior recalibration is supported when prior runs exist. Better measurement timing is supported. Hidden-mode observers are not supported. The optional Ridge residual screen failed and should not be escalated to Phase 3B.

The result is not uniform across strengths or groups, and the sparse-released coefficient is not an unbiased physical-strength estimate. The provisional tolerances are not application-derived. The study is a development decision, not an operational acceptance.
