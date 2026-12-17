# Phase 3A Decision Report — Is Residual Machine Learning Justified?

**Status:** Phase 3A pilot executed. Phase 3B and 3C were **not** executed. The final Phase 3 confirmation protocols remain sealed. No neural network was trained. All results are synthetic.

**Short answer: not yet.** The pilot does not justify training a compact GRU residual model. The strongest classical physical extension already removes most of the error that a residual model would otherwise be asked to learn, and the remaining off-nominal error has not been shown to be predictable from allowed causal inputs. A low-capacity ridge residual test may be worthwhile as a **pre-screen**, but only after a classical online coupling/state estimator is tested as the simpler explanation. A GRU is not justified by the current evidence.

## 1. Starting-point audit (preserved Phase 1/2)

- Legacy suite rerun: **106/106 passed**. Full suite after Phase 3A: **122/122 passed**.
- Phase 2 P5 baseline reproduced exactly from the frozen parameters, stored predictions, and stored ground-truth image:
  - M2 image RMSE vs stored P5 truth: **0.0008333227462 nm**.
  - M3 image RMSE: **0.0008818686468 nm**.
  - M2 minus M3: **−4.854590×10⁻⁵ nm**, confirming the reported slight P5 advantage of sequential M2.
  - Maximum drift difference against stored Phase 2 predictions: **0.0 nm**.
- Reported ~82% coverage was reproduced exactly: **81.63% (X), 81.87% (Y), 82.50% (Z), 81.68% (holder temperature)**. This is **predictive-interval coverage for new independent Gaussian observations conditional on the fitted model**, not parameter-interval coverage and not a forecast-coverage result for Phase 3A. The denominator is 100 independent noise replicates × 2401 time points per axis (240,100 point checks per axis); the reported percentage is the mean of the 100 per-replicate coverage fractions. Nominal level: 95%.
- The sensor-2 parameter-interval failure is distinct: its parameter-interval coverage was **0.000416** and its maximum signed midpoint-to-truth discrepancy was **0.002059 °C** with a mean interval width of **0.000646 °C**. The local covariance did not cover a small time-varying fit bias.
- Generator vs exact state-space propagation: maximum temperature difference **8.05×10⁻⁸ °C** on the preserved P1 verification; time alignment of stored P5 predictions and truth was exact (0 s difference).
- No old test was edited. All old results, notebooks, configurations, and implementations were left in place.

The ~82% figure is therefore an **under-coverage warning for Phase 2 prediction intervals**, not evidence of a Phase 3A forecast defect. Phase 3A does not relabel it.

## 2. What was forecast

At decision time `t0 = 960 s`, one fixed-origin forecast was issued for the complete 240 s scan:

```
target(s) = d_true(t0 + s) - d_true(t0),  0 <= s <= 240 s
```

The forecast is exactly zero at `s = 0`. Scoring used 10, 30, 60, 120, and 240 s and the original 192×192 raster pixel timestamps. The declared setpoint schedule was a known input. Simulated future realized temperatures, sensor observations, drift, hidden states, true parameters, and scenario/strength labels were not inputs to any inference model.

Information sets were `U` (schedule and offline calibration), `T` (U + four noisy holder temperatures, causally filtered with a declared initial-state prior), `T+XY` (T + relative XY history), and `D` (past XY only, no future program). Temperature conditioning used a causal scalar Kalman filter; frame and scanner states were not inferred from holder temperatures, because the preserved topology is structurally blind to them.

All Phase 3A observation operators supplied X/Y only. Z was never observed (`z_observed = false` for every row). Predicted Z was nevertheless evaluated against synthetic truth where the physical model defined it; those columns are reported separately, and the XY-only temperature extension has no identified Z interaction. Z was never inserted into XY-only predictions.

## 3. Main results

All numbers are per-scan pixel RMSE of the XY increment in nm, averaged over 10 independent groups unless noted. Lower is better. CIs are group-level paired bootstrap intervals (2000 resamples).

### Matched-model control

The matched control uses the Phase 2 I0 structure with no additional mismatch; M2/M3 are the frozen Phase 2 same-instrument calibrations.

| Comparison | Result | Interpretation |
|---|---|---|
| M3 U vs M3 T | 0.021865 vs 0.021866; difference +6.5×10⁻⁷ nm | Temperature measurements do not help when the model structure is already correct. |
| M3 T+XY dense, no observer, vs M3 T | exactly 0 | Simply making XY available does not change a physical model that does not use it. |
| M3 T+XY dense + observer vs no observer | 0.309236 vs 0.021866; +0.287 nm (CI 0.209 to 0.369) | The observer overfits noise; extra history can hurt when the physical model is already right. |
| M3 T+XY sparse + observer vs no observer | 0.021865 vs 0.021866 | The delayed sparse case correctly falls back because no frame is released in the causal window. |
| TCpl_matched T vs M3 T | 0.043483 vs 0.021866; +0.0216 nm (CI 0.0105 to 0.0346) | The extra interaction model does not improve the matched control. |

**Matched-control conclusion:** the classical physical model explains the error. Residual ML is not justified here. The observer's degradation is a negative result for unconstrained residual state estimation.

### Temperature-dependent coupling

The Phase 2 generator was used exactly: `d = B θ + f B (T_holder_mean − T_ambient) θ`, with `f` in 1/K. The pre-specified strengths are low 0.0025, nominal 0.005, and high 0.010 1/K. The Phase 3 competitor is `B0 θ + B1 (T_holder_mean − T_ambient) θ`, fitted once at the declared nominal calibration strength on independent calibration runs only. The strength label was used only for reporting; the fixed `TCpl_nominal` model was used for all strength groups. At nominal strength the competitor and generator have the same algebraic form; at low/high strength the competitor's fixed `B1` differs from the generator's `f B0`, so it is deliberately misspecified there.

| Strength | M3 T | TCpl_nominal T | TCpl difference vs M3 | TCpl dense observer vs no observer |
|---|---:|---:|---:|---:|
| Low (0.0025 /K) | 0.720623 | 0.718320 | −0.0023 nm, CI includes 0 | 0.748300 vs 0.718320, not better |
| Nominal (0.005 /K) | 1.433986 | 0.031153 | −1.4028 nm (CI −1.830 to −0.993) | 0.260318 vs 0.031153, worse |
| High (0.010 /K) | 2.860980 | 1.423668 | −1.4373 nm (CI −1.879 to −1.016) | 1.503497 vs 1.423668, not significant/worse |

- The physical interaction extension is dramatically better at nominal and high strength. At low strength it is essentially indistinguishable from M3.
- The classical two-mode observer does **not** rescue the off-nominal residual. It either overfits (nominal), falls back under the declared trust region (many high-strength cases), or is not significant (low/high).
- After the best classical model, the residual is approximately 0.72 nm at low and 1.42 nm at high strength. This is systematic and larger than the matched-control error (0.022 nm), but it is caused by a **fixed calibration strength** and is not resolved by the allowed history with the pre-specified observer. The pilot has not shown that a residual learner can infer this unobserved strength better than a classical online parameter estimator.

### Paired hidden-frame perturbation

The analytical control uses the original one-way constant-coupling nominal model. The frame perturbation is injected 120 s before `t0`, with opposite amplitudes so the frame deviations at `t0` are ±0.1 K. Holder, scanner, stage, sensor biases, and sensor noise are matched within a pair.

- Theoretical X separation at 240 s: **1.1317328827798259 nm**; half-separation pair-specific bound: **0.5658664413899129 nm**.
- Synthesized X separation: **1.131732882779822 nm**; absolute difference **3.8×10⁻¹⁵ nm**.
- All shared-prediction checks pass. A shared point prediction has an endpoint X error of exactly **0.5658664413899253 nm** in the nominal control, as required by the bound.
- Recomputed secondary I0 bound: **0.8193260477503813 nm**; observed X separation **0.8193260477503941 nm**; all shared checks pass.
- Holder-only histories are identical within pairs. The holder-only track cannot distinguish pair members.
- Dense XY history at 1 s is much more informative than the delayed frame case: the 240 s frames are released at frame end + 5 s, and no frame is released in the 120 s window [840, 960], so the sparse observer falls back.

| Paired control | Shared U | Dense observer | Sparse observer |
|---|---:|---:|---:|
| Nominal Control (10 pairs) | 0.410640 | 0.299590 (difference −0.111 nm, CI −0.140 to −0.081) | 0.411181 (no gain) |
| I0 Control (10 pairs) | 0.375417 | 0.102913 (difference −0.273 nm, CI −0.306 to −0.241) | 0.375417 (no gain) |

**Paired-control conclusion:** a classical state/observer can use dense XY history to reduce pair-specific hidden-frame error. This is evidence for **classical state estimation**, not for residual machine learning. Delayed sparse frames cannot recover the perturbation, and a flexible residual model would face the same information limit.

### Zero-shot instrument transfer

Transfer used two fresh instruments never used in training, with **no calibration budget**. Same-instrument and transfer estimands were kept separate.

- M3 T vs U: 1.728905 vs 1.728904 — no temperature-history gain.
- TCpl_matched T vs M3 T: 1.686487 vs 1.728905 — small −0.042 nm difference.
- Dense observer: all transfer cases were rejected by the pre-specified trust region. No reliable observer gain.
- Between-instrument SD in the transfer group was **0.138 nm** for M3, much larger than the within-instrument repeatability (approximately 0 for this deterministic forecast with independent noise draws). Under the pre-specified model, instrument variability dominates the repeated-noise component.

## 4. Observer failures and prior sensitivity

- 620 observer rows: **310 dense**, **310 sparse**.
- **460 fallbacks**: 310 because fewer than two released observations were in the 120 s causal window (all sparse cases), and 150 because the estimated hidden-mode amplitude exceeded the pre-specified 6-prior-SD trust region.
- Only **160/310** dense observer cases produced an accepted correction.
- Prior-sensitivity estimates are in `results/phase3/3a/observer_prior_sensitivity.csv`. Estimates shrink as the prior changes from 0.1 to 1.0 K, and stronger priors more often keep fits inside the trust region. This sensitivity is reported rather than used to select a test-time prior.
- The observer's local-window convention is explicit: the two unstable modes are deemed zero before the 120 s causal window and are estimated at `t0`. This is not a full-history Kalman filter.

## 5. Decision

**Do not train a neural network at this point.** The matched control shows no unresolved error for the correctly specified physical family. The paired hidden experiment shows that a classical observer explains history-accessible error when the model is correct, while delayed sparse observations are information-limited. The temperature-dependent benchmark shows a large classical improvement from the interaction extension, but also shows that the residual at off-nominal strengths is a fixed-calibration mismatch, not a demonstrated history-predictable residual.

For Phase 3B, if it is pursued, the pre-registered order should be:

1. Add a **classical online interaction-strength/state estimator** baseline for the off-nominal temperature-dependent error. If it explains the residual, residual ML is not justified.
2. If an unresolved residual remains, test a **ridge residual predictor** with the same allowed inputs and equal budgets, on independent groups, with a pre-registered improvement threshold.
3. Train one compact GRU residual model only if the ridge test shows a reproducible, group-level improvement over `TCpl_nominal` and sufficient independent training runs exist. The pilot currently does not meet that condition.

The provisional pilot threshold of 0.1 nm (not an application-derived requirement) is exceeded by the nominal paired observer improvement (0.111 nm) and by the physical-extension improvements at nominal/high strength, but not by any matched-control improvement. The pilot is too small and the final protocols are sealed, so no practical deployment claim is made.

## 6. Research replication sizing and limitations

- Pilot: 10 independent groups per scenario family; 100 latent runs total.
- Pilot paired-difference SD for the M3 dense-observer comparison: **0.279 nm**.
- Pre-specified precision half-width: **0.05 nm**; normal-approximation `n ≈ (1.96×0.279/0.05)² ≈ 120` groups. The research mode is set to 120 groups/family. This is a rough plan, not a substitute for the sealed Phase 3C confirmation.
- Limitations: only 10 groups per family; a small number of calibration runs; the observer is a local two-mode regularized law rather than a tuned full state filter; the temperature-extension was calibrated at one declared strength; no real HS-AFM data were used; the final test protocols have not been run.

## 7. Sealed final confirmation

`configs/phase3_sealed_protocols.yaml` defines three fresh protocols (ramp reversal, interrupted hold, asymmetric fast ramp) and admissible ranges. It was hashed into the split manifest and marked `executed_in_phase3a: false`. It was not used for fitting, selection, or scoring. Stage 3B/3C remain unexecuted.

## 8. Recommendation for Phase 4

Defer correction and feedback control. First complete the sealed 3B/3C evaluation. Phase 4 should prioritize causal state/parameter estimation and validated image-level checks, not residual neural learning. A residual model should enter only after a pre-registered, group-level improvement over the strongest classical baseline on held-out instruments and coupling regimes is demonstrated.
